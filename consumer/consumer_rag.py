"""
RAG Consumer for the Streaming RAG system.

This consumer subscribes to the "queries" topic, retrieves relevant context
from FAISS, generates responses using Gemini, and publishes to "responses" topic.
"""

import os
import sys
import json
import signal
import logging
from datetime import datetime
from typing import List, Dict, Tuple
import numpy as np
from confluent_kafka import Consumer, Producer, KafkaError, KafkaException
from confluent_kafka.admin import AdminClient, NewTopic

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from consumer.helper_embedding import (
    gemini_embed,
    gemini_complete,
    normalize_embedding,
    EMBEDDING_DIM
)
from vector_store.faiss_store import FAISSVectorStore

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Kafka configuration
KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
QUERIES_TOPIC = "queries"
RESPONSES_TOPIC = "responses"
CONSUMER_GROUP = "rag-consumer-group"

# RAG configuration
TOP_K = 5
TEMPERATURE = 0.7

# Graceful shutdown flag
running = True


def signal_handler(signum, frame):
    """
    Handle shutdown signals gracefully.
    """
    global running
    logger.info("Shutdown signal received, finishing current work...")
    running = False


def create_kafka_topic(bootstrap_servers: str, topic: str):
    """
    Create Kafka topic if it doesn't exist.
    
    Args:
        bootstrap_servers: Kafka bootstrap servers
        topic: Topic name to create
    """
    admin_client = AdminClient({'bootstrap.servers': bootstrap_servers})
    
    # Check if topic exists
    metadata = admin_client.list_topics(timeout=10)
    if topic in metadata.topics:
        logger.info(f"Topic '{topic}' already exists")
        return
    
    # Create topic
    new_topic = NewTopic(topic, num_partitions=1, replication_factor=1)
    fs = admin_client.create_topics([new_topic])
    
    for topic, f in fs.items():
        try:
            f.result()
            logger.info(f"Topic '{topic}' created successfully")
        except Exception as e:
            logger.warning(f"Failed to create topic '{topic}': {e}")


def build_rag_prompt(query: str, context_chunks: List[Tuple[Dict, float]]) -> str:
    """
    Build a RAG prompt with retrieved context and source citations.
    
    Args:
        query: User query
        context_chunks: List of (metadata, score) tuples from vector search
    
    Returns:
        Formatted prompt string
    """
    # System instruction
    system_context = (
        "You are a helpful AI assistant that answers questions based on the provided context. "
        "Always cite your sources using the format [doc_id:chunk_id]. "
        "If the context doesn't contain enough information to answer the question, say so honestly."
    )
    
    # Build context section
    context_parts = []
    for i, (metadata, score) in enumerate(context_chunks):
        doc_id = metadata.get("doc_id", "unknown")
        chunk_id = metadata.get("chunk_id", "unknown")
        text = metadata.get("text", "")
        source_citation = f"[{doc_id}:{chunk_id}]"
        
        context_parts.append(f"Source {source_citation} (relevance: {score:.3f}):\n{text}\n")
    
    context_section = "\n".join(context_parts)
    
    # Build final prompt
    prompt = f"""{system_context}

RETRIEVED CONTEXT:
{context_section}

USER QUESTION:
{query}

Please provide a comprehensive answer based on the context above, and cite your sources."""
    
    return prompt


def process_query(
    query_message: Dict,
    vector_store: FAISSVectorStore,
    producer: Producer
) -> None:
    """
    Process a single query: retrieve context, generate response, publish result.
    
    Args:
        query_message: Query message from Kafka
        vector_store: FAISS vector store instance
        producer: Kafka producer for responses
    """
    query_id = query_message.get("query_id", "unknown")
    query = query_message.get("query", "")
    query_timestamp = query_message.get("timestamp", "")
    
    logger.info(f"Processing query {query_id}: {query[:100]}...")
    
    try:
        # Step 1: Embed the query
        logger.info("Generating query embedding...")
        query_embeddings = gemini_embed([query], task_type="RETRIEVAL_QUERY")
        query_embedding = normalize_embedding(query_embeddings[0])
        query_embedding_array = np.array(query_embedding, dtype=np.float32)
        
        # Step 2: Retrieve top-k chunks from FAISS
        logger.info(f"Retrieving top-{TOP_K} chunks from vector store...")
        try:
            results = vector_store.search(query_embedding_array, top_k=TOP_K)
        except RuntimeError as e:
            if "empty index" in str(e).lower():
                logger.error("Vector store is empty. Please upload documents first.")
                error_response = {
                    "query_id": query_id,
                    "query": query,
                    "answer": "ERROR: No documents in vector store. Please upload documents first.",
                    "sources": [],
                    "query_timestamp": query_timestamp,
                    "response_timestamp": datetime.utcnow().isoformat(),
                    "error": "empty_vector_store"
                }
                producer.produce(
                    RESPONSES_TOPIC,
                    key=query_id.encode('utf-8'),
                    value=json.dumps(error_response).encode('utf-8')
                )
                producer.flush()
                return
            raise
        
        if not results:
            logger.warning("No results found in vector store")
            results = []
        
        # Log retrieval results
        for i, (metadata, score) in enumerate(results):
            doc_id = metadata.get("doc_id", "unknown")
            chunk_id = metadata.get("chunk_id", "unknown")
            logger.info(f"  Result {i+1}: {doc_id}:{chunk_id} - Score: {score:.4f}")
        
        # Step 3: Build RAG prompt
        prompt = build_rag_prompt(query, results)
        logger.debug(f"Built prompt (length: {len(prompt)} chars)")
        
        # Step 4: Generate completion
        logger.info("Generating completion with Gemini...")
        answer = gemini_complete(
            prompt,
            temperature=TEMPERATURE,
            max_tokens=1024
        )
        
        # Step 5: Build response message
        sources = []
        for metadata, score in results:
            sources.append({
                "doc_id": metadata.get("doc_id", "unknown"),
                "chunk_id": metadata.get("chunk_id", "unknown"),
                "score": float(score),
                "text_preview": metadata.get("text", "")[:200]
            })
        
        response_message = {
            "query_id": query_id,
            "query": query,
            "answer": answer,
            "sources": sources,
            "query_timestamp": query_timestamp,
            "response_timestamp": datetime.utcnow().isoformat(),
            "top_k": TOP_K,
            "temperature": TEMPERATURE
        }
        
        # Step 6: Publish to responses topic
        producer.produce(
            RESPONSES_TOPIC,
            key=query_id.encode('utf-8'),
            value=json.dumps(response_message).encode('utf-8')
        )
        producer.flush()
        
        logger.info(f"✓ Response published for query {query_id}")
        logger.info(f"  Answer preview: {answer[:100]}...")
        
    except Exception as e:
        logger.error(f"Error processing query {query_id}: {e}", exc_info=True)
        
        # Send error response
        error_response = {
            "query_id": query_id,
            "query": query,
            "answer": f"ERROR: Failed to process query - {str(e)}",
            "sources": [],
            "query_timestamp": query_timestamp,
            "response_timestamp": datetime.utcnow().isoformat(),
            "error": str(e)
        }
        
        try:
            producer.produce(
                RESPONSES_TOPIC,
                key=query_id.encode('utf-8'),
                value=json.dumps(error_response).encode('utf-8')
            )
            producer.flush()
        except Exception as prod_error:
            logger.error(f"Failed to send error response: {prod_error}")


def main():
    """
    Main consumer loop.
    """
    global running
    
    # Register signal handlers
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    logger.info("Starting RAG Consumer...")
    
    # Create topics if needed
    create_kafka_topic(KAFKA_BOOTSTRAP_SERVERS, QUERIES_TOPIC)
    create_kafka_topic(KAFKA_BOOTSTRAP_SERVERS, RESPONSES_TOPIC)
    
    # Initialize vector store
    logger.info("Loading vector store...")
    vector_store = FAISSVectorStore(dimension=EMBEDDING_DIM)
    stats = vector_store.get_stats()
    logger.info(f"Vector store loaded: {stats['num_vectors']} vectors")
    
    if stats['num_vectors'] == 0:
        logger.warning("Vector store is empty! Please upload documents first.")
    
    # Initialize Kafka consumer
    consumer_config = {
        'bootstrap.servers': KAFKA_BOOTSTRAP_SERVERS,
        'group.id': CONSUMER_GROUP,
        'auto.offset.reset': 'earliest',
        'enable.auto.commit': True,
        'client.id': 'rag-consumer'
    }
    consumer = Consumer(consumer_config)
    
    # Initialize Kafka producer for responses
    producer_config = {
        'bootstrap.servers': KAFKA_BOOTSTRAP_SERVERS,
        'client.id': 'rag-response-producer'
    }
    producer = Producer(producer_config)
    
    # Subscribe to queries topic
    consumer.subscribe([QUERIES_TOPIC])
    logger.info(f"Subscribed to topic: {QUERIES_TOPIC}")
    logger.info("Waiting for queries...")
    
    try:
        while running:
            # Poll for messages
            msg = consumer.poll(timeout=1.0)
            
            if msg is None:
                continue
            
            if msg.error():
                if msg.error().code() == KafkaError._PARTITION_EOF:
                    logger.debug("Reached end of partition")
                else:
                    logger.error(f"Consumer error: {msg.error()}")
                continue
            
            # Process message
            try:
                query_message = json.loads(msg.value().decode('utf-8'))
                process_query(query_message, vector_store, producer)
            except json.JSONDecodeError:
                logger.error(f"Invalid JSON in message: {msg.value()}")
            except Exception as e:
                logger.error(f"Error processing message: {e}", exc_info=True)
    
    except KafkaException as e:
        logger.error(f"Kafka exception: {e}")
    
    finally:
        # Cleanup
        logger.info("Shutting down consumer...")
        consumer.close()
        producer.flush()
        logger.info("Consumer shutdown complete")


if __name__ == "__main__":
    main()
