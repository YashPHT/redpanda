"""
Document upload script for the Streaming RAG system.

This script reads text and PDF documents, chunks them with overlap,
generates embeddings, and stores them in the FAISS vector store.
Metadata is also published to the Redpanda "documents" topic.
"""

import os
import sys
import json
import logging
import argparse
from pathlib import Path
from typing import List, Dict, Tuple
from datetime import datetime
import numpy as np
from tqdm import tqdm
from confluent_kafka import Producer
from confluent_kafka.admin import AdminClient, NewTopic

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from producer.helper_embedding import gemini_embed, batch_normalize_embeddings, EMBEDDING_DIM
from vector_store.faiss_store import FAISSVectorStore

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Chunking configuration
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Kafka configuration
KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
DOCUMENTS_TOPIC = "documents"


def read_text_file(file_path: str) -> str:
    """
    Read a plain text file.
    
    Args:
        file_path: Path to text file
    
    Returns:
        File content as string
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except UnicodeDecodeError:
        # Try with different encoding
        with open(file_path, 'r', encoding='latin-1') as f:
            return f.read()


def read_pdf_file(file_path: str) -> str:
    """
    Read a PDF file and extract text.
    
    Args:
        file_path: Path to PDF file
    
    Returns:
        Extracted text as string
    """
    try:
        import PyPDF2
        text = []
        with open(file_path, 'rb') as f:
            pdf_reader = PyPDF2.PdfReader(f)
            for page in pdf_reader.pages:
                text.append(page.extract_text())
        return '\n'.join(text)
    except ImportError:
        logger.warning("PyPDF2 not installed, skipping PDF file")
        return ""
    except Exception as e:
        logger.error(f"Error reading PDF {file_path}: {e}")
        return ""


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """
    Split text into overlapping chunks.
    
    This uses a simple character-based chunking strategy with overlap
    to maintain context across chunk boundaries.
    
    Args:
        text: Input text to chunk
        chunk_size: Size of each chunk in characters
        overlap: Number of overlapping characters between chunks
    
    Returns:
        List of text chunks
    """
    if len(text) <= chunk_size:
        return [text]
    
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        
        # Only add non-empty chunks
        if chunk.strip():
            chunks.append(chunk)
        
        # Move start position, accounting for overlap
        start = end - overlap
        
        # Avoid infinite loop if we're at the end
        if end >= len(text):
            break
    
    return chunks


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


def delivery_report(err, msg):
    """
    Kafka delivery callback.
    """
    if err is not None:
        logger.error(f"Message delivery failed: {err}")
    else:
        logger.debug(f"Message delivered to {msg.topic()} [{msg.partition()}]")


def upload_document(
    file_path: str,
    vector_store: FAISSVectorStore,
    producer: Producer,
    doc_id: str = None
) -> Tuple[int, str]:
    """
    Upload a single document to the vector store and Kafka.
    
    Args:
        file_path: Path to document file
        vector_store: FAISS vector store instance
        producer: Kafka producer instance
        doc_id: Optional document ID (generated if not provided)
    
    Returns:
        Tuple of (num_chunks, doc_id)
    """
    file_path_obj = Path(file_path)
    
    if not file_path_obj.exists():
        logger.error(f"File not found: {file_path}")
        return 0, ""
    
    # Generate doc_id if not provided
    if doc_id is None:
        doc_id = file_path_obj.stem
    
    logger.info(f"Processing document: {file_path} (doc_id: {doc_id})")
    
    # Read file based on extension
    extension = file_path_obj.suffix.lower()
    if extension == '.pdf':
        text = read_pdf_file(file_path)
    else:
        text = read_text_file(file_path)
    
    if not text.strip():
        logger.warning(f"No text extracted from {file_path}")
        return 0, doc_id
    
    logger.info(f"Extracted {len(text)} characters from {file_path}")
    
    # Chunk the text
    chunks = chunk_text(text)
    logger.info(f"Created {len(chunks)} chunks")
    
    if not chunks:
        return 0, doc_id
    
    # Generate embeddings
    logger.info(f"Generating embeddings for {len(chunks)} chunks...")
    embeddings = gemini_embed(chunks, task_type="RETRIEVAL_DOCUMENT")
    
    # Normalize embeddings
    normalized_embeddings = batch_normalize_embeddings(embeddings)
    embeddings_array = np.array(normalized_embeddings, dtype=np.float32)
    
    # Create metadata for each chunk
    metadata_list = []
    for i, chunk in enumerate(chunks):
        metadata = {
            "doc_id": doc_id,
            "chunk_id": i,
            "text": chunk,
            "source": str(file_path),
            "timestamp": datetime.utcnow().isoformat(),
            "chunk_size": len(chunk)
        }
        metadata_list.append(metadata)
    
    # Add to vector store
    vector_store.add(embeddings_array, metadata_list)
    logger.info(f"Added {len(chunks)} chunks to vector store")
    
    # Publish metadata to Kafka
    for metadata in metadata_list:
        try:
            # Create a lighter version for Kafka (without full text)
            kafka_metadata = {
                "doc_id": metadata["doc_id"],
                "chunk_id": metadata["chunk_id"],
                "source": metadata["source"],
                "timestamp": metadata["timestamp"],
                "chunk_size": metadata["chunk_size"],
                "text_preview": metadata["text"][:200]  # First 200 chars
            }
            
            producer.produce(
                DOCUMENTS_TOPIC,
                key=f"{doc_id}:{i}".encode('utf-8'),
                value=json.dumps(kafka_metadata).encode('utf-8'),
                callback=delivery_report
            )
        except Exception as e:
            logger.error(f"Error publishing to Kafka: {e}")
    
    # Flush producer
    producer.flush()
    
    return len(chunks), doc_id


def main():
    parser = argparse.ArgumentParser(description="Upload documents to the RAG system")
    parser.add_argument(
        "files",
        nargs="+",
        help="Document files to upload (supports .txt, .md, .pdf)"
    )
    parser.add_argument(
        "--kafka-bootstrap",
        default=KAFKA_BOOTSTRAP_SERVERS,
        help=f"Kafka bootstrap servers (default: {KAFKA_BOOTSTRAP_SERVERS})"
    )
    parser.add_argument(
        "--clear-store",
        action="store_true",
        help="Clear existing vector store before uploading"
    )
    
    args = parser.parse_args()
    
    logger.info("Initializing upload process...")
    
    # Create Kafka topic if needed
    create_kafka_topic(args.kafka_bootstrap, DOCUMENTS_TOPIC)
    
    # Initialize vector store
    vector_store = FAISSVectorStore(dimension=EMBEDDING_DIM)
    
    if args.clear_store:
        logger.info("Clearing existing vector store...")
        vector_store.clear()
    
    # Initialize Kafka producer
    producer_config = {
        'bootstrap.servers': args.kafka_bootstrap,
        'client.id': 'doc-uploader'
    }
    producer = Producer(producer_config)
    
    # Process each file
    total_chunks = 0
    successful_docs = 0
    
    for file_path in tqdm(args.files, desc="Uploading documents"):
        try:
            num_chunks, doc_id = upload_document(file_path, vector_store, producer)
            if num_chunks > 0:
                total_chunks += num_chunks
                successful_docs += 1
                logger.info(f"Successfully uploaded {doc_id}: {num_chunks} chunks")
        except Exception as e:
            logger.error(f"Error processing {file_path}: {e}", exc_info=True)
    
    # Final statistics
    stats = vector_store.get_stats()
    logger.info(f"\n=== Upload Summary ===")
    logger.info(f"Successful documents: {successful_docs}/{len(args.files)}")
    logger.info(f"Total chunks added: {total_chunks}")
    logger.info(f"Vector store stats: {stats['num_vectors']} vectors, {stats['dimension']} dimensions")
    
    logger.info("Upload complete!")


if __name__ == "__main__":
    main()
