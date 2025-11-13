"""
Query producer for the Streaming RAG system.

This script sends user queries to the Redpanda "queries" topic
with UUID and timestamp for tracking.
"""

import os
import sys
import json
import uuid
import logging
import argparse
from datetime import datetime
from confluent_kafka import Producer
from confluent_kafka.admin import AdminClient, NewTopic

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Kafka configuration
KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
QUERIES_TOPIC = "queries"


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
        logger.info(f"Query delivered to {msg.topic()} [{msg.partition()}] at offset {msg.offset()}")


def produce_query(query: str, producer: Producer, metadata: dict = None) -> str:
    """
    Produce a query message to Kafka.
    
    Args:
        query: The user query text
        producer: Kafka producer instance
        metadata: Optional metadata to include with the query
    
    Returns:
        Query UUID
    """
    # Generate unique ID for this query
    query_id = str(uuid.uuid4())
    
    # Build message
    message = {
        "query_id": query_id,
        "query": query,
        "timestamp": datetime.utcnow().isoformat(),
        "metadata": metadata or {}
    }
    
    # Produce to Kafka
    try:
        producer.produce(
            QUERIES_TOPIC,
            key=query_id.encode('utf-8'),
            value=json.dumps(message).encode('utf-8'),
            callback=delivery_report
        )
        producer.flush()
        logger.info(f"Produced query with ID: {query_id}")
        return query_id
    except Exception as e:
        logger.error(f"Error producing query: {e}")
        raise


def interactive_mode(producer: Producer):
    """
    Run in interactive mode, accepting queries from user input.
    
    Args:
        producer: Kafka producer instance
    """
    print("\n=== Interactive Query Mode ===")
    print("Enter your queries (type 'exit' or 'quit' to stop):\n")
    
    while True:
        try:
            query = input("Query> ").strip()
            
            if not query:
                continue
            
            if query.lower() in ['exit', 'quit', 'q']:
                print("Exiting...")
                break
            
            # Produce the query
            query_id = produce_query(query, producer)
            print(f"✓ Query sent with ID: {query_id}\n")
            
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            logger.error(f"Error: {e}")


def main():
    parser = argparse.ArgumentParser(description="Produce queries to the RAG system")
    parser.add_argument(
        "-q", "--query",
        help="Query to send (if not provided, enters interactive mode)"
    )
    parser.add_argument(
        "--kafka-bootstrap",
        default=KAFKA_BOOTSTRAP_SERVERS,
        help=f"Kafka bootstrap servers (default: {KAFKA_BOOTSTRAP_SERVERS})"
    )
    parser.add_argument(
        "--metadata",
        help="Additional metadata as JSON string"
    )
    parser.add_argument(
        "--batch",
        nargs="+",
        help="Send multiple queries in batch"
    )
    
    args = parser.parse_args()
    
    # Create Kafka topic if needed
    create_kafka_topic(args.kafka_bootstrap, QUERIES_TOPIC)
    
    # Initialize Kafka producer
    producer_config = {
        'bootstrap.servers': args.kafka_bootstrap,
        'client.id': 'query-producer'
    }
    producer = Producer(producer_config)
    
    # Parse metadata if provided
    metadata = None
    if args.metadata:
        try:
            metadata = json.loads(args.metadata)
        except json.JSONDecodeError:
            logger.error("Invalid JSON in --metadata")
            sys.exit(1)
    
    try:
        if args.batch:
            # Batch mode
            logger.info(f"Sending {len(args.batch)} queries in batch...")
            for query in args.batch:
                query_id = produce_query(query, producer, metadata)
                print(f"✓ Sent: {query} (ID: {query_id})")
            logger.info("Batch complete!")
            
        elif args.query:
            # Single query mode
            query_id = produce_query(args.query, producer, metadata)
            print(f"✓ Query sent with ID: {query_id}")
            
        else:
            # Interactive mode
            interactive_mode(producer)
            
    finally:
        # Cleanup
        producer.flush()
        logger.info("Producer closed")


if __name__ == "__main__":
    main()
