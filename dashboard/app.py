"""
Streamlit Dashboard for viewing RAG responses.

This dashboard consumes responses from the "responses" topic and displays
them with queries, answers, and source citations.
"""

import os
import sys
import json
import logging
from datetime import datetime
from typing import List, Dict
import streamlit as st
from confluent_kafka import Consumer, KafkaError
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Kafka configuration
KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
RESPONSES_TOPIC = "responses"
CONSUMER_GROUP = "dashboard-consumer-group"

# Dashboard configuration
MAX_RESPONSES = 50


def get_consumer():
    """
    Create and return a Kafka consumer.
    """
    consumer_config = {
        'bootstrap.servers': KAFKA_BOOTSTRAP_SERVERS,
        'group.id': CONSUMER_GROUP,
        'auto.offset.reset': 'earliest',
        'enable.auto.commit': True,
        'client.id': 'dashboard-consumer'
    }
    consumer = Consumer(consumer_config)
    consumer.subscribe([RESPONSES_TOPIC])
    return consumer


def fetch_responses(consumer, timeout: float = 2.0, max_messages: int = MAX_RESPONSES) -> List[Dict]:
    """
    Fetch recent responses from Kafka.
    
    Args:
        consumer: Kafka consumer instance
        timeout: Timeout in seconds for polling
        max_messages: Maximum number of messages to fetch
    
    Returns:
        List of response dictionaries
    """
    responses = []
    
    try:
        # Poll for messages
        start_time = datetime.now()
        while (datetime.now() - start_time).total_seconds() < timeout:
            msg = consumer.poll(timeout=0.5)
            
            if msg is None:
                continue
            
            if msg.error():
                if msg.error().code() == KafkaError._PARTITION_EOF:
                    continue
                else:
                    logger.error(f"Consumer error: {msg.error()}")
                    continue
            
            # Parse message
            try:
                response = json.loads(msg.value().decode('utf-8'))
                responses.append(response)
                
                if len(responses) >= max_messages:
                    break
            except json.JSONDecodeError:
                logger.error(f"Invalid JSON in message: {msg.value()}")
    
    except Exception as e:
        logger.error(f"Error fetching responses: {e}")
    
    return responses


def render_response(response: Dict, index: int):
    """
    Render a single response in the dashboard.
    
    Args:
        response: Response dictionary
        index: Response index for display
    """
    query_id = response.get("query_id", "unknown")
    query = response.get("query", "")
    answer = response.get("answer", "")
    sources = response.get("sources", [])
    query_timestamp = response.get("query_timestamp", "")
    response_timestamp = response.get("response_timestamp", "")
    error = response.get("error")
    
    # Create expandable section for each response
    with st.expander(f"**Query {index}:** {query[:80]}{'...' if len(query) > 80 else ''}", expanded=(index == 1)):
        # Query metadata
        col1, col2 = st.columns(2)
        with col1:
            st.text(f"Query ID: {query_id}")
            st.text(f"Query Time: {query_timestamp[:19] if query_timestamp else 'N/A'}")
        with col2:
            st.text(f"Response Time: {response_timestamp[:19] if response_timestamp else 'N/A'}")
            if error:
                st.error(f"Error: {error}")
        
        # Full query
        st.markdown("### Query")
        st.write(query)
        
        # Answer
        st.markdown("### Answer")
        if error:
            st.error(answer)
        else:
            st.write(answer)
        
        # Sources
        if sources:
            st.markdown("### Retrieved Sources")
            
            # Create dataframe for sources
            source_data = []
            for i, source in enumerate(sources):
                source_data.append({
                    "Rank": i + 1,
                    "Document": source.get("doc_id", "unknown"),
                    "Chunk": source.get("chunk_id", "unknown"),
                    "Similarity Score": f"{source.get('score', 0):.4f}",
                    "Text Preview": source.get("text_preview", "")[:100] + "..."
                })
            
            df = pd.DataFrame(source_data)
            st.dataframe(df, use_container_width=True)
            
            # Show full text for each source
            for i, source in enumerate(sources):
                with st.expander(f"Source {i+1}: {source.get('doc_id', 'unknown')}:{source.get('chunk_id', 'unknown')}"):
                    st.text(f"Similarity Score: {source.get('score', 0):.4f}")
                    st.text_area(
                        "Full Text",
                        source.get("text_preview", ""),
                        height=150,
                        key=f"source_{query_id}_{i}"
                    )
        else:
            st.info("No sources retrieved")
        
        st.divider()


def main():
    """
    Main dashboard application.
    """
    st.set_page_config(
        page_title="RAG Dashboard",
        page_icon="🤖",
        layout="wide"
    )
    
    st.title("🤖 Streaming RAG Dashboard")
    st.markdown("View real-time responses from the RAG system")
    
    # Sidebar configuration
    with st.sidebar:
        st.header("Configuration")
        
        st.text(f"Kafka: {KAFKA_BOOTSTRAP_SERVERS}")
        st.text(f"Topic: {RESPONSES_TOPIC}")
        
        st.divider()
        
        # Refresh controls
        st.subheader("Controls")
        max_responses = st.slider("Max Responses", 5, 100, MAX_RESPONSES)
        
        if st.button("🔄 Refresh", use_container_width=True):
            st.rerun()
        
        auto_refresh = st.checkbox("Auto-refresh (30s)")
        
        st.divider()
        
        st.subheader("About")
        st.markdown("""
        This dashboard displays responses from the Streaming RAG system.
        
        **Features:**
        - Real-time response monitoring
        - Source citation tracking
        - Similarity score visualization
        """)
    
    # Auto-refresh
    if auto_refresh:
        st.empty()
        import time
        time.sleep(30)
        st.rerun()
    
    # Main content
    try:
        # Initialize consumer
        if 'consumer' not in st.session_state:
            with st.spinner("Connecting to Kafka..."):
                st.session_state.consumer = get_consumer()
        
        consumer = st.session_state.consumer
        
        # Fetch responses
        with st.spinner("Fetching responses..."):
            responses = fetch_responses(consumer, timeout=3.0, max_messages=max_responses)
        
        if not responses:
            st.info("📭 No responses found. Send some queries to see results!")
            st.markdown("""
            **To send queries:**
            ```bash
            python producer/produce_query.py -q "Your question here"
            ```
            """)
        else:
            # Statistics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Responses", len(responses))
            with col2:
                responses_with_sources = sum(1 for r in responses if r.get("sources"))
                st.metric("With Sources", responses_with_sources)
            with col3:
                error_count = sum(1 for r in responses if r.get("error"))
                st.metric("Errors", error_count)
            
            st.divider()
            
            # Display responses (newest first)
            st.subheader("Recent Responses")
            for i, response in enumerate(reversed(responses[-max_responses:]), 1):
                render_response(response, i)
    
    except Exception as e:
        st.error(f"Error: {e}")
        logger.error(f"Dashboard error: {e}", exc_info=True)
        
        if st.button("Reset Connection"):
            if 'consumer' in st.session_state:
                try:
                    st.session_state.consumer.close()
                except:
                    pass
                del st.session_state.consumer
            st.rerun()


if __name__ == "__main__":
    main()
