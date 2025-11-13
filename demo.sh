#!/bin/bash

# Demo script for POC 3: Streaming RAG with Redpanda & Gemini
# This script demonstrates the complete end-to-end workflow

set -e  # Exit on error

echo "================================================"
echo "POC 3: Streaming RAG Demo"
echo "================================================"
echo ""

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo -e "${YELLOW}Virtual environment not found. Creating...${NC}"
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
else
    source venv/bin/activate
fi

echo -e "${GREEN}✓ Virtual environment activated${NC}"
echo ""

# Step 1: Start Redpanda
echo -e "${BLUE}Step 1: Starting Redpanda...${NC}"
docker-compose up -d

echo "Waiting for Redpanda to be ready..."
sleep 10

# Check if Redpanda is healthy
if docker ps | grep -q "redpanda"; then
    echo -e "${GREEN}✓ Redpanda is running${NC}"
else
    echo -e "${YELLOW}Warning: Redpanda container not found${NC}"
fi
echo ""

# Step 2: Upload sample documents
echo -e "${BLUE}Step 2: Uploading sample documents...${NC}"
python3 producer/upload_docs.py \
    sample_docs/machine_learning.txt \
    sample_docs/quantum_computing.txt \
    sample_docs/climate_change.txt \
    sample_docs/blockchain_technology.txt \
    sample_docs/space_exploration.txt

echo -e "${GREEN}✓ Documents uploaded and indexed${NC}"
echo ""

# Step 3: Start consumer in background
echo -e "${BLUE}Step 3: Starting RAG consumer...${NC}"
python3 consumer/consumer_rag.py > consumer.log 2>&1 &
CONSUMER_PID=$!
echo "Consumer started with PID: $CONSUMER_PID"
echo -e "${GREEN}✓ Consumer is running in background${NC}"
echo ""

# Wait a moment for consumer to initialize
sleep 3

# Step 4: Send sample queries
echo -e "${BLUE}Step 4: Sending sample queries...${NC}"
echo ""

queries=(
    "What is supervised learning and what are its applications?"
    "How does quantum entanglement work?"
    "What are the main causes of climate change?"
    "Explain how blockchain consensus mechanisms work"
    "What was the Apollo program and what did it achieve?"
)

for query in "${queries[@]}"; do
    echo -e "${YELLOW}Sending query:${NC} $query"
    python3 producer/produce_query.py -q "$query"
    sleep 2
done

echo ""
echo -e "${GREEN}✓ All queries sent${NC}"
echo ""

# Wait for responses to be processed
echo "Waiting for responses to be processed..."
sleep 5

# Step 5: Display information
echo ""
echo -e "${BLUE}Step 5: Demo Complete!${NC}"
echo ""
echo "================================================"
echo "Next Steps:"
echo "================================================"
echo ""
echo "1. View responses in the dashboard:"
echo "   ${GREEN}streamlit run dashboard/app.py${NC}"
echo ""
echo "2. Send custom queries:"
echo "   ${GREEN}python3 producer/produce_query.py -q \"Your question here\"${NC}"
echo ""
echo "3. Interactive query mode:"
echo "   ${GREEN}python3 producer/produce_query.py${NC}"
echo ""
echo "4. View Redpanda Console:"
echo "   ${GREEN}http://localhost:8080${NC}"
echo ""
echo "5. View consumer logs:"
echo "   ${GREEN}tail -f consumer.log${NC}"
echo ""
echo "6. Stop consumer:"
echo "   ${GREEN}kill $CONSUMER_PID${NC}"
echo ""
echo "7. Stop Redpanda:"
echo "   ${GREEN}docker-compose down${NC}"
echo ""
echo "================================================"
echo ""
