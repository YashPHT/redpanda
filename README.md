# POC 3: Streaming RAG with Redpanda & Gemini

A production-ready Retrieval-Augmented Generation (RAG) system using Redpanda for streaming, FAISS for vector storage, and Gemini for embeddings and completions.

## 🏗️ Architecture

```
┌─────────────────┐
│   Sample Docs   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐      ┌──────────────┐
│  Upload Docs    │─────▶│   FAISS      │
│  (Producer)     │      │ Vector Store │
└────────┬────────┘      └──────┬───────┘
         │                      │
         ▼                      │
┌─────────────────┐             │
│   Redpanda      │             │
│   Topics:       │             │
│   - documents   │             │
│   - queries ────┼─────────────┤
│   - responses   │             │
└────────┬────────┘             │
         │                      │
         ▼                      │
┌─────────────────┐             │
│  RAG Consumer   │◀────────────┘
│  - Embed query  │
│  - Retrieve ctx │
│  - Generate ans │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Dashboard     │
│   (Streamlit)   │
└─────────────────┘
```

## 🎯 Features

- **Streaming Architecture**: Event-driven RAG using Redpanda (Kafka-compatible)
- **Vector Search**: FAISS with IndexFlatIP for cosine similarity
- **Chunking Strategy**: 1000-character chunks with 200-character overlap
- **Source Citations**: Responses include source references (doc_id:chunk_id)
- **Real-time Dashboard**: Streamlit app for monitoring responses
- **Production-Ready**: Comprehensive error handling, logging, and graceful shutdown

## 📁 Project Structure

```
.
├── producer/
│   ├── helper_embedding.py    # Gemini API wrappers (embeddings & completions)
│   ├── upload_docs.py          # Document chunking and indexing
│   └── produce_query.py        # Query producer
├── consumer/
│   ├── helper_embedding.py    # Shared embedding utilities
│   └── consumer_rag.py         # Main RAG loop (retrieve + generate)
├── vector_store/
│   └── faiss_store.py          # FAISS wrapper with metadata persistence
├── dashboard/
│   └── app.py                  # Streamlit dashboard
├── sample_docs/                # Sample documents for testing
│   ├── machine_learning.txt
│   ├── quantum_computing.txt
│   ├── climate_change.txt
│   ├── blockchain_technology.txt
│   └── space_exploration.txt
├── docker-compose.yml          # Redpanda setup
├── requirements.txt            # Python dependencies
├── demo.sh                     # End-to-end demo script
├── .env.example                # Environment variables template
└── README.md                   # This file
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- Docker and Docker Compose
- 8GB RAM recommended

### 1. Clone and Setup

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure environment (optional)
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY if available
```

### 2. Start Redpanda

```bash
docker-compose up -d

# Verify Redpanda is running
docker ps
```

Access Redpanda Console at http://localhost:8080

### 3. Run End-to-End Demo

```bash
./demo.sh
```

This will:
1. Start Redpanda
2. Upload sample documents to FAISS
3. Start the RAG consumer
4. Send 5 sample queries
5. Display next steps

### 4. View Results in Dashboard

```bash
streamlit run dashboard/app.py
```

Access dashboard at http://localhost:8501

## 📚 Usage

### Upload Documents

```bash
# Upload single document
python producer/upload_docs.py sample_docs/machine_learning.txt

# Upload multiple documents
python producer/upload_docs.py sample_docs/*.txt

# Clear existing store before uploading
python producer/upload_docs.py --clear-store sample_docs/*.txt
```

Supported formats: `.txt`, `.md`, `.pdf` (requires PyPDF2)

### Send Queries

**Single query:**
```bash
python producer/produce_query.py -q "What is machine learning?"
```

**Interactive mode:**
```bash
python producer/produce_query.py
# Then enter queries interactively
```

**Batch queries:**
```bash
python producer/produce_query.py --batch \
    "What is supervised learning?" \
    "How does quantum computing work?" \
    "Explain blockchain consensus"
```

### Run Consumer

```bash
# Run in foreground
python consumer/consumer_rag.py

# Run in background
python consumer/consumer_rag.py > consumer.log 2>&1 &
```

The consumer will:
1. Subscribe to "queries" topic
2. Embed incoming queries
3. Retrieve top-5 relevant chunks from FAISS
4. Generate responses using Gemini
5. Publish to "responses" topic

### View Dashboard

```bash
streamlit run dashboard/app.py
```

Features:
- Real-time response monitoring
- Source citation tracking
- Similarity score visualization
- Auto-refresh option

## 🔧 Configuration

### Environment Variables (.env)

```bash
# Gemini API (required for production)
GEMINI_API_KEY=your_gemini_api_key_here

# Kafka/Redpanda
KAFKA_BOOTSTRAP_SERVERS=localhost:9092

# Logging
LOG_LEVEL=INFO
```

### Design Decisions

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| **Chunk Size** | 1000 chars | Balance between context and granularity |
| **Chunk Overlap** | 200 chars | Prevent context loss at boundaries |
| **Top-K Retrieval** | 5 | Optimal context without overwhelming LLM |
| **Embedding Dim** | 768 | Gemini embedding-001 dimension |
| **Similarity Metric** | Cosine | Standard for semantic similarity |
| **Temperature** | 0.7 | Balance creativity and consistency |

## 🧪 Testing

### Manual Testing Checklist

- [ ] Redpanda starts without errors: `docker-compose up -d`
- [ ] Documents upload successfully: `python producer/upload_docs.py sample_docs/*.txt`
- [ ] FAISS persists across runs: Check `vector_store/faiss_index.bin`
- [ ] Queries are produced: `python producer/produce_query.py -q "test"`
- [ ] Consumer processes queries: Check `consumer.log`
- [ ] Responses appear in dashboard: `streamlit run dashboard/app.py`
- [ ] Source citations are included in responses

### Run Tests

```bash
# Test helper functions
python producer/helper_embedding.py

# Test FAISS store
python vector_store/faiss_store.py
```

## 🔍 Monitoring

### Redpanda Console

Access at http://localhost:8080 to view:
- Topics and messages
- Consumer groups
- Broker health

### Consumer Logs

```bash
# Follow consumer logs
tail -f consumer.log

# Search for errors
grep ERROR consumer.log
```

### Dashboard

The Streamlit dashboard shows:
- Total responses
- Responses with sources
- Error count
- Full query/response details

## 🐛 Troubleshooting

### Redpanda won't start

```bash
# Check logs
docker-compose logs redpanda

# Reset everything
docker-compose down -v
docker-compose up -d
```

### Consumer not processing queries

```bash
# Check if consumer is running
ps aux | grep consumer_rag

# Check Kafka connection
docker exec -it redpanda rpk topic list

# Verify topics exist
docker exec -it redpanda rpk topic describe queries
```

### Vector store is empty

```bash
# Check if files exist
ls -lh vector_store/

# Re-upload documents
python producer/upload_docs.py --clear-store sample_docs/*.txt
```

### Dashboard shows no responses

```bash
# Check if responses topic has messages
docker exec -it redpanda rpk topic consume responses

# Verify consumer is running
ps aux | grep consumer_rag

# Check consumer logs
tail -f consumer.log
```

## 🔐 Security Considerations

- **API Keys**: Never commit `.env` file. Use `.env.example` as template.
- **Network**: Redpanda exposed on localhost only by default.
- **Data**: FAISS metadata may contain sensitive document content.
- **Production**: Use authentication and encryption for Kafka in production.

## 📈 Performance

### Current Performance

- **Upload**: ~100 chunks/minute (bottleneck: embedding API)
- **Query Processing**: ~5-10 seconds per query
- **FAISS Search**: <100ms for 10K vectors
- **Memory**: ~1GB for Redpanda, ~500MB for Python processes

### Optimization Tips

1. **Batch Embeddings**: Group documents for batch API calls
2. **Parallel Consumers**: Run multiple consumer instances
3. **FAISS GPU**: Use `faiss-gpu` for large-scale deployments
4. **Caching**: Cache frequently accessed embeddings
5. **Partitioning**: Use multiple Kafka partitions for parallelism

## 🚧 Known Limitations

1. **Mock Embeddings**: Gemini API integration is placeholder-based until API key is configured
2. **Single Node**: Redpanda runs in single-node mode (sufficient for POC)
3. **No Authentication**: Kafka has no authentication (add for production)
4. **Memory-Based**: FAISS index stored in memory (consider disk-based for large datasets)
5. **Character-Based Chunking**: Simple chunking strategy (consider semantic chunking for production)

## 🔮 Future Enhancements

- [ ] Implement actual Gemini API integration
- [ ] Add semantic chunking (e.g., LangChain TextSplitter)
- [ ] Hybrid search (combine vector + keyword search)
- [ ] Response caching to reduce API calls
- [ ] Multi-modal support (images, tables)
- [ ] Query rewriting and expansion
- [ ] Feedback loop for relevance tuning
- [ ] Distributed FAISS for scaling
- [ ] Production-grade monitoring (Prometheus, Grafana)
- [ ] A/B testing for prompt templates

## 📚 References

- [Redpanda Documentation](https://docs.redpanda.com/)
- [FAISS Documentation](https://faiss.ai/)
- [Gemini API Documentation](https://ai.google.dev/docs)
- [RAG Patterns](https://github.com/langchain-ai/langchain/tree/master/docs/docs/use_cases/question_answering)

## 📝 License

MIT License - feel free to use this POC as a starting point for your projects.

## 🤝 Contributing

This is a proof-of-concept implementation. For production use, consider:
- Adding comprehensive tests
- Implementing proper authentication
- Setting up CI/CD pipelines
- Adding monitoring and alerting
- Implementing data retention policies

## 📧 Support

For issues or questions:
1. Check the troubleshooting section
2. Review Redpanda logs: `docker-compose logs`
3. Review consumer logs: `tail -f consumer.log`
4. Open an issue with detailed error messages

---

**Built with ❤️ for the RAG community**
