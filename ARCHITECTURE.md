# Architecture Overview - POC 3: Streaming RAG

## System Architecture

This POC implements a complete Streaming RAG (Retrieval-Augmented Generation) system using modern streaming and vector database technologies.

## Component Breakdown

### 1. Document Ingestion Pipeline

**Flow**: Documents → Chunking → Embedding → FAISS + Kafka

```
┌─────────────┐
│  Documents  │ (TXT, PDF, MD)
└──────┬──────┘
       │
       ▼
┌──────────────────┐
│  upload_docs.py  │
│  - Read files    │
│  - Chunk (1000c) │
│  - Generate emb  │
└────────┬─────────┘
         │
         ├──────────────────┐
         ▼                  ▼
┌─────────────────┐  ┌──────────────┐
│  FAISS Store    │  │  Redpanda    │
│  - Vectors      │  │  "documents" │
│  - Metadata     │  │   topic      │
└─────────────────┘  └──────────────┘
```

**Key Features**:
- Character-based chunking with 200-char overlap
- Batch embedding generation
- L2 normalization for cosine similarity
- Metadata persistence (pickle)
- Atomic operations with error handling

### 2. Query Processing Pipeline

**Flow**: User Query → Kafka → Consumer → Retrieval → Generation → Response

```
┌─────────────┐
│    User     │
└──────┬──────┘
       │
       ▼
┌──────────────────┐
│ produce_query.py │
│ - Add UUID       │
│ - Timestamp      │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│    Redpanda      │
│  "queries" topic │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│ consumer_rag.py  │
│ 1. Embed query   │
│ 2. FAISS search  │
│ 3. Build prompt  │
│ 4. Gemini LLM    │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│    Redpanda      │
│ "responses" topic│
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│   Dashboard      │
│   (Streamlit)    │
└──────────────────┘
```

### 3. Vector Store (FAISS)

**Implementation**: `vector_store/faiss_store.py`

```python
# Index Type: IndexFlatIP (Inner Product)
# Why: With L2-normalized vectors, inner product = cosine similarity
# Performance: O(n) search, suitable for up to ~1M vectors

FAISSVectorStore:
  - dimension: 768 (Gemini embedding-001)
  - index: faiss.IndexFlatIP
  - metadata: List[Dict] with pickle persistence
  - Methods:
    • add(embeddings, metadata_list)
    • search(query_embedding, top_k)
    • save() / load()
```

**Design Decision**: IndexFlatIP vs IndexIVFFlat
- **Chosen**: IndexFlatIP (brute force)
- **Why**: Simplicity, accuracy, sufficient for POC scale (<100K docs)
- **Future**: IndexIVFFlat or IndexHNSW for larger scale

### 4. Embedding & Generation

**Implementation**: `helper_embedding.py` (in both producer/ and consumer/)

```python
gemini_embed(texts, task_type):
  Input: List[str]
  Output: List[List[float]] (768-dim)
  Task Types:
    - RETRIEVAL_DOCUMENT: For corpus
    - RETRIEVAL_QUERY: For queries
  
gemini_complete(prompt, temperature, ...):
  Input: str (with context)
  Output: str (generated response)
  
normalize_embedding(embedding):
  Converts to unit vector (L2 norm = 1)
  Required for cosine similarity with IndexFlatIP
```

**Current Status**: Mock implementation with placeholders
- Returns random embeddings for development
- Includes comprehensive TODO comments
- Ready for Gemini API integration

### 5. Streaming Layer (Redpanda)

**Topics**:

1. **documents** (optional metadata stream)
   - Key: `doc_id:chunk_id`
   - Value: JSON metadata
   - Purpose: Audit trail, analytics

2. **queries**
   - Key: `query_id` (UUID)
   - Value: JSON with query text, timestamp, metadata
   - Purpose: Decouples query submission from processing

3. **responses**
   - Key: `query_id` (UUID)
   - Value: JSON with answer, sources, scores
   - Purpose: Enables multiple consumers (dashboard, logger, etc.)

**Configuration**:
```yaml
Mode: dev-container
Memory: 1G
Partitions: 1 (sufficient for POC)
Replication: 1 (single node)
Auto-create topics: Enabled
```

### 6. RAG Prompt Engineering

**Template Structure**:

```
[SYSTEM INSTRUCTION]
You are a helpful AI assistant that answers questions based on provided context.
Always cite sources using [doc_id:chunk_id] format.

[RETRIEVED CONTEXT]
Source [doc1:0] (relevance: 0.856):
<chunk text>

Source [doc1:1] (relevance: 0.824):
<chunk text>

... (top-5 chunks)

[USER QUESTION]
<user query>

Please provide a comprehensive answer based on the context above.
```

**Design Choices**:
- Top-K = 5: Balance between context richness and LLM capacity
- Source citation: Enables verification and transparency
- Relevance scores: Helps users assess confidence
- System instruction: Guides model behavior (honesty, citation)

## Data Flow Example

### Example: "What is supervised learning?"

1. **Query Production**
   ```json
   {
     "query_id": "550e8400-e29b-41d4-a716-446655440000",
     "query": "What is supervised learning?",
     "timestamp": "2024-01-15T10:30:00Z"
   }
   ```

2. **Consumer Processing**
   - Embed query → [0.12, -0.43, ..., 0.87] (768-dim)
   - Normalize → unit vector
   - FAISS search → top-5 chunks from machine_learning.txt

3. **Retrieval Results**
   ```
   1. [ml:2] score=0.89 - "Supervised learning algorithms..."
   2. [ml:3] score=0.85 - "Common applications include..."
   3. [ml:1] score=0.78 - "Machine learning is a subset..."
   4. [ml:5] score=0.72 - "Popular supervised learning..."
   5. [ml:8] score=0.68 - "Classification and regression..."
   ```

4. **LLM Generation**
   - Build prompt with 5 chunks
   - Call Gemini (temperature=0.7)
   - Generate answer with citations

5. **Response Production**
   ```json
   {
     "query_id": "550e8400-e29b-41d4-a716-446655440000",
     "query": "What is supervised learning?",
     "answer": "Supervised learning is a machine learning approach where...[ml:2] Applications include...[ml:3]",
     "sources": [
       {"doc_id": "ml", "chunk_id": 2, "score": 0.89, "text_preview": "..."},
       ...
     ],
     "response_timestamp": "2024-01-15T10:30:05Z"
   }
   ```

## Scalability Considerations

### Current Capacity
- **Documents**: ~10K chunks (optimal)
- **Queries**: ~10-20 QPS (single consumer)
- **Storage**: ~100MB (vectors + metadata)
- **Latency**: ~5-10s per query

### Scaling Strategies

**Horizontal Scaling**:
```
Queries Topic (3 partitions)
     ↓
Consumer Group (3 instances)
     ↓
Shared FAISS Store (read-only)
```

**Vertical Scaling**:
- FAISS GPU for faster search
- Batch processing for queries
- Embedding cache for common queries

**Future Optimizations**:
1. **FAISS Sharding**: Distribute vectors across nodes
2. **Kafka Partitioning**: Parallel query processing
3. **Embedding Cache**: Redis for frequently accessed embeddings
4. **Response Cache**: Cache answers for exact query matches
5. **Hybrid Search**: Combine vector + keyword (BM25)

## Error Handling & Resilience

### Producer Resilience
- Retry logic for Kafka failures
- Batch processing with progress tracking
- Graceful degradation on embedding failures

### Consumer Resilience
- Signal handlers (SIGINT, SIGTERM)
- Exception catching per query
- Error responses published to topic
- Automatic reconnection to Kafka
- Backoff for rate limits (placeholder)

### FAISS Resilience
- Atomic save operations
- Backup on successful writes
- Validation on load
- Fallback to empty index

## Monitoring & Observability

### Logs
- Structured logging (timestamp, level, message)
- Per-component log files
- Error tracking with stack traces

### Metrics (Future)
- Query latency (p50, p95, p99)
- Retrieval accuracy
- Embedding generation time
- Kafka lag
- Error rates

### Dashboard
- Real-time response monitoring
- Source quality assessment
- Query patterns analysis

## Security Considerations

### Current State (POC)
- No authentication on Kafka
- No encryption in transit
- API keys in .env file
- Local deployment only

### Production Requirements
1. **Authentication**: SASL/SCRAM for Kafka
2. **Encryption**: TLS for all connections
3. **API Key Management**: Vault or KMS
4. **Access Control**: RBAC for topics
5. **Data Privacy**: PII filtering, GDPR compliance
6. **Rate Limiting**: Per-user query limits

## Testing Strategy

### Unit Tests (Future)
- Vector normalization
- Chunking logic
- FAISS operations
- Kafka serialization

### Integration Tests
- End-to-end query flow
- Document upload pipeline
- Consumer crash recovery
- FAISS persistence

### Manual Testing
- demo.sh for E2E validation
- Sample queries included
- Dashboard for visual verification

## Deployment Options

### Development (Current)
```bash
docker-compose up -d  # Redpanda
python consumer/consumer_rag.py &
streamlit run dashboard/app.py
```

### Production (Future)
- Kubernetes for orchestration
- Helm charts for deployment
- Prometheus + Grafana for monitoring
- ELK stack for log aggregation
- Separate FAISS service (gRPC)

## Technology Choices Rationale

| Component | Choice | Alternatives | Reasoning |
|-----------|--------|--------------|-----------|
| Streaming | Redpanda | Kafka, Pulsar | Kafka-compatible, simpler ops, better performance |
| Vector DB | FAISS | Pinecone, Weaviate | Open-source, local, no API limits |
| Embeddings | Gemini | OpenAI, Cohere | Good quality, competitive pricing |
| LLM | Gemini | GPT-4, Claude | Integration ease, performance |
| Dashboard | Streamlit | Gradio, Flask | Rapid prototyping, built-in widgets |
| Language | Python | Go, Java | ML/AI ecosystem, rapid development |

## Known Limitations

1. **Mock Embeddings**: Gemini API not yet integrated
2. **Single Node**: Redpanda not clustered
3. **In-Memory FAISS**: Limited by RAM
4. **Character Chunking**: Naive, may split sentences
5. **No Caching**: Repeated queries regenerate responses
6. **No Auth**: Open access (development only)
7. **Synchronous**: Consumer processes one query at a time

## Future Roadmap

### Phase 1 (Immediate)
- ✅ POC implementation
- ⬜ Gemini API integration
- ⬜ Comprehensive tests
- ⬜ Performance benchmarks

### Phase 2 (Short-term)
- ⬜ Semantic chunking (LangChain)
- ⬜ Hybrid search (vector + BM25)
- ⬜ Query rewriting
- ⬜ Response caching
- ⬜ Multi-modal support

### Phase 3 (Long-term)
- ⬜ Distributed FAISS
- ⬜ Multi-consumer parallelism
- ⬜ Production hardening
- ⬜ A/B testing framework
- ⬜ User feedback loop

---

**Document Version**: 1.0  
**Last Updated**: 2024-01-15  
**Status**: POC Complete
