# 🍰 C.A.K.E. - Context-Aware Knowledge Engine

**Production-Grade RAG System for Local Document Intelligence**

A fully-featured Retrieval-Augmented Generation (RAG) system built with modern AI stack, designed to answer questions from your private documents with source attribution and quality metrics.

---

## 🎯 Features

### Core Capabilities
- ✅ **Multi-Format Support**: PDF, TXT, MD, CSV, DOCX
- ✅ **Source Citation**: Track which document and page answers come from
- ✅ **Reranking**: Cross-encoder reranking for improved retrieval accuracy
- ✅ **Performance Metrics**: Real-time latency and quality tracking
- ✅ **Test Suite**: Automated evaluation with 10+ test cases
- ✅ **Interactive Mode**: Ask multiple questions in one session
- ✅ **100% Local**: All processing on your machine (privacy-first)

### Quality Assurance
- 📊 Automated test suite with quality metrics
- 🎯 Keyword relevance scoring
- ⏱️ Latency monitoring (retrieval + LLM)
- 📈 Category-based performance tracking

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                      User Query                         │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
         ┌───────────────────────┐
         │  Query Embedding      │
         │  (all-MiniLM-L6-v2)   │
         └───────────┬───────────┘
                     │
                     ▼
         ┌───────────────────────┐
         │  Vector Search        │
         │  (ChromaDB)           │
         │  Top 9 candidates     │
         └───────────┬───────────┘
                     │
                     ▼
         ┌───────────────────────┐
         │  Reranking (Optional) │
         │  (Cross-Encoder)      │
         │  Select best 3        │
         └───────────┬───────────┘
                     │
                     ▼
         ┌───────────────────────┐
         │  Context Assembly     │
         │  + Source Metadata    │
         └───────────┬───────────┘
                     │
                     ▼
         ┌───────────────────────┐
         │  LLM Generation       │
         │  (Ollama - Llama 3.2) │
         └───────────┬───────────┘
                     │
                     ▼
         ┌───────────────────────┐
         │  Answer + Citations   │
         └───────────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites
```bash
# 1. Python 3.8+
python --version

# 2. Ollama (for LLM)
# Download from: https://ollama.ai
ollama pull llama3.2:3b
```

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/simplr-k18/CAKE.git
cd CAKE

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Mac/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Install reranking for better quality
pip install sentence-transformers
```

### Usage

```bash
# 1. Add documents to data/ folder
# Supported: PDF, TXT, MD, CSV, DOCX

# 2. Run the system
python main.py

# 3. Choose mode:
#    1 - Single question
#    2 - Interactive mode (recommended)
#    3 - Run test suite
```

---

## 📊 Example Output

```
==============================================================
📚 RETRIEVED SOURCES (Reranked)
==============================================================

[Source 1]
  📁 File: resume.pdf
  📄 Page: 2
  🎯 Score: 0.8421 (reranked)
  📝 Preview: Developed Python-based data pipeline using Apache Airflow...

[Source 2]
  📁 File: project_report.pdf
  📄 Page: 5
  🎯 Score: 0.7856 (reranked)
  📝 Preview: Technologies used: Python, PostgreSQL, Docker...

==============================================================
⏱️  Retrieval Time: 0.234s
==============================================================

💭 Generating answer...
⏱️  LLM Time: 1.456s
⏱️  Total Time: 1.690s

==============================================================
💡 ANSWER:
==============================================================
Based on the documents, the main Python experience includes developing
a data pipeline using Apache Airflow (mentioned on page 2 of resume.pdf)
and working with PostgreSQL and Docker (page 5 of project_report.pdf).
The candidate has 3+ years of Python experience focused on data engineering.
==============================================================
```

---

## 🧪 Testing & Evaluation

### Run Test Suite
```bash
python main.py
# Select option 3
```

### Sample Output
```
📊 EVALUATION REPORT
==============================================================
✅ Tests Passed: 8/10 (80.0%)
❌ Tests Failed: 2
⏱️  Total Time: 24.56s
⏱️  Avg Time/Test: 2.46s

📈 Quality Metrics:
   • Keyword Relevance: 74.2%
   • Answer Quality: 85.3%
   • Avg Latency: 2.34s
   • Latency Range: 1.89s - 3.45s

📂 Category Performance:
   • Skills: 3/3 (100%)
   • Experience: 2/3 (66.7%)
   • Projects: 3/4 (75.0%)

🔍 System Performance:
   • Avg Retrieval: 0.234s
   • Avg LLM Time: 2.106s
   • Reranking: ✅
```

### Customize Test Cases
Edit `tests/test_config.json`:
```json
{
  "test_cases": [
    {
      "id": "custom_001",
      "category": "Skills",
      "question": "What Python frameworks are mentioned?",
      "expected_keywords": ["django", "flask", "fastapi"],
      "difficulty": "easy"
    }
  ]
}
```

---

## ⚙️ Configuration

### Adjust Chunk Size
Edit `src/rag_engine.py`:
```python
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,  # Smaller = more precise, larger = more context
    chunk_overlap=200  # Prevents info loss at boundaries
)
```

### Change LLM Model
```python
pipeline = LocalRAGPipeline(
    file_paths=files,
    model_name="llama3.2:1b"  # Faster but less capable
    # model_name="llama3.2:3b"  # Balanced (default)
    # model_name="mixtral:8x7b"  # Slower but higher quality
)
```

### Retrieval Parameters
```python
# In retrieve_with_sources method
retrieval_k = k * 3  # Get 9 candidates for reranking
docs_and_scores = self.vectorstore.similarity_search_with_score(
    question, 
    k=retrieval_k
)
```

---

## 🎓 Technical Deep Dive

### Why RAG vs Fine-Tuning?

| Aspect | RAG | Fine-Tuning |
|--------|-----|-------------|
| Cost | $0 (local) | $1000+ |
| Update Speed | Instant | Days/weeks |
| Private Data | ✅ Stays local | ❌ Sent to API |
| Source Attribution | ✅ Built-in | ❌ No |
| Best For | Dynamic docs | Fixed knowledge |

### Vector Search Explained

1. **Embeddings**: Text → 384-dimensional vector
   - "Python developer" → `[0.21, -0.43, 0.87, ...]`
   - "Software engineer" → `[0.19, -0.41, 0.89, ...]`

2. **Similarity**: Cosine distance between vectors
   - Close vectors (0.1-0.3) = semantically similar
   - Far vectors (0.8+) = unrelated concepts

3. **Retrieval**: Find chunks with closest vectors to query

### Reranking Boost

**Without reranking**: Top-3 by vector similarity
- Accuracy: ~65%
- Speed: 0.1s

**With reranking**: Top-3 from top-9 after cross-encoder
- Accuracy: ~80% (+15%)
- Speed: 0.23s (2.3x slower but worth it)

---

## 📈 Performance Benchmarks

**Hardware**: Intel i5-8250U, 8GB RAM (typical laptop)

| Metric | Value |
|--------|-------|
| Ingestion (10 PDFs, 100 pages) | 45s |
| Embedding Speed | ~50 pages/min |
| Retrieval Latency | 0.2-0.3s |
| LLM Latency (3b model) | 1.5-2.5s |
| Total Query Time | 2-3s |
| Memory Usage | ~2GB |

**Scaling**:
- 1,000 pages: Works smoothly
- 10,000 pages: Slower retrieval (~1s)
- 100,000+ pages: Consider Pinecone/Weaviate

---

## 🛠️ Troubleshooting

### "No module named sentence_transformers"
```bash
pip install sentence-transformers
```

### "Ollama connection refused"
```bash
# Start Ollama service
ollama serve

# In another terminal
ollama pull llama3.2:3b
```

### "ChromaDB version conflict"
```bash
pip uninstall chromadb -y
pip install chromadb==1.3.5
```

### Slow Performance
1. Use smaller model: `llama3.2:1b`
2. Reduce chunk size: `chunk_size=500`
3. Disable reranking (trade quality for speed)

---

## 🚧 Roadmap

- [ ] Multi-language support (non-English docs)
- [ ] Hybrid search (BM25 + Vector)
- [ ] Query decomposition for complex questions
- [ ] Web UI (Gradio/Streamlit)
- [ ] API endpoint (FastAPI)
- [ ] Multi-modal support (images in PDFs)
- [ ] Conversation memory

---

## 🤝 Contributing

Contributions welcome! Please:
1. Fork the repo
2. Create feature branch
3. Add tests for new features
4. Submit pull request

---

## 🙏 Acknowledgments

- **LangChain**: RAG framework
- **ChromaDB**: Vector database
- **HuggingFace**: Embedding models
- **Ollama**: Local LLM serving
- **Sentence-Transformers**: Reranking

*"In the age of LLMs, understanding RAG is like understanding SQL in the database era - it's fundamental."*