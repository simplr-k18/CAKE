# 🚀 Complete Installation Guide

## Step-by-Step Setup for C.A.K.E.

---

## 📋 Prerequisites Check

Before starting, verify you have:

```bash
# 1. Python 3.8 or higher
python --version
# Expected: Python 3.8.x or higher

# 2. pip installed
pip --version

# 3. Git (optional, for cloning)
git --version
```

---

## 🔧 Installation Steps

### Step 1: Install Ollama (LLM Server)

**Windows:**
1. Download from: https://ollama.ai/download
2. Run the installer
3. Open Command Prompt and verify:
```bash
ollama --version
```

**Mac/Linux:**
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

### Step 2: Download LLM Model

```bash
# Pull the model (one-time, ~2GB download)
ollama pull llama3.2:3b

# Verify it's installed
ollama list

# Start Ollama server (keep this running)
ollama serve
```

### Step 3: Project Setup

```bash
# Navigate to your project
cd D:\CAKE

# Verify you're in the right place
dir
# You should see: main.py, src/, data/, etc.
```

### Step 4: Create Virtual Environment

```bash
# Create venv
python -m venv venv

# Activate it
venv\Scripts\activate

# You should see (venv) in your prompt
```

### Step 5: Install All Dependencies

```bash
# Install from requirements.txt
pip install -r requirements.txt

# This will install:
# - LangChain ecosystem
# - ChromaDB (vector database)
# - Sentence Transformers (embeddings + reranking)
# - Document loaders (PDF, DOCX, etc.)
# - All utilities

# Expected time: 2-5 minutes
```

### Step 6: Verify Installation

```bash
# Test imports
python -c "from src.rag_engine import LocalRAGPipeline; print('✅ RAG Engine OK')"
python -c "from src.evaluator import RAGEvaluator; print('✅ Evaluator OK')"
python -c "import sentence_transformers; print('✅ Reranking OK')"
```

### Step 7: Create Required Folders

```bash
# Create tests folder for test config
mkdir tests

# Verify structure
tree /F
# or
dir
```

### Step 8: Add Your Documents

```bash
# Copy your documents to data/ folder
# Supported formats:
# - PDF (.pdf)
# - Text (.txt)
# - Markdown (.md)
# - CSV (.csv)
# - Word (.docx)

# Example:
copy "C:\Users\YourName\Documents\resume.pdf" "D:\CAKE\data\"
```

### Step 9: Create Test Config (Optional)

Create `tests/test_config.json`:

```json
{
  "test_suite": {
    "name": "My Document Tests",
    "version": "1.0"
  },
  "test_cases": [
    {
      "id": "test_001",
      "category": "General",
      "question": "What is the main topic of the documents?",
      "expected_keywords": ["topic", "main", "key"],
      "difficulty": "easy"
    }
  ]
}
```

---

## 🎯 First Run

### Interactive Mode (Recommended)

```bash
python main.py
```

You'll see:
```
==============================================================
🍰 C.A.K.E. - Context-Aware Knowledge Engine
   Production-Grade RAG System
==============================================================

📚 Found 3 document(s):
   1. resume.pdf (PDF)
   2. notes.txt (TXT)
   3. project.docx (DOCX)

📊 File types: {'.PDF': 1, '.TXT': 1, '.DOCX': 1}

🚀 Initializing RAG Pipeline...
   • Multi-format support: ✅
   • Source citation: ✅
   • Reranking: ⏳ (checking...)
```

**Choose mode:**
- Press `2` for Interactive Mode
- Type questions
- Type `stats` to see performance
- Type `quit` to exit

---

## 🧪 Run Your First Test

```bash
# Run test suite
python main.py
# Choose option 3

# You'll see detailed evaluation:
# ✅ Tests Passed: X/10
# 📈 Avg Relevance: XX%
# ⏱️  Avg Latency: X.XXs
```

---

## 🐛 Common Issues & Solutions

### Issue 1: "No module named 'sentence_transformers'"
```bash
pip install sentence-transformers
```

### Issue 2: "Ollama connection refused"
**Solution:**
```bash
# Make sure Ollama is running
ollama serve

# In another terminal, verify model
ollama list
```

### Issue 3: "ChromaDB import error"
```bash
pip uninstall chromadb -y
pip install chromadb==1.3.5
```

### Issue 4: "No documents found"
**Solution:**
- Check data/ folder exists
- Verify files are supported formats
- Check file permissions

### Issue 5: Slow performance on first run
**This is normal!**
- First run downloads embedding model (~90MB)
- Creates vector database
- Subsequent runs are fast

### Issue 6: "docx2txt module not found"
```bash
pip install python-docx
```

---

## ⚡ Performance Tips

### For Faster Responses:
```bash
# Use smaller model
ollama pull llama3.2:1b

# Update main.py:
# model_name="llama3.2:1b"
```

### For Better Quality:
```bash
# Use larger model (requires more RAM)
ollama pull llama3.2:7b

# Enable reranking (already installed)
# It's automatic if sentence-transformers is present
```

### For Large Document Sets:
- Reduce chunk_size to 500
- Increase chunk_overlap to 100
- Use SSD for chroma_db storage

---

## 📊 Verify Everything Works

### Quick Test Checklist

```bash
# ✅ 1. Ollama is running
ollama list

# ✅ 2. Documents are in data/
ls data/

# ✅ 3. Virtual environment active
# Should see (venv) in prompt

# ✅ 4. All imports work
python -c "from src.rag_engine import LocalRAGPipeline; print('OK')"

# ✅ 5. Run the system
python main.py
```

---

## 🎓 Next Steps

After successful installation:

1. **Test with your documents**
   - Add 3-5 PDFs to data/
   - Run interactive mode
   - Ask questions about your content

2. **Customize test suite**
   - Edit tests/test_config.json
   - Add domain-specific questions
   - Run evaluation

3. **Optimize performance**
   - Adjust chunk_size
   - Try different models
   - Enable/disable reranking

4. **Extend functionality**
   - Add more file types
   - Implement web UI
   - Create API endpoint

---

## 🆘 Still Having Issues?

### Check System Requirements:
- **RAM**: Minimum 4GB, recommended 8GB
- **Disk**: 5GB free space
- **CPU**: Any modern processor (i3/i5/Ryzen works fine)
- **Internet**: Only for initial downloads

### Debug Mode:
```python
# Add to top of main.py for detailed logging
import logging
logging.basicConfig(level=logging.DEBUG)
```

### Get Help:
1. Check error messages carefully
2. Verify all prerequisites
3. Try reinstalling dependencies
4. Check GitHub issues (if public repo)

---

## ✅ Installation Complete!

If you've reached here and everything works:

```
🎉 Congratulations! C.A.K.E. is ready!

Try asking:
• "What are the main topics in my documents?"
• "Summarize the key points"
• "Find information about [specific topic]"

Happy querying! 🍰
```

---

## 📚 Additional Resources

- **LangChain Docs**: https://python.langchain.com
- **Ollama Models**: https://ollama.ai/library
- **ChromaDB Docs**: https://docs.trychroma.com
- **Sentence Transformers**: https://www.sbert.net