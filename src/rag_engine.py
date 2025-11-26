import os
import time
from typing import List, Dict, Tuple
from pathlib import Path

# Document Loaders for different file types
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    CSVLoader,
    UnstructuredMarkdownLoader
)
from langchain_community.document_loaders import Docx2txtLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

try:
    from langchain_ollama import ChatOllama
except ImportError:
    from langchain_community.chat_models import ChatOllama

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

class LocalRAGPipeline:
    """
    Production-grade RAG pipeline with:
    - Multi-file & multi-format support
    - Source citation with confidence scores
    - Reranking for better retrieval
    - Performance metrics
    """
    
    # Supported file extensions
    SUPPORTED_FORMATS = {
        '.pdf': PyPDFLoader,
        '.txt': TextLoader,
        '.md': UnstructuredMarkdownLoader,
        '.csv': CSVLoader,
        '.docx': Docx2txtLoader,
    }
    
    def __init__(self, file_paths: List[str] = None, model_name: str = "llama3.2:3b"):
        """
        Initialize RAG pipeline.
        
        Args:
            file_paths: List of file paths (PDF, TXT, MD, CSV, DOCX)
            model_name: Ollama model to use
        """
        self.file_paths = file_paths if file_paths else []
        self.model_name = model_name
        self.vector_db_path = os.path.join(os.path.dirname(__file__), "..", "chroma_db")
        
        # Performance tracking
        self.metrics = {
            'total_queries': 0,
            'total_latency': 0.0,
            'retrieval_times': [],
            'llm_times': []
        }
        
        # Initialize LLM
        print(f"🤖 Initializing Ollama with model: {self.model_name}...")
        self.llm = ChatOllama(model=self.model_name, temperature=0)
        
        # Initialize Embeddings
        print("🧠 Initializing Embedding Model (runs locally on CPU)...")
        self.embedding_function = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        
        # Initialize reranker (optional, improves quality)
        self.use_reranking = False
        try:
            from sentence_transformers import CrossEncoder
            self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
            self.use_reranking = True
            print("✨ Reranker loaded! (Will improve retrieval accuracy)")
        except Exception as e:
            print("⚠️  Reranker not available (install sentence-transformers for better quality)")
    
    def _get_loader_for_file(self, file_path: str):
        """Returns appropriate loader based on file extension."""
        ext = Path(file_path).suffix.lower()
        
        if ext not in self.SUPPORTED_FORMATS:
            raise ValueError(f"Unsupported file type: {ext}. Supported: {list(self.SUPPORTED_FORMATS.keys())}")
        
        loader_class = self.SUPPORTED_FORMATS[ext]
        
        # Special handling for CSV (needs encoding)
        if ext == '.csv':
            return loader_class(file_path, encoding='utf-8')
        # Special handling for TXT (needs encoding)
        elif ext == '.txt':
            return loader_class(file_path, encoding='utf-8')
        else:
            return loader_class(file_path)
    
    def run_ingestion(self):
        """Loads multiple files (any supported format), splits, and creates Vector Database."""
        if not self.file_paths:
            raise ValueError("No files specified!")
        
        all_docs = []
        successful_files = 0
        
        print("\n" + "="*60)
        print("📥 INGESTION PROCESS")
        print("="*60)
        
        for file_path in self.file_paths:
            if not os.path.exists(file_path):
                print(f"⚠️  Skipping (not found): {file_path}")
                continue
            
            file_name = os.path.basename(file_path)
            file_ext = Path(file_path).suffix.lower()
            
            print(f"\n📄 Processing: {file_name} ({file_ext})")
            
            try:
                loader = self._get_loader_for_file(file_path)
                docs = loader.load()
                
                # Add metadata to each document
                for i, doc in enumerate(docs):
                    doc.metadata['source'] = file_name
                    doc.metadata['full_path'] = file_path
                    doc.metadata['file_type'] = file_ext
                    doc.metadata['page'] = doc.metadata.get('page', i + 1)
                
                all_docs.extend(docs)
                successful_files += 1
                print(f"   ✅ Loaded {len(docs)} pages/chunks")
                
            except Exception as e:
                print(f"   ❌ Error loading {file_name}: {e}")
        
        if not all_docs:
            raise ValueError("No documents were successfully loaded!")
        
        print(f"\n📊 Summary: {successful_files}/{len(self.file_paths)} files loaded successfully")
        
        # Split all documents
        print("\n✂️  Splitting documents into chunks...")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )
        splits = text_splitter.split_documents(all_docs)
        print(f"   ✅ Created {len(splits)} chunks from {len(all_docs)} pages")
        
        # Create vector database
        print("\n🔮 Creating Vector Database (this may take a minute)...")
        start_time = time.time()
        
        self.vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=self.embedding_function,
            persist_directory=self.vector_db_path
        )
        
        elapsed = time.time() - start_time
        print(f"✅ Vector Database Created in {elapsed:.2f}s!")
        print("="*60 + "\n")

    def _rerank_documents(self, query: str, docs_and_scores: List[Tuple]) -> List[Tuple]:
        """Rerank documents using cross-encoder for better relevance."""
        if not self.use_reranking or len(docs_and_scores) <= 1:
            return docs_and_scores
        
        # Prepare pairs for reranking
        pairs = [[query, doc.page_content] for doc, _ in docs_and_scores]
        
        # Get reranking scores
        rerank_scores = self.reranker.predict(pairs)
        
        # Combine documents with new scores
        reranked = [(doc, float(score)) for (doc, _), score in zip(docs_and_scores, rerank_scores)]
        
        # Sort by reranking score (higher is better for cross-encoder)
        reranked.sort(key=lambda x: x[1], reverse=True)
        
        return reranked

    def retrieve_with_sources(self, question: str, k: int = 3) -> Dict:
        """
        Retrieves relevant chunks with similarity scores and metadata.
        Includes reranking if available.
        """
        if not hasattr(self, 'vectorstore'):
            self.vectorstore = Chroma(
                persist_directory=self.vector_db_path, 
                embedding_function=self.embedding_function
            )
        
        start_time = time.time()
        
        # Initial retrieval (get more candidates for reranking)
        retrieval_k = k * 3 if self.use_reranking else k
        docs_and_scores = self.vectorstore.similarity_search_with_score(question, k=retrieval_k)
        
        # Rerank if available
        if self.use_reranking:
            docs_and_scores = self._rerank_documents(question, docs_and_scores)
            docs_and_scores = docs_and_scores[:k]  # Take top k after reranking
        
        retrieval_time = time.time() - start_time
        self.metrics['retrieval_times'].append(retrieval_time)
        
        contexts = []
        sources = []
        
        print("\n" + "="*60)
        print("📚 RETRIEVED SOURCES" + (" (Reranked)" if self.use_reranking else ""))
        print("="*60)
        
        for i, (doc, score) in enumerate(docs_and_scores, 1):
            contexts.append(doc.page_content)
            
            source_info = {
                'file': doc.metadata.get('source', 'Unknown'),
                'page': doc.metadata.get('page', 'N/A'),
                'file_type': doc.metadata.get('file_type', 'unknown'),
                'score': round(score, 4),
                'preview': doc.page_content[:150] + "..."
            }
            sources.append(source_info)
            
            # Display source information
            print(f"\n[Source {i}]")
            print(f"  📁 File: {source_info['file']}")
            print(f"  📄 Page: {source_info['page']}")
            print(f"  🎯 Score: {source_info['score']:.4f}" + 
                  (" (reranked)" if self.use_reranking else " (lower=better)"))
            print(f"  📝 Preview: {source_info['preview']}")
        
        print("="*60)
        print(f"⏱️  Retrieval Time: {retrieval_time:.3f}s")
        print("="*60 + "\n")
        
        return {
            'contexts': contexts,
            'sources': sources,
            'retrieval_time': retrieval_time
        }

    def query(self, question: str) -> str:
        """Retrieves context with sources and generates an answer."""
        
        total_start = time.time()
        
        # Retrieve documents with source tracking
        retrieval_result = self.retrieve_with_sources(question, k=3)
        
        # Combine contexts for LLM
        combined_context = "\n\n".join(retrieval_result['contexts'])
        
        # Enhanced prompt template with strict grounding
        template = """Answer the question based ONLY on the following context.
If the context doesn't contain enough information, say "I don't have enough information in the provided documents to answer this question."

Context:
{context}

Question: {question}

Answer (be specific and mention which document/page if relevant):"""
        
        prompt = ChatPromptTemplate.from_template(template)
        
        chain = (
            {"context": lambda _: combined_context, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        
        print(f"💭 Generating answer...")
        llm_start = time.time()
        answer = chain.invoke(question)
        llm_time = time.time() - llm_start
        
        total_time = time.time() - total_start
        
        # Update metrics
        self.metrics['total_queries'] += 1
        self.metrics['total_latency'] += total_time
        self.metrics['llm_times'].append(llm_time)
        
        print(f"⏱️  LLM Time: {llm_time:.3f}s")
        print(f"⏱️  Total Time: {total_time:.3f}s\n")
        
        return answer
    
    def get_performance_stats(self) -> Dict:
        """Returns performance statistics."""
        if self.metrics['total_queries'] == 0:
            return {"message": "No queries executed yet"}
        
        avg_retrieval = sum(self.metrics['retrieval_times']) / len(self.metrics['retrieval_times'])
        avg_llm = sum(self.metrics['llm_times']) / len(self.metrics['llm_times'])
        avg_total = self.metrics['total_latency'] / self.metrics['total_queries']
        
        return {
            'total_queries': self.metrics['total_queries'],
            'avg_retrieval_time': round(avg_retrieval, 3),
            'avg_llm_time': round(avg_llm, 3),
            'avg_total_time': round(avg_total, 3),
            'reranking_enabled': self.use_reranking
        }
    
    def interactive_mode(self):
        """Run an interactive Q&A session with source citation."""
        print("\n" + "="*60)
        print("🍰 C.A.K.E. - CONTEXT-AWARE KNOWLEDGE ENGINE")
        print("="*60)
        print("Commands:")
        print("  • Type your question to get an answer")
        print("  • 'stats' - Show performance statistics")
        print("  • 'quit' - Exit")
        print("="*60 + "\n")
        
        while True:
            question = input("\n❓ Your Question: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                # Show final stats
                stats = self.get_performance_stats()
                if stats.get('total_queries', 0) > 0:
                    print("\n" + "="*60)
                    print("📊 SESSION STATISTICS")
                    print("="*60)
                    print(f"Total Queries: {stats['total_queries']}")
                    print(f"Avg Retrieval Time: {stats['avg_retrieval_time']}s")
                    print(f"Avg LLM Time: {stats['avg_llm_time']}s")
                    print(f"Avg Total Time: {stats['avg_total_time']}s")
                    print(f"Reranking: {'✅ Enabled' if stats['reranking_enabled'] else '❌ Disabled'}")
                    print("="*60)
                print("\n👋 Goodbye!")
                break
            
            if question.lower() == 'stats':
                stats = self.get_performance_stats()
                print("\n" + "="*60)
                print("📊 PERFORMANCE STATISTICS")
                print("="*60)
                if stats.get('total_queries', 0) > 0:
                    print(f"Total Queries: {stats['total_queries']}")
                    print(f"Avg Retrieval Time: {stats['avg_retrieval_time']}s")
                    print(f"Avg LLM Time: {stats['avg_llm_time']}s")
                    print(f"Avg Total Time: {stats['avg_total_time']}s")
                    print(f"Reranking: {'✅ Enabled' if stats['reranking_enabled'] else '❌ Disabled'}")
                else:
                    print("No queries executed yet.")
                print("="*60)
                continue
                
            if not question:
                continue
                
            try:
                answer = self.query(question)
                print("\n" + "="*60)
                print("💡 ANSWER:")
                print("="*60)
                print(answer)
                print("="*60)
            except Exception as e:
                print(f"❌ Error: {e}")
                print("Tip: Make sure Ollama is running ('ollama serve' in terminal)")