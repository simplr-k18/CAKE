import os
from typing import List, Dict
from langchain_community.document_loaders import PyPDFLoader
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
    Production-grade RAG pipeline with multi-file support and source citation.
    """
    
    def __init__(self, pdf_paths: List[str] = None, model_name: str = "llama3.2:3b"):
        """
        Initialize RAG pipeline.
        
        Args:
            pdf_paths: List of PDF file paths (or single path as list)
            model_name: Ollama model to use
        """
        self.pdf_paths = pdf_paths if pdf_paths else []
        self.model_name = model_name
        self.vector_db_path = os.path.join(os.path.dirname(__file__), "..", "chroma_db")
        
        # Initialize LLM
        print(f"Initializing Ollama with model: {self.model_name}...")
        self.llm = ChatOllama(model=self.model_name, temperature=0)
        
        # Initialize Embeddings
        print("Initializing Embedding Model (this runs locally)...")
        self.embedding_function = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        
    def run_ingestion(self):
        """Loads multiple PDFs, splits them, and creates Vector Database."""
        if not self.pdf_paths:
            raise ValueError("No PDF files specified!")
        
        all_docs = []
        
        for pdf_path in self.pdf_paths:
            if not os.path.exists(pdf_path):
                print(f"⚠️  Skipping (not found): {pdf_path}")
                continue
                
            print(f"📄 Loading: {os.path.basename(pdf_path)}...")
            
            try:
                loader = PyPDFLoader(pdf_path)
                docs = loader.load()
                
                # Add metadata to each document
                for i, doc in enumerate(docs):
                    doc.metadata['source'] = os.path.basename(pdf_path)  # Just filename
                    doc.metadata['full_path'] = pdf_path
                    doc.metadata['page'] = doc.metadata.get('page', i + 1)
                
                all_docs.extend(docs)
                print(f"   ✅ Loaded {len(docs)} pages from {os.path.basename(pdf_path)}")
                
            except Exception as e:
                print(f"   ❌ Error loading {pdf_path}: {e}")
        
        if not all_docs:
            raise ValueError("No documents were successfully loaded!")
        
        # Split all documents
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        splits = text_splitter.split_documents(all_docs)
        print(f"\n✂️  Split {len(all_docs)} pages into {len(splits)} chunks.")
        
        # Create vector database
        print("🔮 Creating Vector Database...")
        self.vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=self.embedding_function,
            persist_directory=self.vector_db_path
        )
        print("✅ Vector Database Created & Saved!")

    def retrieve_with_sources(self, question: str, k: int = 3) -> Dict:
        """
        Retrieves relevant chunks with similarity scores and metadata.
        """
        if not hasattr(self, 'vectorstore'):
            self.vectorstore = Chroma(
                persist_directory=self.vector_db_path, 
                embedding_function=self.embedding_function
            )
        
        # Get documents with similarity scores
        docs_and_scores = self.vectorstore.similarity_search_with_score(question, k=k)
        
        contexts = []
        sources = []
        
        print("\n" + "="*60)
        print("📚 RETRIEVED SOURCES:")
        print("="*60)
        
        for i, (doc, score) in enumerate(docs_and_scores, 1):
            contexts.append(doc.page_content)
            
            source_info = {
                'file': doc.metadata.get('source', 'Unknown'),
                'page': doc.metadata.get('page', 'N/A'),
                'score': round(score, 4),
                'preview': doc.page_content[:150] + "..."
            }
            sources.append(source_info)
            
            # Display source information
            print(f"\n[Source {i}]")
            print(f"  📁 File: {source_info['file']}")
            print(f"  📄 Page: {source_info['page']}")
            print(f"  🎯 Relevance Score: {source_info['score']:.4f} (lower = better)")
            print(f"  📝 Preview: {source_info['preview']}")
        
        print("="*60 + "\n")
        
        return {
            'contexts': contexts,
            'sources': sources
        }

    def query(self, question: str) -> str:
        """Retrieves context with sources and generates an answer."""
        
        # Retrieve documents with source tracking
        retrieval_result = self.retrieve_with_sources(question, k=3)
        
        # Combine contexts for LLM
        combined_context = "\n\n".join(retrieval_result['contexts'])
        
        # Updated prompt template
        template = """Answer the question based ONLY on the following context.
If you use specific information from the context, mention which part it came from.

Context:
{context}

Question: {question}

Answer (be specific and cite your sources if possible):"""
        
        prompt = ChatPromptTemplate.from_template(template)
        
        chain = (
            {"context": lambda _: combined_context, "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )
        
        print(f"💭 Thinking about: '{question}'...")
        answer = chain.invoke(question)
        
        return answer
    
    def interactive_mode(self):
        """Run an interactive Q&A session with source citation."""
        print("\n" + "="*60)
        print("🍰 C.A.K.E. - CONTEXT-AWARE KNOWLEDGE ENGINE")
        print("="*60)
        print("Type your questions (or 'quit' to exit)")
        print("="*60 + "\n")
        
        while True:
            question = input("\n❓ Your Question: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
                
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
                print("Tip: Make sure Ollama is running and the model is downloaded.")