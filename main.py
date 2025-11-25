import os
import glob
from src.rag_engine import LocalRAGPipeline

def find_all_documents(data_folder: str):
    """Find all supported documents in data folder."""
    supported_extensions = ['.pdf', '.txt', '.md', '.csv', '.docx']
    all_files = []
    
    for ext in supported_extensions:
        files = glob.glob(os.path.join(data_folder, f"*{ext}"))
        all_files.extend(files)
    
    return all_files

def main():
    print("\n" + "="*60)
    print("🍰 C.A.K.E. - Context-Aware Knowledge Engine")
    print("   Production-Grade RAG System")
    print("="*60)
    
    # 1. Setup Paths
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_folder = os.path.join(current_dir, "data")
    
    # Create data folder if it doesn't exist
    if not os.path.exists(data_folder):
        os.makedirs(data_folder)
        print(f"\n📁 Created data folder: {data_folder}")
        print("📝 Please add documents (PDF, TXT, MD, CSV, DOCX) to this folder.")
        return
    
    # 2. Find all supported documents
    document_files = find_all_documents(data_folder)
    
    if not document_files:
        print(f"\n❌ No documents found in: {data_folder}")
        print("📝 Supported formats: PDF, TXT, MD, CSV, DOCX")
        print("   Add some documents and run again!")
        return
    
    print(f"\n📚 Found {len(document_files)} document(s):")
    file_types = {}
    for i, doc in enumerate(document_files, 1):
        file_name = os.path.basename(doc)
        file_ext = os.path.splitext(doc)[1].upper()
        print(f"   {i}. {file_name} ({file_ext})")
        file_types[file_ext] = file_types.get(file_ext, 0) + 1
    
    print(f"\n📊 File types: {dict(file_types)}")

    # 3. Initialize Pipeline with all documents
    print("\n🚀 Initializing RAG Pipeline...")
    print("   • Multi-format support: ✅")
    print("   • Source citation: ✅")
    print("   • Reranking: ⏳ (checking...)")
    print("   • Performance tracking: ✅")
    
    pipeline = LocalRAGPipeline(file_paths=document_files)
    
    # 4. Check if database already exists
    db_path = os.path.join(current_dir, "chroma_db")
    
    if os.path.exists(db_path) and os.listdir(db_path):
        print(f"\n✅ Found existing vector database")
        print(f"   Location: {db_path}")
        print("\n⚠️  Re-ingestion is only needed if:")
        print("   • You added/changed documents")
        print("   • You modified chunking settings")
        print("   • Database is corrupted")
        
        user_input = input("\nRe-ingest all documents? (y/N): ").strip().lower()
        
        if user_input == 'y':
            print("\n📥 Starting re-ingestion...")
            pipeline.run_ingestion()
        else:
            print("✅ Using existing database.")
    else:
        print("\n📥 First time setup - Starting ingestion...")
        pipeline.run_ingestion()
    
    # 5. Choose mode
    print("\n" + "="*60)
    print("🎯 CHOOSE MODE:")
    print("="*60)
    print("  1. Single Question")
    print("  2. Interactive Mode (recommended)")
    print("  3. Run Test Suite (evaluate system)")
    print("="*60)
    
    choice = input("\nEnter choice (1/2/3): ").strip()
    
    if choice == "3":
        run_test_suite(pipeline)
    elif choice == "2":
        pipeline.interactive_mode()
    else:
        # Single question mode
        question = input("\n❓ Enter your question: ").strip()
        if question:
            response = pipeline.query(question)
            print("\n" + "="*60)
            print("💡 ANSWER:")
            print("="*60)
            print(response)
            print("="*60)
            
            # Show stats
            stats = pipeline.get_performance_stats()
            print(f"\n⏱️  Query completed in {stats['avg_total_time']}s")

def run_test_suite(pipeline):
    """Run automated test suite to evaluate system quality."""
    from src.evaluator import RAGEvaluator
    
    print("\n" + "="*60)
    print("🧪 TEST SUITE - SYSTEM EVALUATION")
    print("="*60)
    
    # Initialize evaluator
    evaluator = RAGEvaluator(pipeline)
    
    # Check for config file
    current_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(current_dir, "tests", "test_config.json")
    
    if os.path.exists(config_path):
        print(f"✅ Loading test cases from: {config_path}")
        test_cases = evaluator.load_test_cases(config_path)
    else:
        print("⚠️  No test config found, using default test cases")
        print(f"💡 Create {config_path} for custom tests")
        test_cases = evaluator.load_test_cases()
    
    # Run evaluation
    report = evaluator.run_full_evaluation(test_cases)
    
    # Print formatted report
    evaluator.print_report(report)
    
    # Save detailed report
    report_path = os.path.join(current_dir, "evaluation_report.json")
    evaluator.save_report(report, report_path)
    
    print(f"\n💾 Full report saved to: {report_path}")

if __name__ == "__main__":
    import time  # For test suite timing
    main()