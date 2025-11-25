"""
Evaluation module for measuring RAG system quality.
"""
import json
import time
from typing import Dict, List
from datetime import datetime

class RAGEvaluator:
    """Evaluates RAG system performance with multiple metrics."""
    
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.results = []
        
    def load_test_cases(self, config_path: str = None) -> List[Dict]:
        """Load test cases from JSON config."""
        if config_path is None:
            # Default test cases if no config provided
            return [
                {
                    "id": "default_001",
                    "question": "What are the main topics in the documents?",
                    "expected_keywords": ["topic", "main", "key"],
                    "difficulty": "easy"
                }
            ]
        
        try:
            with open(config_path, 'r') as f:
                config = json.load(f)
                return config.get('test_cases', [])
        except FileNotFoundError:
            print(f"⚠️  Config file not found: {config_path}")
            print("Using default test cases...")
            return self.load_test_cases()
    
    def calculate_keyword_relevance(self, answer: str, expected_keywords: List[str]) -> float:
        """Calculate what percentage of expected keywords appear in answer."""
        if not expected_keywords:
            return 1.0
        
        answer_lower = answer.lower()
        matches = sum(1 for kw in expected_keywords if kw.lower() in answer_lower)
        return matches / len(expected_keywords)
    
    def calculate_answer_quality(self, answer: str) -> Dict:
        """Evaluate answer quality based on multiple factors."""
        metrics = {
            'length': len(answer),
            'has_refusal': any(phrase in answer.lower() for phrase in [
                "don't have enough information",
                "cannot find",
                "not mentioned",
                "no information"
            ]),
            'is_too_short': len(answer) < 50,
            'is_too_long': len(answer) > 2000,
        }
        
        # Quality score (0-1)
        score = 1.0
        if metrics['has_refusal']:
            score *= 0.5  # Penalty for refusing to answer
        if metrics['is_too_short']:
            score *= 0.7  # Penalty for very short answers
        if metrics['is_too_long']:
            score *= 0.9  # Small penalty for verbose answers
        
        metrics['quality_score'] = score
        return metrics
    
    def run_single_test(self, test_case: Dict) -> Dict:
        """Run a single test case and collect metrics."""
        question = test_case['question']
        expected_keywords = test_case.get('expected_keywords', [])
        
        print(f"\n🧪 Testing: {test_case.get('id', 'unknown')}")
        print(f"   Q: {question}")
        
        start_time = time.time()
        
        try:
            # Get answer
            answer = self.pipeline.query(question)
            elapsed_time = time.time() - start_time
            
            # Calculate metrics
            keyword_relevance = self.calculate_keyword_relevance(answer, expected_keywords)
            quality_metrics = self.calculate_answer_quality(answer)
            
            # Get retrieval stats
            stats = self.pipeline.get_performance_stats()
            
            result = {
                'test_id': test_case.get('id', 'unknown'),
                'question': question,
                'answer': answer,
                'answer_preview': answer[:200] + "..." if len(answer) > 200 else answer,
                'difficulty': test_case.get('difficulty', 'unknown'),
                'category': test_case.get('category', 'general'),
                'metrics': {
                    'keyword_relevance': round(keyword_relevance, 3),
                    'quality_score': round(quality_metrics['quality_score'], 3),
                    'latency_seconds': round(elapsed_time, 3),
                    'answer_length': quality_metrics['length'],
                    'retrieval_time': stats.get('avg_retrieval_time', 0),
                    'llm_time': stats.get('avg_llm_time', 0),
                },
                'passed': keyword_relevance > 0.3 and quality_metrics['quality_score'] > 0.5,
                'timestamp': datetime.now().isoformat()
            }
            
            # Visual feedback
            status = "✅ PASS" if result['passed'] else "❌ FAIL"
            print(f"   {status} | Relevance: {keyword_relevance:.1%} | Quality: {quality_metrics['quality_score']:.1%} | Time: {elapsed_time:.2f}s")
            
            return result
            
        except Exception as e:
            print(f"   ❌ ERROR: {e}")
            return {
                'test_id': test_case.get('id', 'unknown'),
                'question': question,
                'error': str(e),
                'passed': False,
                'timestamp': datetime.now().isoformat()
            }
    
    def run_full_evaluation(self, test_cases: List[Dict]) -> Dict:
        """Run complete evaluation suite."""
        print("\n" + "="*60)
        print("🧪 STARTING FULL EVALUATION")
        print("="*60)
        print(f"Total test cases: {len(test_cases)}")
        
        self.results = []
        start_time = time.time()
        
        for i, test_case in enumerate(test_cases, 1):
            print(f"\n[Test {i}/{len(test_cases)}]")
            result = self.run_single_test(test_case)
            self.results.append(result)
        
        total_time = time.time() - start_time
        
        # Generate summary report
        report = self._generate_report(total_time)
        
        return report
    
    def _generate_report(self, total_time: float) -> Dict:
        """Generate comprehensive evaluation report."""
        if not self.results:
            return {"error": "No test results available"}
        
        # Calculate aggregate metrics
        passed_tests = [r for r in self.results if r.get('passed', False)]
        failed_tests = [r for r in self.results if not r.get('passed', False)]
        
        relevance_scores = [r['metrics']['keyword_relevance'] 
                          for r in self.results if 'metrics' in r]
        quality_scores = [r['metrics']['quality_score'] 
                         for r in self.results if 'metrics' in r]
        latencies = [r['metrics']['latency_seconds'] 
                    for r in self.results if 'metrics' in r]
        
        # Category breakdown
        categories = {}
        for r in self.results:
            cat = r.get('category', 'unknown')
            if cat not in categories:
                categories[cat] = {'total': 0, 'passed': 0}
            categories[cat]['total'] += 1
            if r.get('passed', False):
                categories[cat]['passed'] += 1
        
        report = {
            'summary': {
                'total_tests': len(self.results),
                'passed': len(passed_tests),
                'failed': len(failed_tests),
                'pass_rate': len(passed_tests) / len(self.results) if self.results else 0,
                'total_time_seconds': round(total_time, 2),
                'avg_time_per_test': round(total_time / len(self.results), 2) if self.results else 0
            },
            'metrics': {
                'avg_keyword_relevance': round(sum(relevance_scores) / len(relevance_scores), 3) if relevance_scores else 0,
                'avg_quality_score': round(sum(quality_scores) / len(quality_scores), 3) if quality_scores else 0,
                'avg_latency': round(sum(latencies) / len(latencies), 3) if latencies else 0,
                'min_latency': round(min(latencies), 3) if latencies else 0,
                'max_latency': round(max(latencies), 3) if latencies else 0,
            },
            'category_breakdown': categories,
            'failed_tests': [
                {
                    'id': r.get('test_id'),
                    'question': r.get('question'),
                    'reason': r.get('error', 'Low quality/relevance')
                }
                for r in failed_tests
            ],
            'system_stats': self.pipeline.get_performance_stats(),
            'timestamp': datetime.now().isoformat()
        }
        
        return report
    
    def print_report(self, report: Dict):
        """Print formatted evaluation report."""
        print("\n" + "="*60)
        print("📊 EVALUATION REPORT")
        print("="*60)
        
        summary = report['summary']
        metrics = report['metrics']
        
        print(f"\n✅ Tests Passed: {summary['passed']}/{summary['total_tests']} ({summary['pass_rate']:.1%})")
        print(f"❌ Tests Failed: {summary['failed']}")
        print(f"⏱️  Total Time: {summary['total_time_seconds']}s")
        print(f"⏱️  Avg Time/Test: {summary['avg_time_per_test']}s")
        
        print("\n📈 Quality Metrics:")
        print(f"   • Keyword Relevance: {metrics['avg_keyword_relevance']:.1%}")
        print(f"   • Answer Quality: {metrics['avg_quality_score']:.1%}")
        print(f"   • Avg Latency: {metrics['avg_latency']}s")
        print(f"   • Latency Range: {metrics['min_latency']}s - {metrics['max_latency']}s")
        
        # Category breakdown
        if report['category_breakdown']:
            print("\n📂 Category Performance:")
            for cat, stats in report['category_breakdown'].items():
                pass_rate = stats['passed'] / stats['total'] if stats['total'] > 0 else 0
                print(f"   • {cat}: {stats['passed']}/{stats['total']} ({pass_rate:.1%})")
        
        # System stats
        sys_stats = report['system_stats']
        if sys_stats.get('total_queries', 0) > 0:
            print("\n🔍 System Performance:")
            print(f"   • Avg Retrieval: {sys_stats['avg_retrieval_time']}s")
            print(f"   • Avg LLM Time: {sys_stats['avg_llm_time']}s")
            print(f"   • Reranking: {'✅' if sys_stats['reranking_enabled'] else '❌'}")
        
        # Failed tests
        if report['failed_tests']:
            print(f"\n⚠️  Failed Tests ({len(report['failed_tests'])}):")
            for fail in report['failed_tests'][:5]:  # Show first 5
                print(f"   • {fail['id']}: {fail['question'][:60]}...")
                print(f"     Reason: {fail['reason']}")
        
        print("\n" + "="*60)
        print("💡 Recommendations:")
        if metrics['avg_keyword_relevance'] < 0.5:
            print("   ⚠️  Low relevance - Consider improving chunking strategy")
        if metrics['avg_latency'] > 5.0:
            print("   ⚠️  High latency - Consider using smaller model or optimizing")
        if summary['pass_rate'] < 0.7:
            print("   ⚠️  Low pass rate - Review test cases or improve retrieval")
        if not sys_stats.get('reranking_enabled'):
            print("   💡 Enable reranking for better accuracy (install sentence-transformers)")
        print("="*60 + "\n")
    
    def save_report(self, report: Dict, output_path: str = "evaluation_report.json"):
        """Save detailed report to JSON file."""
        with open(output_path, 'w') as f:
            json.dump({
                'report': report,
                'detailed_results': self.results
            }, f, indent=2)
        print(f"📄 Detailed report saved to: {output_path}")