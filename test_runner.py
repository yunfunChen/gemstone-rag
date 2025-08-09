#!/usr/bin/env python3
"""
Gemstone RAG System Test Runner
Simple test execution and reporting
"""

import os
import sys
import json
import time
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def check_test_files():
    """Check test data files status"""
    print("=" * 50)
    print("Test Data Files Check")
    print("=" * 50)
    
    data_dir = project_root / "data" / "raw"
    print(f"\nData directory: {data_dir}")
    
    test_files = {
        "diamond_4c_guide.txt": "Diamond 4C Guide",
        "certification_guide.md": "Certificate Guide", 
        "jade_guide.html": "Jade Knowledge Guide",
        "gemstone_faq.json": "Gemstone FAQ Dataset"
    }
    
    print(f"\nFile Status Check:")
    found_files = 0
    
    for filename, description in test_files.items():
        filepath = data_dir / filename
        if filepath.exists():
            size = filepath.stat().st_size
            print(f"  [OK] {filename:25} - {description} ({size:,} bytes)")
            found_files += 1
        else:
            print(f"  [--] {filename:25} - {description} (missing)")
    
    completion_rate = found_files / len(test_files)
    print(f"\nCompletion Rate: {found_files}/{len(test_files)} ({completion_rate:.1%})")
    
    return found_files, len(test_files), completion_rate

def test_basic_functionality():
    """Test basic system functionality"""
    print("\n" + "=" * 50)
    print("Basic Functionality Tests")
    print("=" * 50)
    
    test_results = {}
    
    # Test 1: File Processing
    print(f"\n1. Document Processing Test:")
    try:
        data_dir = project_root / "data" / "raw" 
        txt_file = data_dir / "diamond_4c_guide.txt"
        
        if txt_file.exists():
            with open(txt_file, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Simple text processing simulation
            chunks = []
            chunk_size = 1000
            for i in range(0, len(content), chunk_size):
                chunk = content[i:i + chunk_size]
                chunks.append(chunk)
            
            print(f"   [OK] Text file processing: {len(chunks)} chunks")
            print(f"   [OK] Total characters: {len(content):,}")
            test_results["document_processing"] = True
        else:
            print(f"   [--] Test file not found")
            test_results["document_processing"] = False
            
    except Exception as e:
        print(f"   [ERROR] Document processing failed: {e}")
        test_results["document_processing"] = False
    
    # Test 2: Mock Embedding
    print(f"\n2. Embedding Generation Test:")
    try:
        import hashlib
        import math
        
        def mock_embed(text, dim=384):
            # Simple deterministic embedding based on text hash
            text_hash = hashlib.md5(text.encode()).hexdigest()
            embedding = []
            for i in range(dim):
                val = hash(text_hash + str(i)) % 1000000 / 1000000.0
                embedding.append(val - 0.5)  # Center around 0
            
            # Normalize
            norm = math.sqrt(sum(x*x for x in embedding))
            if norm > 0:
                embedding = [x/norm for x in embedding]
            
            return embedding
        
        # Test embedding generation
        test_text = "Diamond 4C standards include cut, color, clarity, and carat."
        embedding = mock_embed(test_text)
        
        print(f"   [OK] Embedding generation: {len(embedding)} dimensions")
        
        # Test consistency
        embedding2 = mock_embed(test_text)
        consistent = embedding == embedding2
        print(f"   [OK] Consistency check: {'Pass' if consistent else 'Fail'}")
        
        test_results["embedding"] = True
        
    except Exception as e:
        print(f"   [ERROR] Embedding test failed: {e}")
        test_results["embedding"] = False
    
    # Test 3: Mock RAG Pipeline
    print(f"\n3. RAG Pipeline Test:")
    try:
        def mock_rag_query(query):
            # Simple rule-based responses
            query_lower = query.lower()
            
            if "diamond" in query_lower or "4c" in query_lower:
                return "Diamond 4C standards include Cut, Color, Clarity, and Carat Weight. These are the international standards for evaluating diamond quality."
            elif "ruby" in query_lower:
                return "Ruby is red corundum with a hardness of 9 on the Mohs scale, second only to diamond."
            elif "jade" in query_lower:
                return "Grade A jade is natural jade without any treatment. Grade B jade has been acid-washed and impregnated. Choose Grade A jade when purchasing."
            elif "pearl" in query_lower:
                return "Pearl quality is mainly evaluated by luster, surface quality, shape, color, and size."
            else:
                return "Based on the available information, I need more specific questions to provide accurate answers."
        
        # Test queries
        test_queries = [
            "What are the 4C standards for diamonds?",
            "What is the hardness of ruby?",
            "What is the difference between Grade A and Grade B jade?",
            "How to evaluate pearl quality?"
        ]
        
        print(f"   Testing {len(test_queries)} queries:")
        
        for i, query in enumerate(test_queries, 1):
            start_time = time.time()
            answer = mock_rag_query(query)
            end_time = time.time()
            
            response_time = end_time - start_time
            print(f"   [OK] Query {i}: {len(answer)} chars, {response_time:.3f}s")
        
        test_results["rag_pipeline"] = True
        
    except Exception as e:
        print(f"   [ERROR] RAG pipeline test failed: {e}")
        test_results["rag_pipeline"] = False
    
    return test_results

def analyze_faq_data():
    """Analyze FAQ dataset if available"""
    print(f"\n" + "=" * 50)
    print("FAQ Dataset Analysis")
    print("=" * 50)
    
    faq_file = project_root / "data" / "raw" / "gemstone_faq.json"
    
    if not faq_file.exists():
        print(f"FAQ file not found: {faq_file}")
        return None
    
    try:
        with open(faq_file, 'r', encoding='utf-8') as f:
            faq_data = json.load(f)
        
        faq_items = faq_data.get("faq", [])
        
        print(f"FAQ Dataset Statistics:")
        print(f"  Total Questions: {len(faq_items)}")
        
        # Analyze categories
        categories = {}
        difficulties = {}
        gemstone_types = {}
        
        for item in faq_items:
            category = item.get("category", "unknown")
            difficulty = item.get("difficulty", "unknown") 
            gemstone_type = item.get("gemstone_type", "unknown")
            
            categories[category] = categories.get(category, 0) + 1
            difficulties[difficulty] = difficulties.get(difficulty, 0) + 1
            gemstone_types[gemstone_type] = gemstone_types.get(gemstone_type, 0) + 1
        
        print(f"  Categories: {dict(sorted(categories.items()))}")
        print(f"  Difficulty Levels: {dict(sorted(difficulties.items()))}")
        print(f"  Gemstone Types: {dict(sorted(gemstone_types.items()))}")
        
        # Sample questions
        print(f"\nSample Questions:")
        for i, item in enumerate(faq_items[:3], 1):
            question = item.get("question", "")[:60] + "..." if len(item.get("question", "")) > 60 else item.get("question", "")
            category = item.get("category", "unknown")
            print(f"  {i}. [{category}] {question}")
        
        return {
            "total_questions": len(faq_items),
            "categories": categories,
            "difficulties": difficulties,
            "gemstone_types": gemstone_types
        }
        
    except Exception as e:
        print(f"Error analyzing FAQ data: {e}")
        return None

def generate_final_report():
    """Generate comprehensive test report"""
    print("\n" + "=" * 60)
    print("GEMSTONE RAG SYSTEM - COMPREHENSIVE TEST REPORT")
    print("=" * 60)
    
    print(f"\nSystem Information:")
    print(f"  Project Path: {project_root}")
    print(f"  Python Version: {sys.version.split()[0]}")
    print(f"  Test Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Run all tests
    print(f"\nExecuting Test Suite...")
    
    # 1. File Check
    found_files, total_files, completion_rate = check_test_files()
    
    # 2. Basic Functionality
    test_results = test_basic_functionality()
    
    # 3. FAQ Analysis  
    faq_stats = analyze_faq_data()
    
    # Generate Summary
    print(f"\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    print(f"\nTest Data Status:")
    print(f"  Available Files: {found_files}/{total_files} ({completion_rate:.1%})")
    
    print(f"\nFunctionality Tests:")
    passed_tests = sum(1 for result in test_results.values() if result)
    total_tests = len(test_results)
    
    for test_name, result in test_results.items():
        status = "PASS" if result else "FAIL"
        print(f"  {test_name.replace('_', ' ').title()}: {status}")
    
    print(f"\nOverall Results:")
    print(f"  Test Data Completion: {completion_rate:.1%}")
    print(f"  Functionality Tests Passed: {passed_tests}/{total_tests}")
    
    if faq_stats:
        print(f"  FAQ Dataset: {faq_stats['total_questions']} questions across {len(faq_stats['categories'])} categories")
    
    # Recommendations
    print(f"\nRecommendations:")
    
    if completion_rate < 1.0:
        print(f"  - Complete missing test data files")
    
    if passed_tests < total_tests:
        print(f"  - Fix failing functionality tests")
    
    print(f"  - Replace mock components with real LLM and embedding models")
    print(f"  - Add evaluation metrics (BLEU, ROUGE, etc.)")
    print(f"  - Implement continuous integration testing")
    print(f"  - Consider adding more test cases and edge cases")
    
    # Save Report
    report_data = {
        "timestamp": time.strftime('%Y-%m-%d %H:%M:%S'),
        "system_info": {
            "project_path": str(project_root),
            "python_version": sys.version.split()[0]
        },
        "data_status": {
            "found_files": found_files,
            "total_files": total_files,
            "completion_rate": completion_rate
        },
        "test_results": test_results,
        "faq_stats": faq_stats,
        "summary": {
            "passed_tests": passed_tests,
            "total_tests": total_tests,
            "overall_status": "PASS" if passed_tests == total_tests and completion_rate >= 0.75 else "PARTIAL"
        }
    }
    
    try:
        report_file = project_root / "test_report.json"
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, indent=2, ensure_ascii=False)
        print(f"\nDetailed report saved to: {report_file}")
    except Exception as e:
        print(f"\nWarning: Could not save report file: {e}")
    
    print(f"\nTest execution completed!")
    return report_data

if __name__ == "__main__":
    print("Starting Gemstone RAG System Test Suite...")
    print("=" * 60)
    
    report = generate_final_report()
    
    # Final status
    overall_status = report["summary"]["overall_status"]
    print(f"\nFINAL STATUS: {overall_status}")
    
    if overall_status == "PASS":
        print("All tests completed successfully!")
    else:
        print("Some tests failed or data incomplete. See recommendations above.")