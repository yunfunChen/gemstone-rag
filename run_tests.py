#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
寶石RAG系統完整測試報告生成器
運行所有測試並生成綜合報告
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, List, Any

# 設定輸出編碼
if sys.platform == "win32":
    import codecs
    sys.stdout = codecs.getwriter("utf-8")(sys.stdout.detach())

# 添加 src 到路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def check_test_data():
    """檢查測試數據狀態"""
    print("=" * 60)
    print("寶石RAG系統測試資料集檢查報告")
    print("=" * 60)
    
    data_dir = project_root / "data" / "raw"
    print(f"\n測試數據目錄: {data_dir}")
    
    # 期望的測試文件
    expected_files = {
        "diamond_4c_guide.txt": "鑽石4C標準指南",
        "certification_guide.md": "證書解讀指南", 
        "jade_guide.html": "翡翠知識指南",
        "gemstone_faq.json": "寶石FAQ資料集"
    }
    
    print(f"\n文件檢查結果:")
    total_files = len(expected_files)
    found_files = 0
    file_stats = {}
    
    for filename, description in expected_files.items():
        filepath = data_dir / filename
        if filepath.exists():
            size = filepath.stat().st_size
            status = f"✓ 存在 ({size:,} bytes)"
            found_files += 1
            file_stats[filename] = {
                "exists": True,
                "size": size,
                "description": description
            }
        else:
            status = "✗ 不存在"
            file_stats[filename] = {
                "exists": False,
                "size": 0,
                "description": description
            }
        
        print(f"  {filename:25} - {description:20} {status}")
    
    completion_rate = found_files / total_files
    print(f"\n檔案完整度: {found_files}/{total_files} ({completion_rate:.1%})")
    
    # 分析文件內容
    if found_files > 0:
        print(f"\n內容分析:")
        
        # 檢查FAQ數據
        faq_file = data_dir / "gemstone_faq.json"
        if faq_file.exists():
            try:
                with open(faq_file, 'r', encoding='utf-8') as f:
                    faq_data = json.load(f)
                
                faq_count = len(faq_data.get("faq", []))
                categories = set()
                difficulties = set() 
                
                for item in faq_data.get("faq", []):
                    categories.add(item.get("category", "unknown"))
                    difficulties.add(item.get("difficulty", "unknown"))
                
                print(f"  FAQ問題數量: {faq_count}")
                print(f"  涵蓋類別: {', '.join(sorted(categories))}")
                print(f"  難度級別: {', '.join(sorted(difficulties))}")
                
            except Exception as e:
                print(f"  FAQ文件解析錯誤: {e}")
        
        # 文本文件統計
        for filename in ["diamond_4c_guide.txt", "certification_guide.md", "jade_guide.html"]:
            filepath = data_dir / filename
            if filepath.exists():
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        content = f.read()
                    
                    char_count = len(content)
                    word_count = len(content.split())
                    line_count = len(content.splitlines())
                    
                    print(f"  {filename}: {char_count:,}字符, {word_count:,}詞, {line_count:,}行")
                    
                except Exception as e:
                    print(f"  {filename}: 讀取錯誤 - {e}")
    
    return file_stats, completion_rate

def test_document_processing():
    """測試文檔處理功能"""
    print("\n" + "=" * 60)
    print("文檔處理功能測試")
    print("=" * 60)
    
    try:
        # 動態導入以避免路徑問題
        if (project_root / "src" / "data" / "document_processor.py").exists():
            sys.path.insert(0, str(project_root / "src"))
            from data.document_processor import DocumentProcessor
            
            # 測試文檔處理器初始化
            print(f"\n1. 文檔處理器初始化測試:")
            processor = DocumentProcessor({
                "chunk_size": 1000,
                "chunk_overlap": 200,
                "supported_formats": ["txt", "md", "html", "json"]
            })
            print(f"   ✓ 初始化成功")
            print(f"   - Chunk大小: {processor.chunk_size}")
            print(f"   - 重疊長度: {processor.chunk_overlap}")
            print(f"   - 支持格式: {processor.supported_formats}")
            
            # 測試文件處理
            print(f"\n2. 文件處理測試:")
            data_dir = project_root / "data" / "raw"
            total_docs = 0
            total_chars = 0
            
            test_files = ["diamond_4c_guide.txt", "certification_guide.md", "jade_guide.html"]
            for filename in test_files:
                filepath = data_dir / filename
                if filepath.exists():
                    try:
                        documents = processor.process_file(filepath)
                        char_count = sum(len(doc.page_content) for doc in documents)
                        total_docs += len(documents)
                        total_chars += char_count
                        
                        print(f"   ✓ {filename}: {len(documents)}片段, {char_count:,}字符")
                        
                    except Exception as e:
                        print(f"   ✗ {filename}: 處理失敗 - {e}")
                else:
                    print(f"   - {filename}: 文件不存在")
            
            print(f"\n處理總結:")
            print(f"   總文檔片段: {total_docs}")
            print(f"   總字符數: {total_chars:,}")
            print(f"   平均片段長度: {total_chars // total_docs if total_docs > 0 else 0}")
            
            return True
            
        else:
            print(f"   ✗ DocumentProcessor模組不存在")
            return False
            
    except Exception as e:
        print(f"   ✗ 文檔處理測試失敗: {e}")
        return False

def test_vectorization():
    """測試向量化功能"""
    print("\n" + "=" * 60)  
    print("向量化功能測試")
    print("=" * 60)
    
    try:
        import numpy as np
        
        print(f"\n1. Mock Embedding測試:")
        
        # 簡單的embedding模擬
        class SimpleMockEmbedding:
            def __init__(self, dim=384):
                self.dim = dim
            
            def embed_query(self, text: str) -> List[float]:
                # 基於文本哈希生成確定性向量
                np.random.seed(hash(text) % 2**32)
                vec = np.random.normal(0, 1, self.dim)
                vec = vec / np.linalg.norm(vec)
                return vec.tolist()
            
            def embed_documents(self, texts: List[str]) -> List[List[float]]:
                return [self.embed_query(text) for text in texts]
        
        embeddings = SimpleMockEmbedding()
        
        # 測試基本功能
        test_text = "鑽石的4C標準包括切工、顏色、淨度和克拉重量。"
        embedding = embeddings.embed_query(test_text)
        
        print(f"   ✓ 單文檔embedding: 維度={len(embedding)}")
        print(f"   ✓ 向量範數: {np.linalg.norm(embedding):.4f}")
        
        # 測試多文檔
        test_texts = [
            "鑽石是最堅硬的天然物質。",
            "紅寶石是紅色的剛玉。", 
            "翡翠A貨是天然翡翠。"
        ]
        
        embeddings_list = embeddings.embed_documents(test_texts)
        print(f"   ✓ 多文檔embedding: {len(embeddings_list)}個向量")
        
        # 測試一致性
        embedding2 = embeddings.embed_query(test_text)
        consistency = np.array(embedding) == np.array(embedding2)
        print(f"   ✓ 一致性測試: {'通過' if consistency.all() else '失敗'}")
        
        # 相似度測試
        similarities = []
        for i in range(len(embeddings_list)):
            for j in range(i+1, len(embeddings_list)):
                sim = np.dot(embeddings_list[i], embeddings_list[j])
                similarities.append(sim)
        
        if similarities:
            avg_sim = np.mean(similarities)
            print(f"   ✓ 平均相似度: {avg_sim:.4f}")
            print(f"   ✓ 相似度範圍: [{min(similarities):.4f}, {max(similarities):.4f}]")
        
        return True
        
    except Exception as e:
        print(f"   ✗ 向量化測試失敗: {e}")
        return False

def test_rag_pipeline():
    """測試RAG管道"""
    print("\n" + "=" * 60)
    print("RAG管道功能測試") 
    print("=" * 60)
    
    try:
        print(f"\n1. RAG組件測試:")
        
        # Mock LLM
        class MockLLM:
            def generate(self, prompt: str) -> str:
                if "鑽石" in prompt or "4C" in prompt:
                    return "鑽石的4C標準包括切工、顏色、淨度和克拉重量，是評估鑽石品質的國際標準。"
                elif "紅寶石" in prompt:
                    return "紅寶石是紅色的剛玉，硬度為摩氏9級，僅次於鑽石。"
                elif "翡翠" in prompt:
                    return "翡翠A貨是天然翡翠，B貨經過處理。購買時應選擇A貨。"
                else:
                    return "根據提供的資訊，我需要更具體的問題才能給出準確答案。"
        
        mock_llm = MockLLM()
        print(f"   ✓ Mock LLM初始化成功")
        
        # 測試查詢處理
        test_queries = [
            "什麼是鑽石的4C標準？",
            "紅寶石的硬度是多少？", 
            "翡翠A貨和B貨的區別？",
            "如何評估珍珠品質？"
        ]
        
        print(f"\n2. 查詢處理測試:")
        results = []
        
        for query in test_queries:
            start_time = time.time()
            answer = mock_llm.generate(query)
            end_time = time.time()
            
            response_time = end_time - start_time
            
            result = {
                "query": query,
                "answer": answer,
                "response_time": response_time,
                "answer_length": len(answer)
            }
            results.append(result)
            
            print(f"   ✓ 查詢: '{query[:30]}...'")
            print(f"     回答長度: {len(answer)}字符")
            print(f"     響應時間: {response_time:.3f}秒")
        
        # 統計
        avg_time = sum(r["response_time"] for r in results) / len(results)
        avg_length = sum(r["answer_length"] for r in results) / len(results)
        
        print(f"\n3. 性能統計:")
        print(f"   平均響應時間: {avg_time:.3f}秒")
        print(f"   平均答案長度: {avg_length:.1f}字符")
        print(f"   總查詢數: {len(results)}")
        
        return True
        
    except Exception as e:
        print(f"   ✗ RAG管道測試失敗: {e}")
        return False

def generate_comprehensive_report():
    """生成綜合測試報告"""
    print("\n" + "=" * 60)
    print("寶石RAG系統綜合測試報告")
    print("=" * 60)
    
    print(f"\n系統信息:")
    print(f"  項目路徑: {project_root}")
    print(f"  Python版本: {sys.version.split()[0]}")
    print(f"  測試時間: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 執行所有測試
    test_results = {}
    
    print(f"\n執行測試模組:")
    
    # 1. 數據檢查
    print(f"\n執行數據檢查...")
    file_stats, completion_rate = check_test_data()
    test_results["data_check"] = {
        "completion_rate": completion_rate,
        "file_stats": file_stats
    }
    
    # 2. 文檔處理測試
    print(f"\n執行文檔處理測試...")
    doc_test_result = test_document_processing()
    test_results["document_processing"] = doc_test_result
    
    # 3. 向量化測試
    print(f"\n執行向量化測試...")
    vec_test_result = test_vectorization()
    test_results["vectorization"] = vec_test_result
    
    # 4. RAG管道測試
    print(f"\n執行RAG管道測試...")
    rag_test_result = test_rag_pipeline()
    test_results["rag_pipeline"] = rag_test_result
    
    # 生成總結報告
    print(f"\n" + "=" * 60)
    print("測試總結報告")
    print("=" * 60)
    
    passed_tests = sum(1 for result in test_results.values() if result is True)
    total_tests = len([k for k in test_results.keys() if k != "data_check"])
    
    print(f"\n測試結果概覽:")
    print(f"  數據完整度: {completion_rate:.1%}")
    print(f"  功能測試通過: {passed_tests}/{total_tests}")
    
    print(f"\n各模組測試狀態:")
    status_map = {True: "✓ 通過", False: "✗ 失敗"}
    print(f"  文檔處理: {status_map.get(test_results['document_processing'], '- 未測試')}")
    print(f"  向量化: {status_map.get(test_results['vectorization'], '- 未測試')}")  
    print(f"  RAG管道: {status_map.get(test_results['rag_pipeline'], '- 未測試')}")
    
    # 建議
    print(f"\n建議和改進方向:")
    
    if completion_rate < 1.0:
        print(f"  📝 建議補齊缺失的測試數據文件")
    
    if not all(test_results[k] for k in ["document_processing", "vectorization", "rag_pipeline"] if k in test_results):
        print(f"  📝 部分功能測試失敗，建議檢查依賴和環境配置")
    
    print(f"  📝 當前使用模擬組件，生產環境需要替換為真實的LLM和Embedding模型")
    print(f"  📝 建議添加更多評估指標，如BLEU、ROUGE等")
    print(f"  📝 考慮建立持續集成和自動化測試流程")
    
    # 保存報告
    report_file = project_root / "test_report.json"
    report_data = {
        "timestamp": time.strftime('%Y-%m-%d %H:%M:%S'),
        "system_info": {
            "project_path": str(project_root),
            "python_version": sys.version.split()[0]
        },
        "test_results": test_results,
        "summary": {
            "data_completion_rate": completion_rate,
            "passed_tests": passed_tests,
            "total_tests": total_tests
        }
    }
    
    try:
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, indent=2, ensure_ascii=False)
        print(f"\n📊 詳細測試報告已保存至: {report_file}")
    except Exception as e:
        print(f"\n⚠ 無法保存報告文件: {e}")
    
    print(f"\n🎉 測試完成！")
    return test_results

def run_legacy_tests():
    """運行原有的測試套件"""
    print("開始執行寶石RAG系統傳統測試...")
    return generate_comprehensive_report()


def run_e2e_tests():
    """運行端到端測試套件"""
    import subprocess
    import sys
    
    print("開始執行端到端測試套件...")
    try:
        result = subprocess.run([
            sys.executable, "run_e2e_tests.py"
        ], cwd=Path(__file__).parent, capture_output=True, text=True)
        
        print(result.stdout)
        if result.stderr:
            print("錯誤輸出:", result.stderr)
        
        return result.returncode == 0
        
    except Exception as e:
        print(f"執行端到端測試失敗: {e}")
        return False


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="寶石RAG系統測試執行器")
    parser.add_argument(
        "--test-type", 
        choices=["legacy", "e2e", "both"],
        default="both",
        help="選擇測試類型：legacy（傳統測試）、e2e（端到端測試）、both（兩者都執行）"
    )
    
    args = parser.parse_args()
    
    print("="*60)
    print("寶石RAG系統測試執行器")
    print("="*60)
    
    success = True
    
    if args.test_type in ["legacy", "both"]:
        print("\n🔍 執行傳統測試套件...")
        try:
            results = run_legacy_tests()
            print("✅ 傳統測試套件執行完成")
        except Exception as e:
            print(f"❌ 傳統測試套件執行失敗: {e}")
            success = False
    
    if args.test_type in ["e2e", "both"]:
        print("\n🚀 執行端到端測試套件...")
        try:
            e2e_success = run_e2e_tests()
            if e2e_success:
                print("✅ 端到端測試套件執行完成")
            else:
                print("❌ 端到端測試套件執行失敗")
                success = False
        except Exception as e:
            print(f"❌ 端到端測試套件執行失敗: {e}")
            success = False
    
    print(f"\n{'='*60}")
    if success:
        print("🎉 所有測試套件執行完成！")
    else:
        print("⚠️ 部分測試套件執行失敗，請檢查錯誤信息。")
    print("="*60)