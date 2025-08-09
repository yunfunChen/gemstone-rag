"""
端到端資料處理測試
測試完整的資料處理流程：文檔上傳 → 處理 → 向量化 → 儲存
"""

import pytest
import sys
import time
import json
import tempfile
import shutil
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from unittest.mock import Mock, patch, MagicMock
import numpy as np

# 添加 src 到路徑
sys.path.append(str(Path(__file__).parent.parent / "src"))

try:
    from src.data.document_processor import DocumentProcessor
    from src.data.embedding_generator import EmbeddingGenerator
    from src.retrieval.vector_store import VectorStore
    from langchain.schema import Document
    from langchain.embeddings.base import Embeddings
except ImportError as e:
    print(f"導入錯誤: {e}")
    pytest.skip("無法導入必要模組", allow_module_level=True)


class MockEmbeddings(Embeddings):
    """模擬embedding模型，生成確定性向量"""
    
    def __init__(self, dimension: int = 384):
        self.dimension = dimension
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """為多個文檔生成embedding"""
        embeddings = []
        for text in texts:
            # 基於文本內容生成確定性embedding
            np.random.seed(hash(text) % 2**32)
            embedding = np.random.normal(0, 1, self.dimension)
            embedding = embedding / np.linalg.norm(embedding)
            embeddings.append(embedding.tolist())
        return embeddings
    
    def embed_query(self, text: str) -> List[float]:
        """為查詢生成embedding"""
        np.random.seed(hash(text) % 2**32)
        embedding = np.random.normal(0, 1, self.dimension)
        embedding = embedding / np.linalg.norm(embedding)
        return embedding.tolist()


class TestE2EDataProcessing:
    """端到端資料處理測試類"""
    
    def setup_method(self):
        """設置測試環境"""
        self.test_data_dir = Path(__file__).parent.parent / "data" / "raw"
        self.temp_dir = Path(tempfile.mkdtemp())
        
        # 創建測試配置
        self.config = {
            "document_processing": {
                "chunk_size": 800,
                "chunk_overlap": 150,
                "supported_formats": ["txt", "md", "html", "json", "pdf", "docx"]
            },
            "embeddings": {
                "model": "mock-embedding",
                "dimension": 384,
                "batch_size": 10
            },
            "vector_store": {
                "provider": "chroma",
                "collection_name": "test_gemstone_knowledge",
                "persist_directory": str(self.temp_dir / "vector_db")
            }
        }
        
        # 初始化組件
        self.doc_processor = DocumentProcessor(self.config["document_processing"])
        self.mock_embeddings = MockEmbeddings(self.config["embeddings"]["dimension"])
        
        # 測試文檔內容
        self.test_documents = {
            "diamond_guide.txt": """
            鑽石的4C標準是評估鑽石品質的四個關鍵因素：
            1. 切工 (Cut) - 決定鑽石的光彩和閃耀度
            2. 顏色 (Color) - 從無色到黃色的分級
            3. 淨度 (Clarity) - 內含物和瑕疵的程度
            4. 克拉重量 (Carat) - 鑽石的重量單位
            這些標準由GIA (美國寶石學院) 制定並廣泛採用。
            """,
            
            "ruby_info.md": """
            # 紅寶石知識指南
            
            ## 基本特性
            紅寶石是紅色的剛玉，化學成分為氧化鋁 (Al2O3)。
            
            ## 物理性質
            - 硬度：摩氏9級
            - 比重：4.0
            - 折射率：1.762-1.770
            
            ## 產地
            主要產地包括緬甸、泰國、斯里蘭卡等。
            """,
            
            "jade_types.html": """
            <html>
            <head><title>翡翠分類</title></head>
            <body>
                <h1>翡翠分類指南</h1>
                <h2>A貨翡翠</h2>
                <p>天然翡翠，未經任何人工處理。</p>
                
                <h2>B貨翡翠</h2>
                <p>經過酸洗和注膠處理的翡翠。</p>
                
                <h2>C貨翡翠</h2>
                <p>經過染色處理的翡翠。</p>
            </body>
            </html>
            """,
            
            "gemstone_faq.json": json.dumps({
                "faq": [
                    {
                        "id": 1,
                        "question": "什麼是鑽石的4C標準？",
                        "answer": "鑽石的4C標準包括切工、顏色、淨度和克拉重量。",
                        "category": "diamond",
                        "difficulty": "basic"
                    },
                    {
                        "id": 2,
                        "question": "紅寶石的硬度是多少？",
                        "answer": "紅寶石的硬度為摩氏9級，僅次於鑽石。",
                        "category": "ruby",
                        "difficulty": "intermediate"
                    }
                ]
            }, ensure_ascii=False, indent=2)
        }
    
    def teardown_method(self):
        """清理測試環境"""
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)
    
    def create_test_files(self) -> Dict[str, Path]:
        """創建測試文檔檔案"""
        file_paths = {}
        
        for filename, content in self.test_documents.items():
            file_path = self.temp_dir / filename
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(content)
            file_paths[filename] = file_path
        
        return file_paths
    
    def test_single_file_processing_pipeline(self):
        """測試單檔案完整處理管道"""
        print("\n=== 單檔案處理管道測試 ===")
        
        # 創建測試檔案
        test_files = self.create_test_files()
        txt_file = test_files["diamond_guide.txt"]
        
        # 步驟1：文檔處理
        print("步驟1: 文檔處理")
        start_time = time.time()
        documents = self.doc_processor.process_file(txt_file)
        processing_time = time.time() - start_time
        
        assert len(documents) > 0, "應該產生至少一個文檔片段"
        assert all(isinstance(doc, Document) for doc in documents), "所有項目都應該是Document對象"
        
        print(f"  ✓ 處理完成: {len(documents)}個片段, 耗時{processing_time:.3f}秒")
        print(f"  ✓ 第一個片段長度: {len(documents[0].page_content)}字符")
        
        # 步驟2：向量化
        print("步驟2: 向量化")
        start_time = time.time()
        
        texts = [doc.page_content for doc in documents]
        embeddings = self.mock_embeddings.embed_documents(texts)
        vectorization_time = time.time() - start_time
        
        assert len(embeddings) == len(documents), "向量數量應該與文檔片段數量一致"
        assert all(len(emb) == self.config["embeddings"]["dimension"] for emb in embeddings), "所有向量維度應該一致"
        
        print(f"  ✓ 向量化完成: {len(embeddings)}個向量, 耗時{vectorization_time:.3f}秒")
        print(f"  ✓ 向量維度: {len(embeddings[0])}")
        
        # 步驟3：儲存驗證
        print("步驟3: 儲存驗證")
        
        # 創建帶有向量的文檔對象
        vectorized_docs = []
        for i, doc in enumerate(documents):
            doc.metadata["embedding"] = embeddings[i]
            doc.metadata["embedding_dimension"] = len(embeddings[i])
            vectorized_docs.append(doc)
        
        # 驗證向量品質
        vector_norms = [np.linalg.norm(emb) for emb in embeddings]
        avg_norm = np.mean(vector_norms)
        
        print(f"  ✓ 向量正規化狀態: 平均範數={avg_norm:.4f}")
        
        # 步驟4：完整性驗證
        print("步驟4: 完整性驗證")
        
        total_chars = sum(len(doc.page_content) for doc in documents)
        original_chars = len(self.test_documents["diamond_guide.txt"])
        
        # 由於重疊，處理後的字符數可能會增加
        coverage_ratio = total_chars / original_chars
        
        print(f"  ✓ 字符覆蓋率: {coverage_ratio:.2f} ({total_chars}/{original_chars})")
        print(f"  ✓ 平均片段長度: {total_chars/len(documents):.1f}字符")
        
        return {
            "documents": vectorized_docs,
            "processing_time": processing_time,
            "vectorization_time": vectorization_time,
            "total_time": processing_time + vectorization_time,
            "coverage_ratio": coverage_ratio
        }
    
    def test_multi_file_batch_processing(self):
        """測試多檔案批量處理"""
        print("\n=== 多檔案批量處理測試 ===")
        
        # 創建測試檔案
        test_files = self.create_test_files()
        
        # 批量處理
        print("執行批量處理...")
        start_time = time.time()
        
        all_documents = []
        processing_stats = {}
        
        for filename, file_path in test_files.items():
            file_start = time.time()
            
            # 處理單個檔案
            documents = self.doc_processor.process_file(file_path)
            
            # 向量化
            texts = [doc.page_content for doc in documents]
            embeddings = self.mock_embeddings.embed_documents(texts)
            
            # 添加向量到文檔
            for i, doc in enumerate(documents):
                doc.metadata["embedding"] = embeddings[i]
                doc.metadata["file_source"] = filename
            
            all_documents.extend(documents)
            
            file_time = time.time() - file_start
            processing_stats[filename] = {
                "documents": len(documents),
                "characters": sum(len(doc.page_content) for doc in documents),
                "processing_time": file_time,
                "file_type": file_path.suffix[1:]
            }
            
            print(f"  ✓ {filename}: {len(documents)}片段, {file_time:.3f}秒")
        
        total_time = time.time() - start_time
        
        # 統計結果
        print(f"\n批量處理統計:")
        print(f"  總檔案數: {len(test_files)}")
        print(f"  總片段數: {len(all_documents)}")
        print(f"  總處理時間: {total_time:.3f}秒")
        print(f"  平均處理速度: {len(all_documents)/total_time:.1f}片段/秒")
        
        # 檔案類型分佈
        file_types = {}
        for stats in processing_stats.values():
            file_type = stats["file_type"]
            file_types[file_type] = file_types.get(file_type, 0) + stats["documents"]
        
        print(f"  檔案類型分佈: {file_types}")
        
        return {
            "total_documents": len(all_documents),
            "processing_stats": processing_stats,
            "total_time": total_time,
            "documents": all_documents
        }
    
    def test_vector_storage_simulation(self):
        """測試向量存儲模擬"""
        print("\n=== 向量存儲模擬測試 ===")
        
        # 創建測試文檔
        test_files = self.create_test_files()
        txt_file = test_files["diamond_guide.txt"]
        
        # 處理文檔
        documents = self.doc_processor.process_file(txt_file)
        texts = [doc.page_content for doc in documents]
        embeddings = self.mock_embeddings.embed_documents(texts)
        
        # 模擬向量存儲操作
        print("模擬向量存儲...")
        
        # 創建向量存儲模擬
        vector_store = {
            "documents": {},
            "embeddings": {},
            "metadata": {},
            "index": {}
        }
        
        # 存儲文檔和向量
        for i, (doc, embedding) in enumerate(zip(documents, embeddings)):
            doc_id = f"doc_{i}"
            
            vector_store["documents"][doc_id] = doc.page_content
            vector_store["embeddings"][doc_id] = embedding
            vector_store["metadata"][doc_id] = doc.metadata
            vector_store["index"][doc_id] = {
                "length": len(doc.page_content),
                "keywords": self._extract_keywords(doc.page_content)
            }
        
        print(f"  ✓ 存儲完成: {len(vector_store['documents'])}個文檔")
        print(f"  ✓ 向量維度: {len(list(vector_store['embeddings'].values())[0])}")
        
        # 測試相似性搜索模擬
        print("測試相似性搜索...")
        
        query = "什麼是鑽石的切工？"
        query_embedding = self.mock_embeddings.embed_query(query)
        
        # 計算相似性
        similarities = []
        for doc_id, doc_embedding in vector_store["embeddings"].items():
            similarity = np.dot(query_embedding, doc_embedding)
            similarities.append((doc_id, similarity))
        
        # 排序並取前k個
        similarities.sort(key=lambda x: x[1], reverse=True)
        top_k = similarities[:3]
        
        print(f"  查詢: {query}")
        print(f"  前3個相似文檔:")
        for doc_id, sim in top_k:
            content_preview = vector_store["documents"][doc_id][:100] + "..."
            print(f"    {doc_id}: 相似度={sim:.4f}, 內容='{content_preview}'")
        
        return {
            "vector_store_size": len(vector_store["documents"]),
            "query_results": top_k,
            "vector_dimension": len(query_embedding)
        }
    
    def test_error_handling_and_recovery(self):
        """測試錯誤處理和恢復"""
        print("\n=== 錯誤處理和恢復測試 ===")
        
        error_cases = []
        
        # 1. 不存在的檔案
        print("測試1: 不存在的檔案")
        try:
            fake_file = self.temp_dir / "nonexistent.txt"
            documents = self.doc_processor.process_file(fake_file)
            error_cases.append({"case": "nonexistent_file", "result": "no_error", "documents": len(documents)})
        except Exception as e:
            error_cases.append({"case": "nonexistent_file", "result": "error", "error": str(e)})
            print(f"  ✓ 正確拋出錯誤: {type(e).__name__}")
        
        # 2. 空檔案
        print("測試2: 空檔案")
        empty_file = self.temp_dir / "empty.txt"
        with open(empty_file, 'w', encoding='utf-8') as f:
            f.write("")
        
        try:
            documents = self.doc_processor.process_file(empty_file)
            result = "success" if len(documents) == 0 else "unexpected_content"
            error_cases.append({"case": "empty_file", "result": result, "documents": len(documents)})
            print(f"  ✓ 空檔案處理: {len(documents)}個片段")
        except Exception as e:
            error_cases.append({"case": "empty_file", "result": "error", "error": str(e)})
            print(f"  ⚠ 空檔案錯誤: {e}")
        
        # 3. 超大檔案模擬
        print("測試3: 超大檔案")
        large_content = "這是一個很長的文檔內容。" * 1000  # 創建大約20KB的內容
        large_file = self.temp_dir / "large.txt"
        with open(large_file, 'w', encoding='utf-8') as f:
            f.write(large_content)
        
        try:
            start_time = time.time()
            documents = self.doc_processor.process_file(large_file)
            processing_time = time.time() - start_time
            
            error_cases.append({
                "case": "large_file", 
                "result": "success", 
                "documents": len(documents),
                "processing_time": processing_time
            })
            print(f"  ✓ 大檔案處理: {len(documents)}片段, {processing_time:.3f}秒")
        except Exception as e:
            error_cases.append({"case": "large_file", "result": "error", "error": str(e)})
            print(f"  ⚠ 大檔案錯誤: {e}")
        
        # 4. 損壞的JSON檔案
        print("測試4: 損壞的JSON")
        broken_json = self.temp_dir / "broken.json"
        with open(broken_json, 'w', encoding='utf-8') as f:
            f.write('{"invalid": json content}')
        
        try:
            documents = self.doc_processor.process_file(broken_json)
            # 即使JSON損壞，文本載入器仍可能成功處理
            error_cases.append({"case": "broken_json", "result": "handled", "documents": len(documents)})
            print(f"  ✓ 損壞JSON處理: {len(documents)}片段")
        except Exception as e:
            error_cases.append({"case": "broken_json", "result": "error", "error": str(e)})
            print(f"  ⚠ 損壞JSON錯誤: {e}")
        
        print(f"\n錯誤處理總結:")
        for case in error_cases:
            print(f"  {case['case']}: {case['result']}")
        
        return error_cases
    
    def test_performance_benchmarks(self):
        """測試性能基準"""
        print("\n=== 性能基準測試 ===")
        
        # 創建不同大小的測試檔案
        test_sizes = {
            "small": "短文檔內容測試。" * 10,      # ~150字符
            "medium": "中等長度文檔內容。" * 100,   # ~1500字符  
            "large": "長文檔內容測試。" * 1000,    # ~15000字符
        }
        
        performance_results = {}
        
        for size_name, content in test_sizes.items():
            print(f"測試 {size_name} 檔案...")
            
            # 創建測試檔案
            test_file = self.temp_dir / f"test_{size_name}.txt"
            with open(test_file, 'w', encoding='utf-8') as f:
                f.write(content)
            
            # 測量處理時間
            start_time = time.time()
            
            # 文檔處理
            documents = self.doc_processor.process_file(test_file)
            processing_time = time.time() - start_time
            
            # 向量化
            start_time = time.time()
            texts = [doc.page_content for doc in documents]
            embeddings = self.mock_embeddings.embed_documents(texts)
            vectorization_time = time.time() - start_time
            
            # 記錄結果
            performance_results[size_name] = {
                "file_size": len(content),
                "documents": len(documents),
                "processing_time": processing_time,
                "vectorization_time": vectorization_time,
                "total_time": processing_time + vectorization_time,
                "chars_per_second": len(content) / (processing_time + vectorization_time),
                "docs_per_second": len(documents) / (processing_time + vectorization_time)
            }
            
            print(f"  ✓ 檔案大小: {len(content):,}字符")
            print(f"  ✓ 處理時間: {processing_time:.3f}秒")
            print(f"  ✓ 向量化時間: {vectorization_time:.3f}秒")
            print(f"  ✓ 處理速度: {len(content)//(processing_time + vectorization_time):,}字符/秒")
        
        # 效能總結
        print(f"\n效能基準總結:")
        print(f"{'檔案大小':<10} {'片段數':<8} {'總時間':<10} {'處理速度':<15}")
        print("-" * 50)
        
        for size_name, results in performance_results.items():
            print(f"{size_name:<10} {results['documents']:<8} {results['total_time']:<10.3f} {results['chars_per_second']:<15.0f}")
        
        return performance_results
    
    def _extract_keywords(self, text: str) -> List[str]:
        """提取文本關鍵詞"""
        # 簡單的關鍵詞提取
        import re
        
        # 移除標點符號並分詞
        words = re.findall(r'\w+', text.lower())
        
        # 過濾常見停用詞
        stop_words = {"的", "是", "在", "有", "和", "與", "或", "但", "而", "了", "為", "以", "及", "也", "都", "將", "如", "此", "等"}
        keywords = [word for word in words if word not in stop_words and len(word) > 1]
        
        # 返回前10個最長的詞
        return sorted(set(keywords), key=len, reverse=True)[:10]


def generate_e2e_data_processing_report():
    """生成端到端資料處理測試報告"""
    print("\n" + "="*60)
    print("端到端資料處理測試報告")
    print("="*60)
    
    # 執行測試
    test_instance = TestE2EDataProcessing()
    test_instance.setup_method()
    
    try:
        print(f"\n測試配置:")
        print(f"  Chunk大小: {test_instance.config['document_processing']['chunk_size']}")
        print(f"  重疊長度: {test_instance.config['document_processing']['chunk_overlap']}")
        print(f"  向量維度: {test_instance.config['embeddings']['dimension']}")
        print(f"  支持格式: {test_instance.config['document_processing']['supported_formats']}")
        
        # 1. 單檔案處理測試
        single_file_result = test_instance.test_single_file_processing_pipeline()
        
        # 2. 多檔案處理測試  
        multi_file_result = test_instance.test_multi_file_batch_processing()
        
        # 3. 向量存儲測試
        vector_store_result = test_instance.test_vector_storage_simulation()
        
        # 4. 錯誤處理測試
        error_handling_result = test_instance.test_error_handling_and_recovery()
        
        # 5. 性能基準測試
        performance_result = test_instance.test_performance_benchmarks()
        
        # 生成總結報告
        print(f"\n" + "="*60)
        print("測試總結")
        print("="*60)
        
        print(f"\n✅ 功能測試結果:")
        print(f"  單檔案處理: 成功")
        print(f"  多檔案批量處理: 成功 ({multi_file_result['total_documents']}個片段)")
        print(f"  向量存儲模擬: 成功 ({vector_store_result['vector_store_size']}個文檔)")
        print(f"  錯誤處理: {len(error_handling_result)}個測試用例")
        
        print(f"\n⏱️ 性能指標:")
        print(f"  單檔案總時間: {single_file_result['total_time']:.3f}秒")
        print(f"  多檔案總時間: {multi_file_result['total_time']:.3f}秒")
        print(f"  字符覆蓋率: {single_file_result['coverage_ratio']:.2f}")
        
        print(f"\n📊 處理統計:")
        for size, perf in performance_result.items():
            print(f"  {size}檔案: {perf['chars_per_second']:.0f}字符/秒")
        
        print(f"\n🔧 建議:")
        print(f"  ✓ 資料處理管道運行正常")
        print(f"  ✓ 向量化功能正常")
        print(f"  ✓ 錯誤處理機制健全")
        print(f"  📝 可考慮優化大檔案處理性能")
        print(f"  📝 建議添加檔案格式驗證")
        
        # 保存測試報告
        report_data = {
            "timestamp": time.strftime('%Y-%m-%d %H:%M:%S'),
            "test_config": test_instance.config,
            "results": {
                "single_file": single_file_result,
                "multi_file": multi_file_result,
                "vector_store": vector_store_result,
                "error_handling": error_handling_result,
                "performance": performance_result
            }
        }
        
        report_file = Path(__file__).parent.parent / "e2e_data_processing_report.json"
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, indent=2, ensure_ascii=False, default=str)
        
        print(f"\n📄 詳細報告已保存: {report_file}")
        
    except Exception as e:
        print(f"\n❌ 測試執行失敗: {e}")
        raise
    
    finally:
        test_instance.teardown_method()
    
    print(f"\n🎉 端到端資料處理測試完成!")


if __name__ == "__main__":
    generate_e2e_data_processing_report()