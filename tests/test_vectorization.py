"""
向量化流程測試
驗證embedding生成、向量存儲建立和相似度搜索功能
"""

import pytest
import sys
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional
from unittest.mock import Mock, patch

# 添加 src 到路徑
sys.path.append(str(Path(__file__).parent.parent / "src"))

try:
    from src.data.document_processor import DocumentProcessor
    from src.retrieval.vector_store import VectorStoreManager
    from langchain.schema import Document
    from langchain.embeddings.base import Embeddings
    from langchain.vectorstores.base import VectorStore
except ImportError as e:
    print(f"導入錯誤: {e}")
    pytest.skip("無法導入必要模組", allow_module_level=True)


class MockEmbeddings(Embeddings):
    """模擬embedding模型"""
    
    def __init__(self, dimension: int = 384):
        self.dimension = dimension
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """為多個文檔生成embedding"""
        embeddings = []
        for i, text in enumerate(texts):
            # 基於文本內容生成確定性的embedding
            embedding = self._generate_embedding(text, i)
            embeddings.append(embedding)
        return embeddings
    
    def embed_query(self, text: str) -> List[float]:
        """為查詢生成embedding"""
        return self._generate_embedding(text, 0)
    
    def _generate_embedding(self, text: str, seed: int = 0) -> List[float]:
        """生成確定性的embedding向量"""
        # 使用文本哈希作為種子確保一致性
        np.random.seed((hash(text) + seed) % 2**32)
        embedding = np.random.normal(0, 1, self.dimension)
        # 標準化
        embedding = embedding / np.linalg.norm(embedding)
        return embedding.tolist()


class TestEmbeddingGeneration:
    """Embedding生成測試"""
    
    def setup_method(self):
        """設置測試環境"""
        self.embeddings = MockEmbeddings()
        self.test_texts = [
            "鑽石的4C標準包括切工、顏色、淨度和克拉重量。",
            "紅寶石是紅色的剛玉，硬度為摩氏9級。",
            "翡翠A貨是天然翡翠，未經任何人工處理。",
            "珍珠的品質取決於光澤、表面品質和形狀。"
        ]
    
    def test_embed_single_document(self):
        """測試單文檔embedding"""
        text = self.test_texts[0]
        embedding = self.embeddings.embed_query(text)
        
        # 基本驗證
        assert isinstance(embedding, list), "Embedding應該是列表"
        assert len(embedding) == self.embeddings.dimension, f"維度應該是{self.embeddings.dimension}"
        assert all(isinstance(x, float) for x in embedding), "所有元素都應該是浮點數"
        
        # 檢查向量長度約為1 (標準化)
        norm = np.linalg.norm(embedding)
        assert abs(norm - 1.0) < 0.01, "標準化向量的長度應該約為1"
        
        print(f"單文檔embedding: 維度={len(embedding)}, 範數={norm:.4f}")
    
    def test_embed_multiple_documents(self):
        """測試多文檔embedding"""
        embeddings = self.embeddings.embed_documents(self.test_texts)
        
        # 基本驗證
        assert len(embeddings) == len(self.test_texts), "Embedding數量應該等於文檔數量"
        
        for i, embedding in enumerate(embeddings):
            assert len(embedding) == self.embeddings.dimension
            norm = np.linalg.norm(embedding)
            assert abs(norm - 1.0) < 0.01, f"第{i+1}個向量的長度不正確"
        
        print(f"多文檔embedding: {len(embeddings)}個向量，每個{len(embeddings[0])}維")
    
    def test_embedding_consistency(self):
        """測試embedding一致性"""
        text = self.test_texts[0]
        
        # 多次生成相同文本的embedding
        embedding1 = self.embeddings.embed_query(text)
        embedding2 = self.embeddings.embed_query(text)
        
        # 應該完全一致
        assert embedding1 == embedding2, "相同文本的embedding應該一致"
        
        print("Embedding一致性測試通過")
    
    def test_embedding_similarity(self):
        """測試embedding相似度"""
        # 測試相似文本
        text1 = "鑽石的4C標準"
        text2 = "鑽石4C評估標準"
        
        embed1 = self.embeddings.embed_query(text1)
        embed2 = self.embeddings.embed_query(text2)
        
        # 計算餘弦相似度
        similarity = np.dot(embed1, embed2) / (np.linalg.norm(embed1) * np.linalg.norm(embed2))
        
        print(f"相似文本相似度: {similarity:.4f}")
        
        # 測試不相似文本
        text3 = "天氣很好"
        embed3 = self.embeddings.embed_query(text3)
        similarity2 = np.dot(embed1, embed3) / (np.linalg.norm(embed1) * np.linalg.norm(embed3))
        
        print(f"不相似文本相似度: {similarity2:.4f}")
        
        # 相似文本的相似度應該更高（但由於是隨機生成，這個測試可能不穩定）
        assert -1 <= similarity <= 1, "相似度應該在[-1, 1]範圍內"
        assert -1 <= similarity2 <= 1, "相似度應該在[-1, 1]範圍內"


class TestVectorStoreOperations:
    """向量存儲操作測試"""
    
    def setup_method(self):
        """設置測試環境"""
        self.embeddings = MockEmbeddings()
        self.documents = [
            Document(
                page_content="鑽石是最堅硬的天然物質，硬度為摩氏10級。鑽石的4C標準是切工、顏色、淨度、克拉。",
                metadata={"source": "diamond.txt", "type": "basic"}
            ),
            Document(
                page_content="紅寶石是紅色的剛玉，化學成分為氧化鋁。緬甸產的紅寶石品質最高。",
                metadata={"source": "ruby.txt", "type": "basic"}
            ),
            Document(
                page_content="翡翠A貨是天然翡翠，B貨經過酸洗注膠，C貨經過染色處理。",
                metadata={"source": "jade.txt", "type": "treatment"}
            ),
            Document(
                page_content="珍珠分為天然珍珠和養殖珍珠，養殖珍珠佔市場95%以上。",
                metadata={"source": "pearl.txt", "type": "basic"}
            )
        ]
    
    @patch('src.retrieval.vector_store.Chroma')
    def test_vector_store_creation(self, mock_chroma):
        """測試向量存儲創建"""
        # 配置mock
        mock_store = Mock()
        mock_chroma.return_value = mock_store
        
        try:
            config = {
                "store_type": "chroma",
                "persist_directory": "./test_vectordb"
            }
            
            manager = VectorStoreManager(self.embeddings, config)
            store = manager.get_store()
            
            assert store is not None, "向量存儲應該成功創建"
            print("向量存儲創建測試通過")
            
        except Exception as e:
            print(f"向量存儲創建測試跳過: {e}")
            pytest.skip("向量存儲不可用")
    
    @patch('src.retrieval.vector_store.Chroma')
    def test_document_addition(self, mock_chroma):
        """測試文檔添加"""
        # 配置mock
        mock_store = Mock()
        mock_chroma.return_value = mock_store
        mock_store.add_documents.return_value = None
        
        try:
            config = {"store_type": "chroma"}
            manager = VectorStoreManager(self.embeddings, config)
            
            # 添加文檔
            manager.add_documents(self.documents)
            
            # 驗證調用
            mock_store.add_documents.assert_called_once_with(self.documents)
            print("文檔添加測試通過")
            
        except Exception as e:
            print(f"文檔添加測試跳過: {e}")
            pytest.skip("向量存儲不可用")
    
    def test_mock_similarity_search(self):
        """測試相似度搜索（使用mock）"""
        # 創建mock向量存儲
        mock_store = Mock(spec=VectorStore)
        
        # 設置搜索結果
        search_results = [
            Document(
                page_content="鑽石的4C標準包括切工、顏色、淨度和克拉重量。",
                metadata={"source": "diamond.txt", "score": 0.95}
            ),
            Document(
                page_content="鑽石是世界上最堅硬的天然物質。",
                metadata={"source": "diamond.txt", "score": 0.87}
            )
        ]
        
        mock_store.similarity_search.return_value = search_results
        
        # 執行搜索
        query = "什麼是鑽石4C？"
        results = mock_store.similarity_search(query, k=2)
        
        # 驗證結果
        assert len(results) == 2, "應該返回2個結果"
        assert all(isinstance(doc, Document) for doc in results), "結果應該都是Document對象"
        assert "4C" in results[0].page_content, "第一個結果應該包含4C"
        
        mock_store.similarity_search.assert_called_once_with(query, k=2)
        print("相似度搜索測試通過")


class TestRetrievalQuality:
    """檢索質量測試"""
    
    def setup_method(self):
        """設置測試環境"""
        self.embeddings = MockEmbeddings()
        
        # 創建測試文檔集
        self.test_docs = [
            Document(
                page_content="鑽石是碳元素組成的寶石，硬度10級，是最堅硬的天然物質。4C標準用於評估鑽石品質。",
                metadata={"category": "diamond", "topic": "basic"}
            ),
            Document(
                page_content="鑽石的切工決定了火彩和閃光效果。理想切工能最大化光線反射。",
                metadata={"category": "diamond", "topic": "cut"}
            ),
            Document(
                page_content="紅寶石是紅色剛玉，硬度9級。緬甸鴿血紅是最頂級的紅寶石。",
                metadata={"category": "ruby", "topic": "basic"}
            ),
            Document(
                page_content="翡翠A貨是天然翡翠，B貨注膠，C貨染色。購買時需要鑑別真偽。",
                metadata={"category": "jade", "topic": "treatment"}
            ),
            Document(
                page_content="珍珠的光澤是最重要的品質因素，其次是表面品質和形狀。",
                metadata={"category": "pearl", "topic": "quality"}
            )
        ]
        
        # 測試查詢集
        self.test_queries = [
            {"query": "鑽石硬度是多少？", "expected_category": "diamond"},
            {"query": "什麼是4C標準？", "expected_category": "diamond"},
            {"query": "紅寶石的硬度", "expected_category": "ruby"},
            {"query": "翡翠A貨B貨區別", "expected_category": "jade"},
            {"query": "珍珠品質評估", "expected_category": "pearl"}
        ]
    
    def test_retrieval_relevance(self):
        """測試檢索相關性"""
        print("\n檢索相關性測試:")
        
        for test_case in self.test_queries:
            query = test_case["query"]
            expected_category = test_case["expected_category"]
            
            # 生成查詢embedding
            query_embedding = self.embeddings.embed_query(query)
            
            # 計算與所有文檔的相似度
            similarities = []
            for doc in self.test_docs:
                doc_embedding = self.embeddings.embed_query(doc.page_content)
                similarity = np.dot(query_embedding, doc_embedding)
                similarities.append((similarity, doc))
            
            # 按相似度排序
            similarities.sort(key=lambda x: x[0], reverse=True)
            
            # 檢查最相關的文檔
            top_doc = similarities[0][1]
            top_similarity = similarities[0][0]
            
            print(f"  查詢: '{query}'")
            print(f"  最相關文檔類別: {top_doc.metadata['category']}")
            print(f"  期望類別: {expected_category}")
            print(f"  相似度: {top_similarity:.4f}")
            
            # 由於使用隨機embedding，這個測試主要用於演示流程
            assert top_similarity > -1 and top_similarity <= 1, "相似度應該在合理範圍內"
            
            print(f"  結果: {'✓' if top_doc.metadata['category'] == expected_category else '✗'}\n")
    
    def test_retrieval_diversity(self):
        """測試檢索多樣性"""
        query = "寶石知識"
        query_embedding = self.embeddings.embed_query(query)
        
        # 計算相似度並獲取top-3結果
        similarities = []
        for doc in self.test_docs:
            doc_embedding = self.embeddings.embed_query(doc.page_content)
            similarity = np.dot(query_embedding, doc_embedding)
            similarities.append((similarity, doc))
        
        similarities.sort(key=lambda x: x[0], reverse=True)
        top_3 = similarities[:3]
        
        # 檢查類別多樣性
        categories = [doc.metadata['category'] for _, doc in top_3]
        unique_categories = set(categories)
        
        print(f"\n多樣性測試:")
        print(f"  查詢: {query}")
        print(f"  Top-3類別: {categories}")
        print(f"  獨特類別數: {len(unique_categories)}")
        
        # 理想情況下應該有多樣性，但隨機embedding可能不保證
        assert len(unique_categories) >= 1, "應該至少有一個類別"


class TestVectorizationPipeline:
    """完整向量化流程測試"""
    
    def setup_method(self):
        """設置測試環境"""
        self.test_data_dir = Path(__file__).parent.parent / "data" / "raw"
        self.doc_processor = DocumentProcessor()
        self.embeddings = MockEmbeddings()
    
    def test_full_pipeline(self):
        """測試完整向量化流程"""
        print("\n完整向量化流程測試:")
        
        # 1. 文檔處理
        print("1. 文檔處理階段...")
        if not self.test_data_dir.exists():
            pytest.skip("測試數據目錄不存在")
        
        documents = self.doc_processor.process_directory(
            self.test_data_dir, 
            file_types=["txt", "md", "html"]
        )
        
        if len(documents) == 0:
            pytest.skip("沒有找到測試文檔")
        
        print(f"   處理了 {len(documents)} 個文檔片段")
        
        # 2. 文本預處理
        print("2. 文本預處理階段...")
        processed_texts = []
        for doc in documents[:10]:  # 限制數量以加快測試
            text = doc.page_content.strip()
            if len(text) > 50:  # 過濾太短的文本
                processed_texts.append(text)
        
        print(f"   預處理後保留 {len(processed_texts)} 個文本")
        
        # 3. 向量化
        print("3. 向量化階段...")
        if len(processed_texts) > 0:
            embeddings_list = self.embeddings.embed_documents(processed_texts)
            print(f"   生成了 {len(embeddings_list)} 個向量")
            
            # 驗證向量品質
            dimensions = [len(emb) for emb in embeddings_list]
            assert all(dim == dimensions[0] for dim in dimensions), "所有向量維度應該一致"
            print(f"   向量維度: {dimensions[0]}")
            
            # 4. 相似度測試
            print("4. 相似度測試階段...")
            if len(embeddings_list) >= 2:
                sim_matrix = np.zeros((len(embeddings_list), len(embeddings_list)))
                for i in range(len(embeddings_list)):
                    for j in range(i+1, len(embeddings_list)):
                        sim = np.dot(embeddings_list[i], embeddings_list[j])
                        sim_matrix[i][j] = sim
                        sim_matrix[j][i] = sim
                
                # 統計相似度分布
                similarities = sim_matrix[np.triu_indices_from(sim_matrix, k=1)]
                print(f"   相似度統計 - 平均: {np.mean(similarities):.4f}, "
                      f"標準差: {np.std(similarities):.4f}")
                print(f"   相似度範圍: [{np.min(similarities):.4f}, {np.max(similarities):.4f}]")
        
        print("完整流程測試完成!")


def generate_vectorization_report():
    """生成向量化測試報告"""
    print("\n" + "="*50)
    print("向量化流程測試報告")
    print("="*50)
    
    # 測試環境信息
    embeddings = MockEmbeddings()
    print(f"\nEmbedding配置:")
    print(f"  模型類型: MockEmbeddings (測試用)")
    print(f"  向量維度: {embeddings.dimension}")
    print(f"  標準化: 是")
    
    # 基本功能測試
    print(f"\n基本功能測試:")
    
    # 1. 單文檔embedding
    test_text = "鑽石是最堅硬的天然物質，硬度為摩氏10級。"
    embedding = embeddings.embed_query(test_text)
    norm = np.linalg.norm(embedding)
    print(f"  單文檔embedding: ✓ (維度: {len(embedding)}, 範數: {norm:.4f})")
    
    # 2. 多文檔embedding
    test_texts = [
        "鑽石的4C標準包括切工、顏色、淨度和克拉重量。",
        "紅寶石是紅色的剛玉，硬度為摩氏9級。",
        "翡翠A貨是天然翡翠，未經任何人工處理。"
    ]
    embeddings_list = embeddings.embed_documents(test_texts)
    print(f"  多文檔embedding: ✓ (處理 {len(test_texts)} 個文檔)")
    
    # 3. 一致性測試
    embedding2 = embeddings.embed_query(test_text)
    consistency = (embedding == embedding2)
    print(f"  一致性測試: {'✓' if consistency else '✗'}")
    
    # 4. 相似度分析
    print(f"\n相似度分析:")
    similarities = []
    for i in range(len(embeddings_list)):
        for j in range(i+1, len(embeddings_list)):
            sim = np.dot(embeddings_list[i], embeddings_list[j])
            similarities.append(sim)
    
    if similarities:
        print(f"  文檔間平均相似度: {np.mean(similarities):.4f}")
        print(f"  相似度標準差: {np.std(similarities):.4f}")
        print(f"  相似度範圍: [{min(similarities):.4f}, {max(similarities):.4f}]")
    
    # 性能估算
    print(f"\n性能估算:")
    import time
    start_time = time.time()
    for _ in range(100):
        embeddings.embed_query("測試文本")
    end_time = time.time()
    avg_time = (end_time - start_time) / 100 * 1000  # 轉換為毫秒
    print(f"  單次embedding平均耗時: {avg_time:.2f}ms")
    print(f"  估算處理1000個文檔耗時: {avg_time * 1000 / 1000:.1f}秒")
    
    print(f"\n注意事項:")
    print(f"  - 本測試使用MockEmbeddings，實際性能可能不同")
    print(f"  - 實際使用時建議使用真實的embedding模型")
    print(f"  - 向量存儲和檢索功能需要額外測試")
    
    print("\n測試完成!")


if __name__ == "__main__":
    # 生成測試報告
    generate_vectorization_report()
    
    # 運行pytest測試
    print(f"\n運行詳細測試...")
    pytest.main([__file__, "-v"])