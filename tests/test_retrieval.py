"""
檢索模組測試
"""

import pytest
import sys
from pathlib import Path
from unittest.mock import Mock

# 添加 src 到路徑
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.retrieval.hybrid_retriever import HybridRetriever
from langchain.schema import Document


class TestHybridRetriever:
    """混合檢索器測試"""
    
    def setup_method(self):
        """設置測試環境"""
        # 創建模擬的向量存儲
        self.mock_vector_store = Mock()
        self.mock_vector_store.similarity_search.return_value = [
            Document(
                page_content="鑽石是碳元素組成的珍貴寶石，硬度為摩氏10級。",
                metadata={"source": "diamond_guide.pdf", "type": "technical"}
            )
        ]
        
        # 初始化混合檢索器
        config = {
            "top_k": 5,
            "similarity_threshold": 0.7,
            "hybrid_weights": {"vector": 0.7, "keyword": 0.3}
        }
        
        self.retriever = HybridRetriever(
            vector_store=self.mock_vector_store,
            config=config
        )
    
    def test_initialization(self):
        """測試初始化"""
        assert self.retriever.vector_store is not None
        assert self.retriever.top_k == 5
        assert self.retriever.similarity_threshold == 0.7
    
    def test_get_relevant_documents(self):
        """測試獲取相關文檔"""
        query = "鑽石的硬度和特性"
        results = self.retriever.get_relevant_documents(query)
        
        assert isinstance(results, list)
        assert len(results) <= self.retriever.top_k


if __name__ == "__main__":
    pytest.main([__file__])
