"""
核心模組測試
"""

import pytest
import sys
from pathlib import Path

# 添加 src 到路徑
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.core.query_processor import QueryProcessor
from src.core.rag_engine import RAGResponse


class TestQueryProcessor:
    """查詢處理器測試"""
    
    def setup_method(self):
        """設置測試環境"""
        self.processor = QueryProcessor()
    
    def test_process_basic_query(self):
        """測試基本查詢處理"""
        query = "What is the hardness of diamond?"
        result = self.processor.process(query)
        
        assert isinstance(result, str)
        assert len(result) > 0
    
    def test_analyze_query(self):
        """測試查詢分析"""
        query = "鑽石的4C標準是什麼？"
        result = self.processor.analyze_query(query)
        
        assert result.original_query == query
        assert isinstance(result.processed_query, str)
        assert isinstance(result.tokens, list)
        assert isinstance(result.intent, str)
        assert isinstance(result.confidence, float)
        assert 0 <= result.confidence <= 1
    
    def test_gemstone_entity_extraction(self):
        """測試寶石實體提取"""
        query = "比較鑽石和紅寶石的硬度"
        result = self.processor.analyze_query(query)
        
        entities = result.metadata.get('entities', [])
        assert len(entities) > 0
        
        # 檢查是否提取到寶石實體
        entity_texts = [e['entity'] for e in entities]
        assert any('鑽石' in text or 'diamond' in text.lower() for text in entity_texts)
    
    def test_generate_alternative_queries(self):
        """測試替代查詢生成"""
        query = "什麼是翡翠？"
        alternatives = self.processor.generate_alternative_queries(query, num_alternatives=3)
        
        assert isinstance(alternatives, list)
        assert len(alternatives) <= 3
        for alt in alternatives:
            assert isinstance(alt, str)
            assert len(alt) > 0


class TestRAGResponse:
    """RAG響應測試"""
    
    def test_rag_response_creation(self):
        """測試RAG響應創建"""
        answer = "鑽石的硬度為摩氏硬度10級，是所有天然礦物中最硬的。"
        source_docs = []  # 簡化測試
        metadata = {"query_type": "factual"}
        
        response = RAGResponse(
            answer=answer,
            source_documents=source_docs,
            metadata=metadata
        )
        
        assert response.answer == answer
        assert response.source_documents == source_docs
        assert response.metadata == metadata
    
    def test_rag_response_to_dict(self):
        """測試RAG響應轉換為字典"""
        response = RAGResponse(
            answer="測試答案",
            source_documents=[],
            metadata={"test": "value"}
        )
        
        result_dict = response.to_dict()
        
        assert isinstance(result_dict, dict)
        assert "answer" in result_dict
        assert "sources" in result_dict
        assert "metadata" in result_dict
        assert result_dict["answer"] == "測試答案"


@pytest.fixture
def sample_queries():
    """提供測試查詢樣本"""
    return [
        "什麼是鑽石的4C標準？",
        "How to clean jade jewelry?",
        "翡翠和和田玉的區別",
        "Ruby vs sapphire comparison",
        "珍珠的保養方法"
    ]


def test_batch_query_processing(sample_queries):
    """測試批量查詢處理"""
    processor = QueryProcessor()
    
    results = []
    for query in sample_queries:
        result = processor.analyze_query(query)
        results.append(result)
    
    assert len(results) == len(sample_queries)
    
    for result in results:
        assert hasattr(result, 'original_query')
        assert hasattr(result, 'processed_query')
        assert hasattr(result, 'intent')
        assert hasattr(result, 'confidence')


if __name__ == "__main__":
    pytest.main([__file__])