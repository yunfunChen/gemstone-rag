# embedding_generator.py

from typing import List, Optional, Dict, Any
import logging
from langchain.embeddings.base import Embeddings
try:
    from langchain_openai import OpenAIEmbeddings
except ImportError:
    try:
        from langchain_community.embeddings import OpenAIEmbeddings
    except ImportError:
        from langchain.embeddings.openai import OpenAIEmbeddings

logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """嵌入向量生成器，支援多種嵌入模型"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化嵌入生成器
        
        Args:
            config: 嵌入配置字典
        """
        self.config = config
        self.provider = config.get("provider", "openai")
        self.model = config.get("model", "text-embedding-ada-002")
        self.chunk_size = config.get("chunk_size", 1000)
        self.chunk_overlap = config.get("chunk_overlap", 200)
        
        self._embeddings: Optional[Embeddings] = None
        
    def _get_embeddings(self) -> Embeddings:
        """獲取嵌入模型實例"""
        if self._embeddings is None:
            if self.provider == "openai":
                try:
                    self._embeddings = OpenAIEmbeddings(
                        model=self.model,
                        chunk_size=self.chunk_size
                    )
                except Exception as e:
                    logger.error(f"Failed to initialize OpenAI embeddings: {e}")
                    # 回退到Mock嵌入
                    logger.warning("Falling back to mock embeddings")
                    self._embeddings = self._create_mock_embeddings()
            elif self.provider == "mock":
                self._embeddings = self._create_mock_embeddings()
            else:
                raise ValueError(f"不支援的嵌入提供者: {self.provider}")
                
        return self._embeddings
    
    def _create_mock_embeddings(self) -> Embeddings:
        """創建Mock嵌入模型"""
        class MockEmbeddings(Embeddings):
            def embed_documents(self, texts: List[str]) -> List[List[float]]:
                """為文檔生成Mock嵌入向量"""
                import random
                random.seed(42)  # 固定種子確保一致性
                return [[random.random() for _ in range(1536)] for _ in texts]
            
            def embed_query(self, text: str) -> List[float]:
                """為查詢生成Mock嵌入向量"""
                import random
                random.seed(hash(text) % 1000)  # 基於文本內容的種子
                return [random.random() for _ in range(1536)]
        
        logger.info("Created mock embeddings with 1536 dimensions")
        return MockEmbeddings()
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        為文檔列表生成嵌入向量
        
        Args:
            texts: 文檔文本列表
            
        Returns:
            嵌入向量列表
        """
        try:
            embeddings = self._get_embeddings()
            return embeddings.embed_documents(texts)
        except Exception as e:
            logger.error(f"文檔嵌入生成失敗: {e}")
            raise
    
    def embed_query(self, text: str) -> List[float]:
        """
        為查詢文本生成嵌入向量
        
        Args:
            text: 查詢文本
            
        Returns:
            嵌入向量
        """
        try:
            embeddings = self._get_embeddings()
            return embeddings.embed_query(text)
        except Exception as e:
            logger.error(f"查詢嵌入生成失敗: {e}")
            raise
    
    def get_dimension(self) -> int:
        """獲取嵌入向量維度"""
        if self.model == "text-embedding-ada-002":
            return 1536
        else:
            # 對於其他模型，嘗試生成一個測試嵌入來獲取維度
            try:
                test_embedding = self.embed_query("test")
                return len(test_embedding)
            except Exception:
                return 1536  # 默認維度