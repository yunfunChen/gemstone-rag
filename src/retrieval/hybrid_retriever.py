"""
混合檢索器模組
結合向量相似度搜索和關鍵字搜索的混合檢索策略
"""

import logging
from typing import List, Dict, Any, Optional, Union
import re

from langchain.schema import Document
from langchain.vectorstores.base import VectorStore
#from langchain.retrievers import BaseRetriever
from langchain.callbacks.manager import CallbackManagerForRetrieverRun


logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    混合檢索器
    
    結合向量相似度搜索和關鍵字匹配，提供更全面的檢索結果
    """
    
    def __init__(
        self,
        vector_store: VectorStore,
        config: Optional[Dict[str, Any]] = None
    ):
        """
        初始化混合檢索器
        
        Args:
            vector_store: 向量存儲實例
            config: 配置字典
        """
        #super().__init__()
        
        self.vector_store = vector_store
        self.config = config or {}
        
        # 檢索配置
        self.top_k = self.config.get("top_k", 5)
        self.similarity_threshold = self.config.get("similarity_threshold", 0.7)
        self.enable_rerank = self.config.get("rerank", True)
        
        # 混合檢索權重
        hybrid_weights = self.config.get("hybrid_weights", {})
        self.vector_weight = hybrid_weights.get("vector", 0.7)
        self.keyword_weight = hybrid_weights.get("keyword", 0.3)
        
        # 寶石相關關鍵詞
        self._initialize_keyword_patterns()
        
        logger.info("Hybrid retriever initialized")
    
    def _initialize_keyword_patterns(self) -> None:
        """初始化關鍵字模式"""
        self.gemstone_patterns = {
            # 寶石類型
            'gemstone_types': [
                r'\b(?:diamond|ruby|sapphire|emerald|jade|pearl|topaz|amethyst|opal)\b',
                r'\b(?:鑽石|紅寶石|藍寶石|祖母綠|翡翠|珍珠|黃玉|紫晶|蛋白石)\b'
            ],
            # 品質評估
            'quality_terms': [
                r'\b(?:clarity|cut|color|carat|grade|quality|certificate)\b',
                r'\b(?:淨度|切工|顏色|克拉|等級|品質|證書)\b'
            ],
            # 特性描述
            'characteristics': [
                r'\b(?:hardness|luster|transparency|brilliance|fire)\b',
                r'\b(?:硬度|光澤|透明度|亮度|火彩)\b'
            ],
            # 價格相關
            'pricing': [
                r'\b(?:price|value|cost|expensive|cheap|investment)\b',
                r'\b(?:價格|價值|成本|昂貴|便宜|投資)\b'
            ]
        }
    
    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        """
        獲取相關文檔
        
        Args:
            query: 查詢文本
            run_manager: 回調管理器
            
        Returns:
            List[Document]: 相關文檔列表
        """
        try:
            # 向量檢索
            vector_docs = self._vector_search(query)
            
            # 關鍵字檢索
            keyword_docs = self._keyword_search(query)
            
            # 合併和去重
            combined_docs = self._combine_results(vector_docs, keyword_docs, query)
            
            # 重新排序（如果啟用）
            if self.enable_rerank:
                combined_docs = self._rerank_documents(combined_docs, query)
            
            # 限制返回數量
            return combined_docs[:self.top_k]
            
        except Exception as e:
            logger.error(f"Hybrid retrieval failed: {e}")
            # 降級到純向量搜索
            return self._vector_search(query)[:self.top_k]
    
    def _vector_search(self, query: str) -> List[Document]:
        """向量相似度搜索"""
        try:
            docs = self.vector_store.similarity_search(query, k=self.top_k * 2)
            
            # 添加檢索方法標記
            for doc in docs:
                doc.metadata['retrieval_method'] = 'vector'
                doc.metadata['similarity_score'] = 0.8  # 預設分數
            
            return docs
            
        except Exception as e:
            logger.error(f"Vector search failed: {e}")
            return []
    
    def _keyword_search(self, query: str) -> List[Document]:
        """關鍵字搜索"""
        try:
            # 檢測查詢中的關鍵字模式
            matched_patterns = self._match_keyword_patterns(query)
            
            if matched_patterns:
                docs = self.vector_store.similarity_search(query, k=self.top_k)
                
                # 添加檢索方法標記
                for doc in docs:
                    doc.metadata['retrieval_method'] = 'keyword'
                    doc.metadata['keyword_matches'] = matched_patterns
                
                return docs
            
            return []
            
        except Exception as e:
            logger.error(f"Keyword search failed: {e}")
            return []
    
    def _match_keyword_patterns(self, query: str) -> List[str]:
        """匹配關鍵字模式"""
        matched_patterns = []
        query_lower = query.lower()
        
        for pattern_type, patterns in self.gemstone_patterns.items():
            for pattern in patterns:
                if re.search(pattern, query_lower):
                    matched_patterns.append(pattern_type)
                    break
        
        return matched_patterns
    
    def _combine_results(
        self, 
        vector_docs: List[Document], 
        keyword_docs: List[Document],
        query: str
    ) -> List[Document]:
        """合併檢索結果"""
        # 使用內容去重
        seen_content = set()
        combined_docs = []
        
        # 處理向量檢索結果
        for doc in vector_docs:
            content_hash = hash(doc.page_content)
            if content_hash not in seen_content:
                doc.metadata['combined_score'] = (
                    doc.metadata.get('similarity_score', 0.5) * self.vector_weight
                )
                combined_docs.append(doc)
                seen_content.add(content_hash)
        
        # 處理關鍵字檢索結果
        for doc in keyword_docs:
            content_hash = hash(doc.page_content)
            if content_hash not in seen_content:
                keyword_score = self._calculate_keyword_score(doc, query)
                doc.metadata['combined_score'] = keyword_score * self.keyword_weight
                combined_docs.append(doc)
                seen_content.add(content_hash)
        
        # 按分數排序
        combined_docs.sort(
            key=lambda x: x.metadata.get('combined_score', 0), 
            reverse=True
        )
        
        return combined_docs
    
    def _calculate_keyword_score(self, doc: Document, query: str) -> float:
        """計算關鍵字匹配分數"""
        try:
            content_lower = doc.page_content.lower()
            query_lower = query.lower()
            
            # 計算查詢詞匹配度
            query_words = set(query_lower.split())
            content_words = set(content_lower.split())
            
            # 計算交集比例
            intersection = len(query_words.intersection(content_words))
            union = len(query_words.union(content_words))
            
            jaccard_score = intersection / union if union > 0 else 0
            
            return min(jaccard_score, 1.0)
            
        except Exception as e:
            logger.error(f"Keyword score calculation failed: {e}")
            return 0.5
    
    def _rerank_documents(self, docs: List[Document], query: str) -> List[Document]:
        """重新排序文檔"""
        try:
            # 基於綜合因子重新排序
            for doc in docs:
                base_score = doc.metadata.get('combined_score', 0)
                length_penalty = self._calculate_length_penalty(doc)
                
                final_score = base_score * 0.8 + length_penalty * 0.2
                doc.metadata['final_score'] = final_score
            
            # 按最終分數重新排序
            docs.sort(key=lambda x: x.metadata.get('final_score', 0), reverse=True)
            
            return docs
            
        except Exception as e:
            logger.error(f"Document reranking failed: {e}")
            return docs
    
    def _calculate_length_penalty(self, doc: Document) -> float:
        """計算長度懲罰"""
        content_length = len(doc.page_content)
        ideal_min, ideal_max = 200, 2000
        
        if ideal_min <= content_length <= ideal_max:
            return 1.0
        elif content_length < ideal_min:
            return content_length / ideal_min
        else:
            return ideal_max / content_length
    
    def get_relevant_documents(self, query: str, **kwargs) -> List[Document]:
        """
        公共接口：獲取相關文檔
        
        Args:
            query: 查詢文本
            **kwargs: 額外參數
            
        Returns:
            List[Document]: 相關文檔列表
        """
        try:
            from langchain.callbacks.manager import CallbackManagerForRetrieverRun
            run_manager = CallbackManagerForRetrieverRun.get_noop_manager()
            
            return self._get_relevant_documents(query, run_manager=run_manager)
            
        except Exception as e:
            logger.error(f"Get relevant documents failed: {e}")
            return []
    
    def as_retriever(self, **kwargs):
        """
        返回檢索器實例，符合LangChain標準
        
        Returns:
            BaseRetriever: 兼容的檢索器實例
        """
        from langchain.schema.retriever import BaseRetriever
        from langchain.callbacks.manager import CallbackManagerForRetrieverRun
        from typing import List
        
        class CompatibleRetriever(BaseRetriever):
            def __init__(self, hybrid_retriever):
                super().__init__()
                # 使用object.__setattr__避免Pydantic驗證
                object.__setattr__(self, 'hybrid_retriever', hybrid_retriever)
            
            def _get_relevant_documents(
                self, 
                query: str, 
                *, 
                run_manager: CallbackManagerForRetrieverRun
            ) -> List[Document]:
                return self.hybrid_retriever.get_relevant_documents(query)
        
        return CompatibleRetriever(self)
