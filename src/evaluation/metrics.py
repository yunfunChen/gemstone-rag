"""
評估指標計算模組
提供各種RAG系統評估指標的計算方法
"""

import logging
from typing import List, Dict, Any, Optional


logger = logging.getLogger(__name__)


class MetricsCalculator:
    """評估指標計算器"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化指標計算器
        
        Args:
            config: 配置字典
        """
        self.config = config or {}
        logger.info("Metrics calculator initialized")
    
    def calculate_context_relevance(self, query: str, contexts: List[str]) -> float:
        """
        計算上下文相關性
        
        Args:
            query: 查詢文本
            contexts: 上下文列表
            
        Returns:
            float: 相關性分數 (0-1)
        """
        try:
            if not contexts:
                return 0.0
            
            query_words = set(query.lower().split())
            total_relevance = 0.0
            
            for context in contexts:
                context_words = set(context.lower().split())
                
                # 計算詞彙重疊
                intersection = len(query_words.intersection(context_words))
                union = len(query_words.union(context_words))
                
                if union > 0:
                    relevance = intersection / union
                    total_relevance += relevance
            
            return total_relevance / len(contexts)
            
        except Exception as e:
            logger.error(f"Context relevance calculation failed: {e}")
            return 0.0
    
    def calculate_completeness(self, query: str, answer: str) -> float:
        """
        計算答案完整性
        
        Args:
            query: 查詢文本
            answer: 答案文本
            
        Returns:
            float: 完整性分數 (0-1)
        """
        try:
            if not answer.strip():
                return 0.0
            
            # 簡化的完整性評估：基於答案長度
            answer_length = len(answer.split())
            
            if answer_length < 10:
                return answer_length / 10
            elif answer_length > 200:
                return 0.8  # 過長可能有冗餘
            else:
                return 1.0
            
        except Exception as e:
            logger.error(f"Completeness calculation failed: {e}")
            return 0.0
    
    def calculate_semantic_similarity(self, text1: str, text2: str) -> float:
        """
        計算語義相似度（簡化版本）
        
        Args:
            text1: 第一個文本
            text2: 第二個文本
            
        Returns:
            float: 相似度分數 (0-1)
        """
        try:
            if not text1.strip() or not text2.strip():
                return 0.0
            
            # 簡化的相似度計算：基於詞彙重疊
            words1 = set(text1.lower().split())
            words2 = set(text2.lower().split())
            
            intersection = len(words1.intersection(words2))
            union = len(words1.union(words2))
            
            if union == 0:
                return 0.0
            
            return intersection / union
            
        except Exception as e:
            logger.error(f"Semantic similarity calculation failed: {e}")
            return 0.0
    
    def calculate_fluency(self, text: str) -> float:
        """
        計算文本流暢度（簡化版本）
        
        Args:
            text: 文本
            
        Returns:
            float: 流暢度分數 (0-1)
        """
        try:
            if not text.strip():
                return 0.0
            
            # 簡化的流暢度評估
            sentences = [s.strip() for s in text.split('.') if s.strip()]
            if len(sentences) == 0:
                return 0.3
            
            # 基於句子數量和平均長度
            avg_sentence_length = sum(len(s.split()) for s in sentences) / len(sentences)
            
            if 5 <= avg_sentence_length <= 25:
                return 0.8
            else:
                return 0.5
            
        except Exception as e:
            logger.error(f"Fluency calculation failed: {e}")
            return 0.0
