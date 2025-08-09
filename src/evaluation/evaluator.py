"""
評估器模組
提供RAG系統的性能評估功能
"""

import logging
from typing import List, Dict, Any, Optional, Tuple
import time
from dataclasses import dataclass

try:
    from ragas import evaluate
    from ragas.metrics import (
        faithfulness, answer_relevancy, 
        context_precision, context_recall
    )
    RAGAS_AVAILABLE = True
except ImportError:
    RAGAS_AVAILABLE = False

from .metrics import MetricsCalculator


logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    """評估結果數據類"""
    query: str
    answer: str
    ground_truth: Optional[str]
    retrieved_contexts: List[str]
    metrics: Dict[str, float]
    response_time: float
    timestamp: str


class RAGEvaluator:
    """
    RAG系統評估器
    
    提供全面的RAG系統性能評估功能
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化評估器
        
        Args:
            config: 配置字典
        """
        self.config = config or {}
        
        # 評估配置
        self.metrics_to_evaluate = self.config.get("metrics", [
            "faithfulness", "answer_relevancy", 
            "context_precision", "context_recall"
        ])
        
        # 初始化指標計算器
        self.metrics_calculator = MetricsCalculator(self.config.get("metrics_config", {}))
        
        # RAGAS配置
        self.use_ragas = RAGAS_AVAILABLE and self.config.get("use_ragas", True)
        
        logger.info(f"RAG Evaluator initialized (RAGAS available: {RAGAS_AVAILABLE})")
    
    def evaluate_single_query(
        self,
        query: str,
        answer: str,
        retrieved_contexts: List[str],
        ground_truth: Optional[str] = None,
        rag_engine = None
    ) -> EvaluationResult:
        """
        評估單個查詢
        
        Args:
            query: 查詢問題
            answer: RAG系統生成的答案
            retrieved_contexts: 檢索到的上下文列表
            ground_truth: 標準答案（可選）
            rag_engine: RAG引擎實例
            
        Returns:
            EvaluationResult: 評估結果
        """
        start_time = time.time()
        
        try:
            metrics = {}
            
            # 使用自定義指標評估
            custom_metrics = self._evaluate_with_custom_metrics(
                query, answer, retrieved_contexts, ground_truth
            )
            metrics.update(custom_metrics)
            
            response_time = time.time() - start_time
            
            result = EvaluationResult(
                query=query,
                answer=answer,
                ground_truth=ground_truth,
                retrieved_contexts=retrieved_contexts,
                metrics=metrics,
                response_time=response_time,
                timestamp=time.strftime("%Y-%m-%d %H:%M:%S")
            )
            
            logger.debug(f"Evaluated query: {query[:50]}... Metrics: {metrics}")
            return result
            
        except Exception as e:
            logger.error(f"Failed to evaluate query: {e}")
            return EvaluationResult(
                query=query,
                answer=answer,
                ground_truth=ground_truth,
                retrieved_contexts=retrieved_contexts,
                metrics={"error": 1.0},
                response_time=time.time() - start_time,
                timestamp=time.strftime("%Y-%m-%d %H:%M:%S")
            )
    
    def _evaluate_with_custom_metrics(
        self,
        query: str,
        answer: str,
        contexts: List[str],
        ground_truth: Optional[str] = None
    ) -> Dict[str, float]:
        """使用自定義指標進行評估"""
        metrics = {}
        
        try:
            # 答案長度
            metrics["answer_length"] = len(answer.split())
            
            # 上下文相關性
            if contexts:
                context_relevance = self.metrics_calculator.calculate_context_relevance(
                    query, contexts
                )
                metrics["context_relevance"] = context_relevance
            
            # 答案完整性
            completeness = self.metrics_calculator.calculate_completeness(
                query, answer
            )
            metrics["completeness"] = completeness
            
            # 如果有標準答案，計算相似度
            if ground_truth:
                similarity = self.metrics_calculator.calculate_semantic_similarity(
                    answer, ground_truth
                )
                metrics["semantic_similarity"] = similarity
            
            # 答案流暢度
            fluency = self.metrics_calculator.calculate_fluency(answer)
            metrics["fluency"] = fluency
            
            return metrics
            
        except Exception as e:
            logger.error(f"Custom metrics evaluation failed: {e}")
            return {"evaluation_error": 1.0}
    
    def calculate_aggregate_metrics(
        self, 
        results: List[EvaluationResult]
    ) -> Dict[str, Any]:
        """
        計算聚合指標
        
        Args:
            results: 評估結果列表
            
        Returns:
            Dict[str, Any]: 聚合指標
        """
        if not results:
            return {}
        
        try:
            # 收集所有指標
            all_metrics = {}
            for result in results:
                for metric_name, value in result.metrics.items():
                    if metric_name not in all_metrics:
                        all_metrics[metric_name] = []
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        all_metrics[metric_name].append(value)
            
            # 計算統計指標
            aggregate_metrics = {
                "total_queries": len(results),
                "avg_response_time": sum(r.response_time for r in results) / len(results)
            }
            
            # 計算各指標的統計值
            for metric_name, values in all_metrics.items():
                if values:
                    aggregate_metrics[f"{metric_name}_mean"] = sum(values) / len(values)
                    aggregate_metrics[f"{metric_name}_min"] = min(values)
                    aggregate_metrics[f"{metric_name}_max"] = max(values)
            
            return aggregate_metrics
            
        except Exception as e:
            logger.error(f"Failed to calculate aggregate metrics: {e}")
            return {"error": "Failed to calculate aggregate metrics"}
