"""
RAG引擎核心模組
提供檢索增強生成的主要功能
"""

import logging
from typing import List, Dict, Any, Optional
from pathlib import Path
from datetime import datetime

from langchain.llms.base import BaseLLM
from langchain.embeddings.base import Embeddings
from langchain.vectorstores.base import VectorStore
from langchain.schema import Document
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

from src.retrieval.vector_store import VectorStoreManager
from src.retrieval.hybrid_retriever import HybridRetriever
from src.core.query_processor import QueryProcessor
from src.data.document_processor import DocumentProcessor
from src.core.llm_interface import LLMManager, create_llm_from_config
from src.data.embedding_generator import EmbeddingGenerator

logger = logging.getLogger(__name__)


class RAGResponse:
    """RAG響應結果類"""
    
    def __init__(
        self, 
        answer: str, 
        source_documents: Optional[List[Document]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ):
        self.answer = answer
        self.source_documents = source_documents or []
        self.metadata = metadata or {}
        
    def to_dict(self) -> Dict[str, Any]:
        """轉換為字典格式"""
        return {
            "answer": self.answer,
            "sources": [doc.metadata for doc in self.source_documents],
            "metadata": self.metadata
        }


class RAGEngine:
    """
    RAG引擎核心類
    
    負責整合檢索和生成功能，提供完整的RAG服務
    """
    
    def __init__(
        self,
        llm: Optional[BaseLLM] = None,
        embeddings: Optional[Embeddings] = None,
        vector_store: Optional[VectorStore] = None,
        config: Optional[Dict[str, Any]] = None
    ):
        self.config = config or {}
        self.llm = llm
        self.embeddings = embeddings
        self.vector_store = vector_store
        
        # 新增：LLM和嵌入管理器
        self.llm_manager: Optional[LLMManager] = None
        self.embedding_generator: Optional[EmbeddingGenerator] = None
        
        # 初始化組件
        self._initialize_components()
        
        logger.info("RAG Engine initialized successfully")
    
    def _initialize_components(self) -> None:
        """初始化RAG組件"""
        try:
            # 初始化LLM管理器（如果沒有提供LLM）
            if not self.llm:
                llm_config = self.config.get("llm", {})
                self.llm_manager = LLMManager(llm_config)
                self.llm = self.llm_manager.get_llm()
                logger.info("LLM initialized via LLMManager")
            
            # 初始化嵌入生成器（如果沒有提供embeddings）
            if not self.embeddings:
                embedding_config = self.config.get("embeddings", {})
                self.embedding_generator = EmbeddingGenerator(embedding_config)
                self.embeddings = self.embedding_generator._get_embeddings()
                logger.info("Embeddings initialized via EmbeddingGenerator")
            
            # 初始化向量存儲
            if not self.vector_store and self.embeddings:
                try:
                    self.vector_store_manager = VectorStoreManager(
                        embeddings=self.embeddings,
                        config=self.config.get("vector_store", {})
                    )
                    self.vector_store = self.vector_store_manager.get_store()
                    logger.info("Vector store initialized")
                except Exception as vector_error:
                    logger.error(f"Failed to initialize vector store: {vector_error}")
                    self.vector_store_manager = None
                    self.vector_store = None
            
            # 初始化查詢處理器
            self.query_processor = QueryProcessor(config=self.config.get("query_processing", {}))
            
            # 初始化混合檢索器
            logger.info(f"Checking vector store: {self.vector_store is not None}")
            logger.info(f"Vector store type: {type(self.vector_store)}")
            logger.info(f"Vector store bool: {bool(self.vector_store)}")
            
            # 強制檢查 - 繞過任何奇怪的布爾轉換問題
            if self.vector_store is not None:
                try:
                    logger.info("Attempting to initialize HybridRetriever...")
                    self.retriever = HybridRetriever(
                        vector_store=self.vector_store,
                        config=self.config.get("retrieval", {})
                    )
                    logger.info("Hybrid retriever initialized successfully")
                except Exception as retriever_error:
                    logger.error(f"Failed to initialize hybrid retriever: {retriever_error}")
                    import traceback
                    logger.error(traceback.format_exc())
                    self.retriever = None
            else:
                self.retriever = None
                logger.warning(f"No vector store available (vector_store={self.vector_store}), retriever not initialized")
            
            # 設置RAG鏈
            self._setup_rag_chain()
            
        except Exception as e:
            logger.error(f"Failed to initialize RAG components: {e}")
            # 嘗試回退到最小配置
            self._fallback_initialization()
    
    def _fallback_initialization(self) -> None:
        """回退初始化 - 使用Mock組件"""
        try:
            logger.warning("Attempting fallback initialization with mock components")
            
            # 使用Mock LLM
            if not self.llm:
                mock_config = {"provider": "mock"}
                self.llm_manager = LLMManager(mock_config)
                self.llm = self.llm_manager.get_llm()
            
            # 基本查詢處理器
            self.query_processor = QueryProcessor()
            
            logger.info("Fallback initialization completed")
            
        except Exception as e:
            logger.error(f"Fallback initialization also failed: {e}")
            raise
    
    def _setup_rag_chain(self) -> None:
        """設置RAG鏈"""
        if not (self.llm and self.retriever):
            logger.warning("LLM or retriever not available, RAG chain not initialized")
            return
            
        try:
            prompt_template = self._create_prompt_template()
            self.rag_chain = RetrievalQA.from_chain_type(
                llm=self.llm,
                chain_type=self.config.get("rag", {}).get("chain_type", "stuff"),
                retriever=self.retriever.as_retriever(),
                return_source_documents=self.config.get("rag", {}).get("return_source_documents", True),
                chain_type_kwargs={"prompt": prompt_template}
            )
            logger.info("RAG chain setup completed")
        except Exception as e:
            logger.error(f"Failed to setup RAG chain: {e}")
            raise
    
    def _create_prompt_template(self) -> PromptTemplate:
        """創建提示模板"""
        template = """使用以下文檔內容來回答用戶的問題。如果文檔中沒有相關信息，請說明無法從提供的資料中找到答案。

文檔內容：
{context}

問題：{question}

請基於上述文檔內容提供詳細且準確的答案："""
        
        return PromptTemplate(
            template=template,
            input_variables=["context", "question"]
        )
    
    def load_documents(self, documents_path: str, file_types: Optional[List[str]] = None) -> None:
        """
        載入文檔到向量數據庫
        
        Args:
            documents_path: 文檔路径
            file_types: 支持的文件類型列表
        """
        try:
            doc_processor = DocumentProcessor(config=self.config.get("document_processing", {}))
            documents = doc_processor.process_directory(
                Path(documents_path), 
                file_types=file_types
            )
            if documents and hasattr(self, 'vector_store_manager'):
                self.vector_store_manager.add_documents(documents)
                logger.info(f"Loaded {len(documents)} documents to vector store")
        except Exception as e:
            logger.error(f"Failed to load documents: {e}")
            raise
    
    def query(self, question: str, **kwargs) -> RAGResponse:
        """
        處理用戶查詢
        
        Args:
            question: 用戶問題
            **kwargs: 額外參數
            
        Returns:
            RAGResponse: 包含答案和元數據的響應對象
        """
        try:
            # 處理查詢
            processed_query = self.query_processor.process(question)
            
            # 如果有完整的RAG鏈，使用RAG回答
            if hasattr(self, 'rag_chain') and self.rag_chain:
                result = self.rag_chain({"query": processed_query})
                return RAGResponse(
                    answer=result["result"],
                    source_documents=result.get("source_documents", []),
                    metadata={
                        "original_query": question,
                        "processed_query": processed_query,
                        "timestamp": self._get_timestamp(),
                        "retrieval_method": "rag_chain"
                    }
                )
            
            # 如果只有LLM，直接回答
            elif self.llm:
                response = self.llm.predict(processed_query)
                return RAGResponse(
                    answer=response,
                    metadata={
                        "original_query": question,
                        "processed_query": processed_query,
                        "timestamp": self._get_timestamp(),
                        "retrieval_method": "llm_only"
                    }
                )
            
            # 沒有可用的組件
            else:
                logger.error("No LLM or RAG chain available")
                return RAGResponse(
                    answer="系統初始化未完成，請檢查LLM配置或稍後再試。",
                    metadata={
                        "error": "No LLM available",
                        "timestamp": self._get_timestamp()
                    }
                )
                
        except Exception as e:
            logger.error(f"Query processing failed: {e}")
            return RAGResponse(
                answer="處理查詢時發生錯誤，請檢查輸入或稍後重試。",
                metadata={
                    "error": str(e),
                    "timestamp": self._get_timestamp()
                }
            )
    
    def get_similar_documents(
        self, 
        query: str, 
        top_k: int = 5
    ) -> List[Document]:
        """獲取相似文檔"""
        try:
            if self.retriever:
                return self.retriever.get_relevant_documents(query, top_k=top_k)
            return []
        except Exception as e:
            logger.error(f"Failed to retrieve similar documents: {e}")
            return []
    
    def get_stats(self) -> Dict[str, Any]:
        """獲取系統統計信息"""
        stats = {
            "status": "active" if hasattr(self, 'rag_chain') and self.rag_chain else "partial",
            "components": {
                "llm": self.llm is not None,
                "llm_manager": self.llm_manager is not None,
                "embeddings": self.embeddings is not None,
                "embedding_generator": self.embedding_generator is not None,
                "vector_store": self.vector_store is not None,
                "retriever": hasattr(self, 'retriever') and self.retriever is not None,
                "rag_chain": hasattr(self, 'rag_chain') and self.rag_chain is not None
            }
        }
        
        # LLM統計信息
        if self.llm_manager:
            try:
                stats["llm_stats"] = self.llm_manager.get_stats()
            except Exception as e:
                logger.warning(f"Failed to get LLM stats: {e}")
        
        # 向量存儲統計信息
        if hasattr(self, 'vector_store_manager') and self.vector_store_manager:
            try:
                stats["vector_store_stats"] = self.vector_store_manager.get_stats()
            except Exception as e:
                logger.warning(f"Failed to get vector store stats: {e}")
        
        # 嵌入生成器信息
        if self.embedding_generator:
            try:
                stats["embedding_stats"] = {
                    "provider": self.embedding_generator.provider,
                    "model": self.embedding_generator.model,
                    "dimension": self.embedding_generator.get_dimension()
                }
            except Exception as e:
                logger.warning(f"Failed to get embedding stats: {e}")
        
        return stats
    
    def _get_timestamp(self) -> str:
        """獲取當前時間戳"""
        return datetime.now().isoformat()
    
    def reset(self) -> None:
        """重置RAG引擎"""
        try:
            if hasattr(self, 'vector_store_manager'):
                self.vector_store_manager.clear()
            self._initialize_components()
            logger.info("RAG Engine reset successfully")
        except Exception as e:
            logger.error(f"Failed to reset RAG Engine: {e}")
            raise
