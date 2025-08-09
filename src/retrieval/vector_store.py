"""
向量存儲管理模組
負責向量數據庫的操作和管理
"""

import logging
from typing import List, Dict, Any, Optional
from pathlib import Path

import chromadb
from chromadb.config import Settings
from langchain_community.vectorstores import Chroma
from langchain.embeddings.base import Embeddings
from langchain.schema import Document


logger = logging.getLogger(__name__)


class VectorStoreManager:
    """
    向量存儲管理器
    
    負責管理ChromaDB向量數據庫的操作
    """
    
    def __init__(
        self,
        embeddings: Embeddings,
        config: Optional[Dict[str, Any]] = None
    ):
        """
        初始化向量存儲管理器
        
        Args:
            embeddings: 嵌入模型實例
            config: 配置字典
        """
        self.embeddings = embeddings
        self.config = config or {}
        
        # 配置參數
        self.collection_name = self.config.get("collection_name", "gemstone_knowledge")
        self.persist_directory = self.config.get("persist_directory", "data/vector_db")
        self.distance_function = self.config.get("distance_function", "cosine")
        
        # 初始化向量存儲
        self._initialize_vector_store()
        
        logger.info(f"Vector store manager initialized with collection: {self.collection_name}")
    
    def _initialize_vector_store(self) -> None:
        """初始化向量存儲"""
        try:
            # 處理測試環境的臨時存儲
            if self.persist_directory == ":memory:" or "tmp" in str(self.persist_directory).lower():
                # 使用內存存儲
                try:
                    self.vector_store = Chroma(
                        collection_name=self.collection_name,
                        embedding_function=self.embeddings
                    )
                except Exception as e:
                    if "already exists" in str(e):
                        # 如果已存在，嘗試重用或重置
                        logger.warning(f"Collection {self.collection_name} already exists, attempting to reuse")
                        try:
                            # 嘗試刪除現有集合並重建
                            client = chromadb.EphemeralClient()
                            try:
                                client.delete_collection(name=self.collection_name)
                            except Exception:
                                pass
                            self.vector_store = Chroma(
                                collection_name=f"{self.collection_name}_{id(self)}",
                                embedding_function=self.embeddings
                            )
                        except Exception:
                            # 最後嘗試使用唯一名稱
                            import time
                            unique_name = f"{self.collection_name}_{int(time.time() * 1000)}"
                            self.vector_store = Chroma(
                                collection_name=unique_name,
                                embedding_function=self.embeddings
                            )
                            self.collection_name = unique_name  # 更新集合名稱
                    else:
                        raise e
                
                # 為內存模式設置客戶端
                if not hasattr(self, 'client'):
                    self.client = chromadb.EphemeralClient()
            else:
                # 使用持久化存儲
                # 確保持久化目錄存在
                Path(self.persist_directory).mkdir(parents=True, exist_ok=True)
                
                # 創建ChromaDB設置
                chroma_settings = Settings(
                    persist_directory=self.persist_directory,
                    anonymized_telemetry=False
                )
                
                # 初始化Chroma向量存儲
                self.vector_store = Chroma(
                    collection_name=self.collection_name,
                    embedding_function=self.embeddings,
                    persist_directory=self.persist_directory,
                    client_settings=chroma_settings
                )
                
                # 獲取底層客戶端
                try:
                    self.client = chromadb.PersistentClient(
                        path=self.persist_directory,
                        settings=chroma_settings
                    )
                except Exception as client_error:
                    logger.warning(f"Failed to create persistent client: {client_error}")
                    # 回退到基本客戶端
                    self.client = chromadb.EphemeralClient()
            
            logger.info("Vector store initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize vector store: {e}")
            raise
    
    def add_documents(self, documents: List[Document]) -> List[str]:
        """
        添加文檔到向量存儲
        
        Args:
            documents: 文檔列表
            
        Returns:
            List[str]: 文檔ID列表
        """
        try:
            if not documents:
                logger.warning("No documents to add")
                return []
            
            # 準備文檔內容和元數據
            texts = [doc.page_content for doc in documents]
            metadatas = [doc.metadata for doc in documents]
            
            # 生成唯一ID
            ids = [f"doc_{i}_{hash(text)}" for i, text in enumerate(texts)]
            
            # 添加到向量存儲
            self.vector_store.add_texts(
                texts=texts,
                metadatas=metadatas,
                ids=ids
            )
            
            # 持久化
            self.vector_store.persist()
            
            logger.info(f"Added {len(documents)} documents to vector store")
            return ids
            
        except Exception as e:
            logger.error(f"Failed to add documents: {e}")
            raise
    
    def similarity_search(
        self,
        query: str,
        k: int = 5,
        filter_dict: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """
        相似性搜索
        
        Args:
            query: 查詢文本
            k: 返回的文檔數量
            filter_dict: 過濾條件
            
        Returns:
            List[Document]: 相似文檔列表
        """
        try:
            # 執行相似性搜索
            if filter_dict:
                results = self.vector_store.similarity_search(
                    query=query,
                    k=k,
                    filter=filter_dict
                )
            else:
                results = self.vector_store.similarity_search(
                    query=query,
                    k=k
                )
            
            logger.debug(f"Similarity search returned {len(results)} documents")
            return results
            
        except Exception as e:
            logger.error(f"Similarity search failed: {e}")
            return []
    
    def get_store(self) -> Chroma:
        """
        獲取向量存儲實例
        
        Returns:
            Chroma: 向量存儲實例
        """
        return self.vector_store
    
    def get_stats(self) -> Dict[str, Any]:
        """
        獲取統計信息
        
        Returns:
            Dict[str, Any]: 統計信息
        """
        try:
            if hasattr(self, 'client') and self.client:
                try:
                    collection = self.client.get_collection(name=self.collection_name)
                    count = collection.count()
                except Exception:
                    # 如果集合不存在，嘗試創建
                    collection = self.client.get_or_create_collection(name=self.collection_name)
                    count = collection.count()
                
                stats = {
                    "collection_name": self.collection_name,
                    "document_count": count,
                    "persist_directory": self.persist_directory,
                    "distance_function": self.distance_function,
                    "status": "active"
                }
            else:
                stats = {
                    "collection_name": self.collection_name,
                    "document_count": 0,
                    "persist_directory": self.persist_directory,
                    "distance_function": self.distance_function,
                    "status": "client_not_available"
                }
            
            return stats
            
        except Exception as e:
            logger.error(f"Failed to get stats: {e}")
            return {
                "status": "error", 
                "error": str(e),
                "collection_name": self.collection_name
            }
    
    def clear(self) -> None:
        """清空向量存儲"""
        try:
            # 刪除集合
            self.client.delete_collection(name=self.collection_name)
            
            # 重新初始化
            self._initialize_vector_store()
            
            logger.info("Vector store cleared")
            
        except Exception as e:
            logger.error(f"Failed to clear vector store: {e}")
            raise


# 保持向後相容性
class VectorStore:
    """舊版VectorStore類，保持向後相容性"""
    
    def __init__(self, db_path="data/chroma", collection_name="documents"):
        try:
            self.client = chromadb.PersistentClient(path=db_path)
            self.collection = self.client.get_or_create_collection(
                name=collection_name
            )
            logger.info("Chroma 向量資料庫初始化完成")
        except Exception as e:
            logger.error(f"Chroma 初始化失敗: {e}")
            raise

    def add_document(self, doc_id, text, metadata=None):
        try:
            self.collection.add(documents=[text], ids=[doc_id], metadatas=[metadata or {}])
            logger.info(f"文檔已新增至向量庫: {doc_id}")
        except Exception as e:
            logger.error(f"新增文檔失敗: {e}")

    def search(self, query, top_k=5):
        try:
            results = self.collection.query(query_texts=[query], n_results=top_k)
            return [
                {"text": doc, "metadata": meta}
                for doc, meta in zip(results["documents"][0], results["metadatas"][0])
            ]
        except Exception as e:
            logger.error(f"向量搜尋失敗: {e}")
            return []
