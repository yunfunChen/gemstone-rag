"""
文檔處理器模組
負責處理各種格式的文檔並轉換為標準格式
"""

import logging
from typing import List, Dict, Any, Optional
from pathlib import Path
import mimetypes

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
try:
    from langchain_community.document_loaders import (
        PyPDFLoader, Docx2txtLoader, TextLoader, BSHTMLLoader
    )
    try:
        from langchain_community.document_loaders import UnstructuredMarkdownLoader
        HAS_UNSTRUCTURED = True
    except ImportError:
        HAS_UNSTRUCTURED = False
        logger.warning("unstructured package not available, markdown files will be treated as text files")
except ImportError:
    from langchain.document_loaders import (
        PyPDFLoader, Docx2txtLoader, TextLoader, BSHTMLLoader
    )
    try:
        from langchain.document_loaders import UnstructuredMarkdownLoader
        HAS_UNSTRUCTURED = True
    except ImportError:
        HAS_UNSTRUCTURED = False
        logger.warning("unstructured package not available, markdown files will be treated as text files")


logger = logging.getLogger(__name__)


class DocumentProcessor:
    """
    文檔處理器
    
    支援多種文檔格式的載入、處理和分割
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化文檔處理器
        
        Args:
            config: 配置字典
        """
        self.config = config or {}
        
        # 文本分割配置
        self.chunk_size = self.config.get("chunk_size", 1000)
        self.chunk_overlap = self.config.get("chunk_overlap", 200)
        
        # 支援的文件格式
        self.supported_formats = self.config.get("supported_formats", [
            "pdf", "docx", "txt", "md", "html", "json"
        ])
        
        # 初始化文本分割器
        self._initialize_text_splitter()
        
        logger.info("Document processor initialized")
    
    def _initialize_text_splitter(self) -> None:
        """初始化文本分割器"""
        separators = self.config.get("text_splitter", {}).get(
            "separators", ["\n\n", "\n", " ", ""]
        )
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=separators
        )
    
    def process_file(self, file_path: Path) -> List[Document]:
        """
        處理單個文檔
        
        Args:
            file_path: 文檔路径
            
        Returns:
            List[Document]: 處理後的文檔片段列表
        """
        try:
            if not file_path.exists():
                raise FileNotFoundError(f"File not found: {file_path}")
            
            # 檢測文件格式
            file_extension = file_path.suffix.lower().lstrip('.')
            
            if file_extension not in self.supported_formats:
                logger.warning(f"Unsupported file format: {file_extension}")
                return []
            
            # 載入文檔
            loader = self._get_loader(file_path, file_extension)
            documents = loader.load()
            
            # 添加元數據
            for doc in documents:
                doc.metadata.update({
                    "source": str(file_path),
                    "filename": file_path.name,
                    "file_type": file_extension,
                    "file_size": file_path.stat().st_size
                })
            
            # 分割文檔
            split_documents = self.text_splitter.split_documents(documents)
            
            logger.info(f"Processed {file_path.name}: {len(split_documents)} chunks")
            return split_documents
            
        except Exception as e:
            logger.error(f"Failed to process file {file_path}: {e}")
            return []
    
    def _get_loader(self, file_path: Path, file_extension: str):
        """獲取適當的文檔載入器"""
        # 處理markdown文件
        if file_extension == "md":
            if HAS_UNSTRUCTURED:
                return UnstructuredMarkdownLoader(str(file_path))
            else:
                # 如果沒有unstructured，使用TextLoader
                logger.info(f"Using TextLoader for {file_path.name} (unstructured not available)")
                try:
                    return TextLoader(str(file_path), encoding="utf-8")
                except UnicodeDecodeError:
                    return TextLoader(str(file_path), encoding="utf-8", errors="replace")
        
        # 處理JSON文件
        if file_extension == "json":
            return self._create_json_loader(file_path)
        
        # 標準載入器
        loaders = {
            "pdf": PyPDFLoader,
            "docx": Docx2txtLoader,
            "txt": TextLoader,
            "html": BSHTMLLoader
        }
        
        loader_class = loaders.get(file_extension)
        if not loader_class:
            raise ValueError(f"No loader available for {file_extension}")
        
        # 特殊處理需要編碼參數的載入器
        if file_extension in ["txt", "html"]:
            try:
                return loader_class(str(file_path), encoding="utf-8")
            except (TypeError, UnicodeDecodeError):
                # 如果不支持encoding參數或編碼失敗，嘗試其他方式
                try:
                    return loader_class(str(file_path))
                except UnicodeDecodeError:
                    return TextLoader(str(file_path), encoding="utf-8", errors="replace")
        else:
            return loader_class(str(file_path))
    
    def process_directory(
        self, 
        directory_path: Path, 
        file_types: Optional[List[str]] = None
    ) -> List[Document]:
        """
        處理目錄中的所有支援文檔
        
        Args:
            directory_path: 目錄路径
            file_types: 要處理的文件類型列表
            
        Returns:
            List[Document]: 所有處理後的文檔片段
        """
        try:
            if not directory_path.exists():
                raise FileNotFoundError(f"Directory not found: {directory_path}")
            
            if not directory_path.is_dir():
                raise ValueError(f"Path is not a directory: {directory_path}")
            
            # 確定要處理的文件類型
            target_types = file_types or self.supported_formats
            
            all_documents = []
            
            # 遞歸處理所有支援的文件
            for file_path in directory_path.rglob("*"):
                if file_path.is_file():
                    file_extension = file_path.suffix.lower().lstrip('.')
                    
                    if file_extension in target_types:
                        documents = self.process_file(file_path)
                        all_documents.extend(documents)
            
            logger.info(f"Processed directory {directory_path}: {len(all_documents)} total chunks")
            return all_documents
            
        except Exception as e:
            logger.error(f"Failed to process directory {directory_path}: {e}")
            return []
    
    def process_uploaded_files(self, uploaded_files: List[Any]) -> List[Document]:
        """
        處理上傳的文件（Streamlit用）
        
        Args:
            uploaded_files: Streamlit上傳的文件列表
            
        Returns:
            List[Document]: 處理後的文檔片段列表
        """
        all_documents = []
        
        for uploaded_file in uploaded_files:
            try:
                # 獲取文件內容
                content = uploaded_file.read()
                
                # 根據文件類型處理
                file_extension = uploaded_file.name.split('.')[-1].lower()
                
                if file_extension not in self.supported_formats:
                    logger.warning(f"Unsupported file format: {file_extension}")
                    continue
                
                # 創建臨時文檔
                documents = self._process_file_content(
                    content, 
                    uploaded_file.name, 
                    file_extension
                )
                
                all_documents.extend(documents)
                
            except Exception as e:
                logger.error(f"Failed to process uploaded file {uploaded_file.name}: {e}")
        
        return all_documents
    
    def _process_file_content(
        self, 
        content: bytes, 
        filename: str, 
        file_extension: str
    ) -> List[Document]:
        """處理文件內容"""
        try:
            # 簡化處理：對於文本文件直接處理內容
            if file_extension == "txt":
                text = content.decode('utf-8')
                document = Document(
                    page_content=text,
                    metadata={
                        "source": filename,
                        "filename": filename,
                        "file_type": file_extension
                    }
                )
                return self.text_splitter.split_documents([document])
            
            # 對於其他格式，需要寫入臨時文件處理
            import tempfile
            
            with tempfile.NamedTemporaryFile(suffix=f".{file_extension}", delete=False) as tmp_file:
                tmp_file.write(content)
                tmp_path = Path(tmp_file.name)
            
            try:
                documents = self.process_file(tmp_path)
                # 更新metadata
                for doc in documents:
                    doc.metadata["source"] = filename
                    doc.metadata["filename"] = filename
                return documents
            finally:
                # 清理臨時文件
                tmp_path.unlink(missing_ok=True)
                
        except Exception as e:
            logger.error(f"Failed to process file content for {filename}: {e}")
            return []
    
    def get_supported_formats(self) -> List[str]:
        """獲取支援的文件格式"""
        return self.supported_formats
    
    def validate_file(self, file_path: Path) -> bool:
        """驗證文件是否可以處理"""
        try:
            if not file_path.exists():
                return False
            
            file_extension = file_path.suffix.lower().lstrip('.')
            return file_extension in self.supported_formats
            
        except Exception:
            return False
    
    def get_file_stats(self, documents: List[Document]) -> Dict[str, Any]:
        """獲取文檔統計信息"""
        stats = {
            "total_documents": len(documents),
            "total_characters": sum(len(doc.page_content) for doc in documents),
            "file_types": {},
            "sources": set()
        }
        
        for doc in documents:
            # 文件類型統計
            file_type = doc.metadata.get("file_type", "unknown")
            stats["file_types"][file_type] = stats["file_types"].get(file_type, 0) + 1
            
            # 來源統計
            stats["sources"].add(doc.metadata.get("source", "unknown"))
        
        stats["unique_sources"] = len(stats["sources"])
        stats["sources"] = list(stats["sources"])
        
        return stats
    
    def _create_json_loader(self, file_path: Path):
        """創建JSON文件載入器"""
        class JSONLoader:
            def __init__(self, file_path):
                self.file_path = file_path
            
            def load(self):
                import json
                try:
                    with open(self.file_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    
                    # 將JSON轉換為文本
                    if isinstance(data, dict):
                        text = json.dumps(data, ensure_ascii=False, indent=2)
                    elif isinstance(data, list):
                        text = json.dumps(data, ensure_ascii=False, indent=2)
                    else:
                        text = str(data)
                    
                    return [Document(
                        page_content=text,
                        metadata={
                            "source": str(file_path),
                            "file_type": "json"
                        }
                    )]
                except Exception as e:
                    logger.error(f"Failed to load JSON file {file_path}: {e}")
                    return []
        
        return JSONLoader(file_path)