import os
import logging
import fitz  # PyMuPDF
from langchain.text_splitter import RecursiveCharacterTextSplitter

logger = logging.getLogger("document_processor")

class DocumentProcessor:
    def __init__(self, chunk_size=500, chunk_overlap=50):
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    def load_file(self, file_path):
        """讀取 PDF 或 TXT 文件並回傳純文字"""
        try:
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"找不到檔案: {file_path}")

            ext = os.path.splitext(file_path)[-1].lower()

            if ext == ".pdf":
                return self._load_pdf(file_path)
            elif ext == ".txt":
                return self._load_txt(file_path)
            else:
                raise ValueError(f"不支援的檔案格式: {ext}")

        except Exception as e:
            logger.error(f"讀取文件失敗: {e}")
            return ""

    def _load_pdf(self, file_path):
        text = ""
        try:
            doc = fitz.open(file_path)
            for page in doc:
                text += page.get_text("text") + "\n"
            logger.info(f"PDF 文件載入成功: {file_path}")
        except Exception as e:
            logger.error(f"PDF 讀取錯誤: {e}")
        return text

    def _load_txt(self, file_path):
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()
            logger.info(f"TXT 文件載入成功: {file_path}")
            return text
        except Exception as e:
            logger.error(f"TXT 讀取錯誤: {e}")
            return ""

    def split_text(self, text):
        """智能分割文本"""
        return self.splitter.split_text(text)

    def extract_metadata(self, file_path):
        """簡單 metadata 提取"""
        return {
            "file_name": os.path.basename(file_path),
            "file_size": os.path.getsize(file_path),
            "extension": os.path.splitext(file_path)[-1].lower()
        }
