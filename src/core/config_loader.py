"""
配置載入器模組
負責載入和管理系統配置，整合環境變數
"""

import os
import yaml
import logging
from pathlib import Path
from typing import Dict, Any, Optional
from dotenv import load_dotenv

logger = logging.getLogger(__name__)


class ConfigLoader:
    """配置載入器"""
    
    def __init__(self, config_path: Optional[str] = None, env_file: Optional[str] = None):
        """
        初始化配置載入器
        
        Args:
            config_path: YAML配置文件路徑
            env_file: .env文件路徑
        """
        self.config_path = config_path
        self.env_file = env_file
        self._config: Optional[Dict[str, Any]] = None
        
        # 載入環境變數
        self._load_environment()
    
    def _load_environment(self) -> None:
        """載入環境變數"""
        try:
            # 嘗試載入.env文件
            if self.env_file and os.path.exists(self.env_file):
                load_dotenv(self.env_file)
                logger.info(f"Loaded environment variables from {self.env_file}")
            else:
                # 自動搜尋.env文件
                for env_path in [".env", "../.env", "../../.env"]:
                    if os.path.exists(env_path):
                        load_dotenv(env_path)
                        logger.info(f"Loaded environment variables from {env_path}")
                        break
        except Exception as e:
            logger.warning(f"Failed to load environment variables: {e}")
    
    def load_config(self) -> Dict[str, Any]:
        """載入完整配置"""
        if self._config is None:
            self._config = self._build_config()
        return self._config
    
    def _build_config(self) -> Dict[str, Any]:
        """構建配置字典"""
        config = {}
        
        # 1. 載入基礎YAML配置
        base_config = self._load_yaml_config()
        if base_config:
            config.update(base_config)
        
        # 2. 使用環境變數覆蓋配置
        config = self._override_with_env(config)
        
        # 3. 驗證關鍵配置
        config = self._validate_config(config)
        
        logger.info("Configuration loaded successfully")
        return config
    
    def _load_yaml_config(self) -> Optional[Dict[str, Any]]:
        """載入YAML配置文件"""
        try:
            # 確定配置文件路徑
            if self.config_path:
                config_file = Path(self.config_path)
            else:
                # 自動搜尋配置文件
                possible_paths = [
                    "config/config.yaml",
                    "../config/config.yaml", 
                    "../../config/config.yaml"
                ]
                config_file = None
                for path in possible_paths:
                    if Path(path).exists():
                        config_file = Path(path)
                        break
                
                if not config_file:
                    logger.warning("No config.yaml found, using defaults")
                    return {}
            
            # 載入YAML
            if config_file.exists():
                with open(config_file, 'r', encoding='utf-8') as f:
                    config = yaml.safe_load(f)
                logger.info(f"Loaded YAML config from {config_file}")
                return config or {}
            
        except Exception as e:
            logger.error(f"Failed to load YAML config: {e}")
        
        return {}
    
    def _override_with_env(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """使用環境變數覆蓋配置"""
        try:
            # LLM配置覆蓋
            llm_config = config.setdefault("llm", {})
            
            if os.getenv("LLM_PROVIDER"):
                llm_config["provider"] = os.getenv("LLM_PROVIDER")
            
            if os.getenv("LLM_MODEL"):
                llm_config["model"] = os.getenv("LLM_MODEL")
            
            if os.getenv("LLM_TEMPERATURE"):
                try:
                    llm_config["temperature"] = float(os.getenv("LLM_TEMPERATURE"))
                except ValueError:
                    pass
            
            if os.getenv("LLM_MAX_TOKENS"):
                try:
                    llm_config["max_tokens"] = int(os.getenv("LLM_MAX_TOKENS"))
                except ValueError:
                    pass
            
            # 嵌入模型配置覆蓋
            embeddings_config = config.setdefault("embeddings", {})
            
            if os.getenv("EMBEDDING_MODEL"):
                embeddings_config["model"] = os.getenv("EMBEDDING_MODEL")
            
            # 向量資料庫配置覆蓋
            vector_store_config = config.setdefault("vector_store", {})
            
            if os.getenv("VECTOR_DB_PATH"):
                vector_store_config["persist_directory"] = os.getenv("VECTOR_DB_PATH")
            
            if os.getenv("COLLECTION_NAME"):
                vector_store_config["collection_name"] = os.getenv("COLLECTION_NAME")
            
            # 日誌配置覆蓋
            if os.getenv("LOG_LEVEL"):
                logging.getLogger().setLevel(getattr(logging, os.getenv("LOG_LEVEL").upper()))
            
        except Exception as e:
            logger.error(f"Failed to override config with environment variables: {e}")
        
        return config
    
    def _validate_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """驗證和設置預設值"""
        # 確保必要的配置存在
        config.setdefault("llm", {})
        config["llm"].setdefault("provider", "openai")
        config["llm"].setdefault("model", "gpt-3.5-turbo")
        config["llm"].setdefault("temperature", 0.1)
        config["llm"].setdefault("max_tokens", 1000)
        
        config.setdefault("embeddings", {})
        config["embeddings"].setdefault("provider", "openai")
        config["embeddings"].setdefault("model", "text-embedding-ada-002")
        
        config.setdefault("vector_store", {})
        config["vector_store"].setdefault("provider", "chroma")
        config["vector_store"].setdefault("persist_directory", "data/vector_db")
        config["vector_store"].setdefault("collection_name", "gemstone_knowledge")
        
        config.setdefault("retrieval", {})
        config["retrieval"].setdefault("strategy", "hybrid")
        config["retrieval"].setdefault("top_k", 5)
        
        config.setdefault("document_processing", {})
        config["document_processing"].setdefault("chunk_size", 1000)
        config["document_processing"].setdefault("chunk_overlap", 200)
        
        return config
    
    def get_api_key_status(self) -> Dict[str, bool]:
        """獲取API密鑰狀態"""
        return {
            "openai": bool(os.getenv("OPENAI_API_KEY")),
            "anthropic": bool(os.getenv("ANTHROPIC_API_KEY"))
        }
    
    def get_config_summary(self) -> Dict[str, Any]:
        """獲取配置摘要"""
        config = self.load_config()
        
        return {
            "llm_provider": config.get("llm", {}).get("provider"),
            "llm_model": config.get("llm", {}).get("model"),
            "embedding_model": config.get("embeddings", {}).get("model"),
            "vector_store": config.get("vector_store", {}).get("provider"),
            "api_keys": self.get_api_key_status(),
            "config_loaded": bool(self._config)
        }


def get_default_config() -> Dict[str, Any]:
    """獲取預設配置 - 便捷函數"""
    loader = ConfigLoader()
    return loader.load_config()


def load_config_with_env(config_path: Optional[str] = None) -> Dict[str, Any]:
    """載入配置並整合環境變數 - 便捷函數"""
    loader = ConfigLoader(config_path=config_path)
    return loader.load_config()