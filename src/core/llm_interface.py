"""
LLM接口管理模組
提供統一的大語言模型接口和管理功能
"""

import os
import logging
from typing import Dict, Any, Optional, List, Union
from abc import ABC, abstractmethod

from langchain.llms.base import BaseLLM
from langchain.schema import BaseMessage, HumanMessage, AIMessage

# 嘗試導入不同的LLM提供商
try:
    from langchain_openai import ChatOpenAI
    HAS_OPENAI = True
except ImportError:
    try:
        from langchain.chat_models import ChatOpenAI
        HAS_OPENAI = True
    except ImportError:
        HAS_OPENAI = False

try:
    from langchain_anthropic import ChatAnthropic
    HAS_ANTHROPIC = True
except ImportError:
    HAS_ANTHROPIC = False

logger = logging.getLogger(__name__)


class APIKeyManager:
    """API密鑰管理器"""
    
    @staticmethod
    def get_openai_key() -> Optional[str]:
        """獲取OpenAI API密鑰"""
        return os.getenv("OPENAI_API_KEY")
    
    @staticmethod
    def get_anthropic_key() -> Optional[str]:
        """獲取Anthropic API密鑰"""
        return os.getenv("ANTHROPIC_API_KEY")
    
    @staticmethod
    def validate_key(provider: str, api_key: str) -> bool:
        """驗證API密鑰格式"""
        if not api_key:
            return False
        
        if provider == "openai":
            return api_key.startswith("sk-")
        elif provider == "anthropic":
            return api_key.startswith("sk-ant-")
        
        return False


class BaseLLMInterface(ABC):
    """LLM接口基類"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.model_name = config.get("model", "gpt-3.5-turbo")
        self.temperature = config.get("temperature", 0.1)
        self.max_tokens = config.get("max_tokens", 1000)
        self.top_p = config.get("top_p", 0.9)
    
    @abstractmethod
    def get_llm(self) -> BaseLLM:
        """獲取LLM實例"""
        pass
    
    @abstractmethod
    def test_connection(self) -> bool:
        """測試連接"""
        pass


class OpenAIInterface(BaseLLMInterface):
    """OpenAI LLM接口"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.api_key = APIKeyManager.get_openai_key()
        
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY environment variable not set")
        
        if not APIKeyManager.validate_key("openai", self.api_key):
            raise ValueError("Invalid OpenAI API key format")
    
    def get_llm(self) -> BaseLLM:
        """獲取OpenAI LLM實例"""
        if not HAS_OPENAI:
            raise ImportError("OpenAI library not installed. Run: pip install langchain-openai")
        
        return ChatOpenAI(
            model_name=self.model_name,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            top_p=self.top_p,
            openai_api_key=self.api_key
        )
    
    def test_connection(self) -> bool:
        """測試OpenAI連接"""
        try:
            llm = self.get_llm()
            response = llm.predict("測試連接")
            return bool(response)
        except Exception as e:
            logger.error(f"OpenAI connection test failed: {e}")
            return False


class AnthropicInterface(BaseLLMInterface):
    """Anthropic LLM接口"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.api_key = APIKeyManager.get_anthropic_key()
        
        if not self.api_key:
            raise ValueError("ANTHROPIC_API_KEY environment variable not set")
        
        if not APIKeyManager.validate_key("anthropic", self.api_key):
            raise ValueError("Invalid Anthropic API key format")
    
    def get_llm(self) -> BaseLLM:
        """獲取Anthropic LLM實例"""
        if not HAS_ANTHROPIC:
            raise ImportError("Anthropic library not installed. Run: pip install langchain-anthropic")
        
        return ChatAnthropic(
            model=self.model_name,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            anthropic_api_key=self.api_key
        )
    
    def test_connection(self) -> bool:
        """測試Anthropic連接"""
        try:
            llm = self.get_llm()
            response = llm.predict("測試連接")
            return bool(response)
        except Exception as e:
            logger.error(f"Anthropic connection test failed: {e}")
            return False


class MockLLMInterface(BaseLLMInterface):
    """Mock LLM接口 - 用於測試和開發"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.responses = config.get("mock_responses", [
            "這是一個模擬回答，用於測試和開發階段。",
            "Mock LLM 正在正常工作。請設置真實的API密鑰以使用實際的LLM服務。"
        ])
        self.response_index = 0
    
    def get_llm(self) -> BaseLLM:
        """獲取Mock LLM實例"""
        try:
            from langchain_community.llms import FakeListLLM
        except ImportError:
            from langchain.llms.fake import FakeListLLM
        return FakeListLLM(responses=self.responses)
    
    def test_connection(self) -> bool:
        """測試Mock連接 - 總是返回True"""
        return True


class LLMFactory:
    """LLM工廠類"""
    
    SUPPORTED_PROVIDERS = {
        "openai": OpenAIInterface,
        "anthropic": AnthropicInterface,
        "mock": MockLLMInterface
    }
    
    @classmethod
    def create_llm_interface(
        cls, 
        provider: str, 
        config: Dict[str, Any]
    ) -> BaseLLMInterface:
        """
        創建LLM接口
        
        Args:
            provider: 提供商名稱 (openai, anthropic, mock)
            config: 配置字典
            
        Returns:
            BaseLLMInterface: LLM接口實例
        """
        if provider not in cls.SUPPORTED_PROVIDERS:
            available = ", ".join(cls.SUPPORTED_PROVIDERS.keys())
            raise ValueError(f"Unsupported provider: {provider}. Available: {available}")
        
        interface_class = cls.SUPPORTED_PROVIDERS[provider]
        
        try:
            return interface_class(config)
        except Exception as e:
            logger.error(f"Failed to create {provider} interface: {e}")
            
            # 如果創建失敗且不是mock，嘗試回退到mock
            if provider != "mock":
                logger.warning(f"Falling back to mock LLM due to {provider} failure")
                return cls.create_llm_interface("mock", config)
            
            raise
    
    @classmethod
    def get_available_providers(cls) -> List[str]:
        """獲取可用的提供商列表"""
        available = []
        
        # 檢查OpenAI
        if HAS_OPENAI and APIKeyManager.get_openai_key():
            available.append("openai")
        
        # 檢查Anthropic
        if HAS_ANTHROPIC and APIKeyManager.get_anthropic_key():
            available.append("anthropic")
        
        # Mock總是可用
        available.append("mock")
        
        return available


class LLMManager:
    """LLM管理器 - 統一入口"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化LLM管理器
        
        Args:
            config: LLM配置字典
        """
        self.config = config
        self.provider = config.get("provider", "openai")
        self._llm_interface: Optional[BaseLLMInterface] = None
        self._llm: Optional[BaseLLM] = None
    
    def get_llm(self) -> BaseLLM:
        """獲取LLM實例"""
        if self._llm is None:
            self._initialize_llm()
        return self._llm
    
    def _initialize_llm(self) -> None:
        """初始化LLM"""
        try:
            # 首先嘗試指定的提供商
            self._llm_interface = LLMFactory.create_llm_interface(
                self.provider, 
                self.config
            )
            
            # 測試連接
            if not self._llm_interface.test_connection():
                logger.warning(f"{self.provider} connection test failed")
                
                # 嘗試其他可用提供商
                available_providers = LLMFactory.get_available_providers()
                for provider in available_providers:
                    if provider != self.provider:
                        try:
                            self._llm_interface = LLMFactory.create_llm_interface(
                                provider, 
                                self.config
                            )
                            if self._llm_interface.test_connection():
                                logger.info(f"Successfully connected using {provider}")
                                break
                        except Exception:
                            continue
            
            self._llm = self._llm_interface.get_llm()
            logger.info(f"LLM initialized successfully with provider: {self.provider}")
            
        except Exception as e:
            logger.error(f"Failed to initialize LLM: {e}")
            # 最後回退到Mock
            self._llm_interface = LLMFactory.create_llm_interface("mock", self.config)
            self._llm = self._llm_interface.get_llm()
            logger.warning("Using Mock LLM as fallback")
    
    def test_llm(self) -> Dict[str, Any]:
        """測試LLM功能"""
        try:
            llm = self.get_llm()
            test_query = "請簡短回答：什麼是人工智慧？"
            response = llm.predict(test_query)
            
            return {
                "status": "success",
                "provider": self.provider,
                "model": self.config.get("model"),
                "test_query": test_query,
                "response": response,
                "response_length": len(response)
            }
        except Exception as e:
            return {
                "status": "error",
                "provider": self.provider,
                "error": str(e)
            }
    
    def get_stats(self) -> Dict[str, Any]:
        """獲取LLM統計信息"""
        return {
            "provider": self.provider,
            "model": self.config.get("model"),
            "temperature": self.config.get("temperature"),
            "max_tokens": self.config.get("max_tokens"),
            "available_providers": LLMFactory.get_available_providers(),
            "has_api_key": bool(APIKeyManager.get_openai_key() or APIKeyManager.get_anthropic_key()),
            "status": "active" if self._llm else "not_initialized"
        }


def create_llm_from_config(config: Dict[str, Any]) -> BaseLLM:
    """
    從配置創建LLM實例 - 便捷函數
    
    Args:
        config: 配置字典
        
    Returns:
        BaseLLM: LLM實例
    """
    manager = LLMManager(config)
    return manager.get_llm()