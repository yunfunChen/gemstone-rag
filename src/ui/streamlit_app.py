"""
Streamlit Web應用程式主檔案
GemStone Expert - 企業級寶石知識RAG系統前端
"""

import sys
import os

# 🚀 確保可以從專案根目錄執行 src 裡的模組
# streamlit_app.py 路徑為 src/ui/streamlit_app.py
# 這段會將專案根目錄加入 Python 模組搜尋路徑中
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import streamlit as st
import logging
from typing import Dict, Any, List
from pathlib import Path
import yaml

# ✅ 建議刪除重複 import
# import os （已在上面匯入）


# 導入本地模組
try:
    from ..core.rag_engine import RAGEngine, RAGResponse
    from ..core.query_processor import QueryProcessor
    from .components import (
        render_sidebar, render_query_interface, 
        render_results, render_document_uploader
    )
except ImportError:
    # 開發環境的相對導入
    import sys
    sys.path.append(str(Path(__file__).parent.parent.parent))
    
    from src.core.rag_engine import RAGEngine, RAGResponse
    from src.core.query_processor import QueryProcessor


# 配置日誌
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GemStoneExpertApp:
    """GemStone Expert Streamlit應用程式類"""
    
    def __init__(self):
        """初始化應用程式"""
        self.config = self._load_config()
        self._setup_page_config()
        self._initialize_session_state()
        self._initialize_rag_engine()
    
    def _load_config(self) -> Dict[str, Any]:
        """載入配置檔案"""
        try:
            # 使用配置載入器
            from src.core.config_loader import ConfigLoader
            
            config_path = Path(__file__).parent.parent.parent / "config" / "config.yaml"
            loader = ConfigLoader(config_path=str(config_path))
            config = loader.load_config()
            
            # 在側邊欄顯示配置摘要
            self.config_loader = loader
            
            return config
        except Exception as e:
            logger.error(f"Failed to load config: {e}")
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """獲取預設配置"""
        return {
            "streamlit": {
                "page_title": "GemStone Expert",
                "page_icon": "💎",
                "layout": "wide"
            },
            "rag": {
                "top_k": 5
            }
        }
    
    def _setup_page_config(self) -> None:
        """設置頁面配置"""
        st.set_page_config(
            page_title=self.config.get("streamlit", {}).get("page_title", "GemStone Expert"),
            page_icon=self.config.get("streamlit", {}).get("page_icon", "💎"),
            layout=self.config.get("streamlit", {}).get("layout", "wide"),
            initial_sidebar_state="expanded"
        )
    
    def _initialize_session_state(self) -> None:
        """初始化會話狀態"""
        if "messages" not in st.session_state:
            st.session_state.messages = []
        
        if "rag_engine" not in st.session_state:
            st.session_state.rag_engine = None
        
        if "uploaded_files" not in st.session_state:
            st.session_state.uploaded_files = []
        
        if "query_history" not in st.session_state:
            st.session_state.query_history = []
    
    def _initialize_rag_engine(self) -> None:
        """初始化RAG引擎"""
        try:
            if st.session_state.rag_engine is None:
                # 導入RAG引擎
                from src.core.rag_engine import RAGEngine
                
                # 初始化真實的RAG引擎
                st.session_state.rag_engine = RAGEngine(config=self.config)
                logger.info("RAG Engine initialized successfully")
                
                # 顯示初始化狀態
                with st.sidebar:
                    stats = st.session_state.rag_engine.get_stats()
                    if stats.get("status") == "active":
                        st.success("✅ RAG系統已啟動")
                    elif stats.get("status") == "partial":
                        st.warning("⚠️ RAG系統部分功能可用")
                    else:
                        st.error("❌ RAG系統初始化失敗")
                        
        except Exception as e:
            logger.error(f"Failed to initialize RAG engine: {e}")
            st.error(f"系統初始化失敗：{str(e)}")
            
            # 嘗試回退到Mock模式
            try:
                from src.core.rag_engine import RAGEngine
                mock_config = self.config.copy()
                mock_config["llm"] = {"provider": "mock"}
                
                st.session_state.rag_engine = RAGEngine(config=mock_config)
                st.warning("已啟用演示模式，請設置API密鑰以使用完整功能")
            except Exception as fallback_error:
                logger.error(f"Fallback initialization also failed: {fallback_error}")
                st.session_state.rag_engine = None
    
    def run(self) -> None:
        """運行主應用程式"""
        # 渲染標題
        self._render_header()
        
        # 渲染側邊欄
        self._render_sidebar()
        
        # 渲染主要內容
        self._render_main_content()
        
        # 渲染頁腳
        self._render_footer()
    
    def _render_header(self) -> None:
        """渲染頁面標題"""
        st.title("💎 GemStone Expert")
        st.markdown("### 企業級寶石知識RAG系統")
        st.markdown("---")
    
    def _render_sidebar(self) -> None:
        """渲染側邊欄"""
        with st.sidebar:
            st.header("🔧 系統控制")
            
            # 文件上傳區
            self._render_file_uploader()
            
            st.markdown("---")
            
            # 系統設置
            self._render_system_settings()
            
            st.markdown("---")
            
            # 系統狀態
            self._render_system_status()
    
    def _render_file_uploader(self) -> None:
        """渲染文件上傳器"""
        st.subheader("📁 文檔上傳")
        
        uploaded_files = st.file_uploader(
            "上傳寶石相關文檔",
            type=['pdf', 'docx', 'txt', 'md'],
            accept_multiple_files=True,
            help="支援PDF、Word、文本和Markdown格式"
        )
        
        if uploaded_files:
            if st.button("處理上傳的文檔"):
                with st.spinner("正在處理文檔..."):
                    try:
                        # 使用真實的文檔處理器
                        from src.data.document_processor import DocumentProcessor
                        
                        doc_processor = DocumentProcessor(
                            config=self.config.get("document_processing", {})
                        )
                        
                        # 處理上傳的文檔
                        documents = doc_processor.process_uploaded_files(uploaded_files)
                        
                        if documents:
                            # 如果有RAG引擎且有向量存儲，添加文檔到向量庫
                            if (st.session_state.rag_engine and 
                                hasattr(st.session_state.rag_engine, 'vector_store_manager') and
                                st.session_state.rag_engine.vector_store_manager):
                                
                                st.session_state.rag_engine.vector_store_manager.add_documents(documents)
                                st.success(f"成功處理並索引 {len(documents)} 個文檔片段")
                            else:
                                st.warning(f"文檔已處理（{len(documents)} 片段），但向量資料庫未初始化，無法索引")
                        else:
                            st.error("文檔處理失敗，請檢查文件格式")
                        
                        # 更新會話狀態
                        st.session_state.uploaded_files.extend(uploaded_files)
                        
                    except Exception as e:
                        logger.error(f"Document processing failed: {e}")
                        st.error(f"文檔處理失敗：{str(e)}")
    
    def _render_system_settings(self) -> None:
        """渲染系統設置"""
        st.subheader("⚙️ 系統設置")
        
        # 檢索參數
        top_k = st.slider(
            "檢索文檔數量",
            min_value=1,
            max_value=20,
            value=self.config.get("rag", {}).get("top_k", 5),
            help="每次查詢返回的相關文檔數量"
        )
        
        # 搜索策略
        search_strategy = st.selectbox(
            "搜索策略",
            ["混合搜索", "向量搜索", "關鍵字搜索"],
            index=0,
            help="選擇文檔檢索策略"
        )
        
        # 更新配置
        if st.button("應用設置"):
            self.config["rag"]["top_k"] = top_k
            st.success("設置已更新")
    
    def _render_system_status(self) -> None:
        """渲染系統狀態"""
        st.subheader("📊 系統狀態")
        
        # 顯示系統統計信息
        if st.session_state.rag_engine:
            try:
                stats = st.session_state.rag_engine.get_stats()
                status = stats.get("status", "unknown")
                
                if status == "active":
                    st.metric("RAG引擎", "完全活躍", delta="✅")
                elif status == "partial":
                    st.metric("RAG引擎", "部分功能", delta="⚠️")
                else:
                    st.metric("RAG引擎", "待啟動", delta="🔄")
                
                # 組件狀態
                components = stats.get("components", {})
                if components.get("llm"):
                    st.success("🤖 語言模型: 已連接")
                else:
                    st.error("🤖 語言模型: 未連接")
                
                if components.get("vector_store"):
                    st.success("🗂️ 向量資料庫: 已初始化")
                else:
                    st.warning("🗂️ 向量資料庫: 未初始化")
                
                # 顯示API密鑰狀態
                if hasattr(self, 'config_loader'):
                    api_status = self.config_loader.get_api_key_status()
                    if api_status.get("openai"):
                        st.success("🔑 OpenAI API: 已配置")
                    else:
                        st.error("🔑 OpenAI API: 未配置")
                
            except Exception as e:
                st.error(f"無法獲取系統狀態: {e}")
                
            st.metric("已上傳文檔", len(st.session_state.uploaded_files))
            st.metric("查詢歷史", len(st.session_state.query_history))
            
            # 配置資訊
            if hasattr(self, 'config_loader'):
                with st.expander("配置資訊"):
                    summary = self.config_loader.get_config_summary()
                    st.json(summary)
        else:
            st.error("RAG引擎未初始化")
    
    def _render_main_content(self) -> None:
        """渲染主要內容區域"""
        # 創建標籤頁
        tab1, tab2, tab3 = st.tabs(["💬 智能問答", "📚 文檔管理", "📈 系統分析"])
        
        with tab1:
            self._render_chat_interface()
        
        with tab2:
            self._render_document_management()
        
        with tab3:
            self._render_analytics()
    
    def _render_chat_interface(self) -> None:
        """渲染聊天介面"""
        st.subheader("🤖 寶石專家助手")
        
        # 顯示歷史消息
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                
                # 如果是助手回答且有來源，顯示來源
                if message["role"] == "assistant" and "sources" in message:
                    with st.expander("查看資料來源"):
                        for i, source in enumerate(message["sources"]):
                            st.markdown(f"**來源 {i+1}:**")
                            st.markdown(f"- {source.get('title', '未知標題')}")
                            if source.get('snippet'):
                                st.markdown(f"- 摘要: {source['snippet'][:200]}...")
        
        # 查詢輸入
        if prompt := st.chat_input("請問關於寶石的問題..."):
            self._handle_user_query(prompt)
    
    def _handle_user_query(self, query: str) -> None:
        """處理用戶查詢"""
        # 添加用戶消息
        st.session_state.messages.append({"role": "user", "content": query})
        
        with st.chat_message("user"):
            st.markdown(query)
        
        # 處理查詢並生成回答
        with st.chat_message("assistant"):
            with st.spinner("思考中..."):
                response = self._process_query(query)
                
                st.markdown(response["answer"])
                
                # 添加助手回答到會話歷史
                assistant_message = {
                    "role": "assistant", 
                    "content": response["answer"]
                }
                
                if response.get("sources"):
                    assistant_message["sources"] = response["sources"]
                    
                    # 顯示來源
                    with st.expander("查看資料來源"):
                        for i, source in enumerate(response["sources"]):
                            st.markdown(f"**來源 {i+1}:**")
                            st.markdown(f"- {source.get('title', '文檔片段')}")
                            if source.get('content'):
                                st.markdown(f"- 內容: {source['content'][:200]}...")
                
                st.session_state.messages.append(assistant_message)
        
        # 添加到查詢歷史
        st.session_state.query_history.append({
            "query": query,
            "timestamp": st.session_state.get("current_time", "")
        })
    
    def _process_query(self, query: str) -> Dict[str, Any]:
        """處理查詢邏輯"""
        if st.session_state.rag_engine:
            try:
                # 使用真實的RAG引擎處理查詢
                response = st.session_state.rag_engine.query(query)
                
                # 處理來源文檔
                sources = []
                if response.source_documents:
                    for doc in response.source_documents:
                        sources.append({
                            "title": doc.metadata.get("filename", doc.metadata.get("source", "未知文檔")),
                            "content": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                            "metadata": doc.metadata
                        })
                
                return {
                    "answer": response.answer,
                    "sources": sources,
                    "metadata": response.metadata
                }
                
            except Exception as e:
                logger.error(f"Query processing failed: {e}")
                return {
                    "answer": f"抱歉，處理查詢時發生錯誤：{str(e)}",
                    "sources": [],
                    "error": str(e)
                }
        else:
            return {
                "answer": "RAG引擎未初始化，無法處理查詢。請檢查系統設置。",
                "sources": [],
                "error": "RAG engine not initialized"
            }
    
    def _render_document_management(self) -> None:
        """渲染文檔管理介面"""
        st.subheader("📚 文檔庫管理")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown("#### 已上傳的文檔")
            
            if st.session_state.uploaded_files:
                for i, file in enumerate(st.session_state.uploaded_files):
                    with st.expander(f"📄 {file.name}"):
                        st.markdown(f"**文件大小:** {file.size} bytes")
                        st.markdown(f"**文件類型:** {file.type}")
                        
                        col_a, col_b = st.columns(2)
                        with col_a:
                            if st.button(f"重新處理", key=f"reprocess_{i}"):
                                st.info("文檔重新處理中...")
                        
                        with col_b:
                            if st.button(f"移除", key=f"remove_{i}"):
                                st.session_state.uploaded_files.pop(i)
                                st.rerun()
            else:
                st.info("尚未上傳任何文檔")
        
        with col2:
            st.markdown("#### 文檔統計")
            st.metric("總文檔數", len(st.session_state.uploaded_files))
            
            # 文檔類型分佈
            if st.session_state.uploaded_files:
                file_types = {}
                for file in st.session_state.uploaded_files:
                    file_type = file.type.split('/')[-1]
                    file_types[file_type] = file_types.get(file_type, 0) + 1
                
                st.markdown("**文檔類型分佈:**")
                for file_type, count in file_types.items():
                    st.markdown(f"- {file_type}: {count}")
    
    def _render_analytics(self) -> None:
        """渲染分析介面"""
        st.subheader("📈 系統分析")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### 查詢統計")
            st.metric("總查詢數", len(st.session_state.query_history))
            
            if st.session_state.query_history:
                st.markdown("**最近查詢:**")
                for query in st.session_state.query_history[-5:]:
                    st.markdown(f"- {query['query']}")
        
        with col2:
            st.markdown("#### 系統性能")
            st.metric("平均回應時間", "1.2s", delta="-0.3s")
            st.metric("系統運行時間", "2小時 15分鐘")
        
        # 查詢趨勢圖（示例）
        if st.session_state.query_history:
            st.markdown("#### 查詢趨勢")
            st.line_chart([len(st.session_state.query_history)])
    
    def _render_footer(self) -> None:
        """渲染頁腳"""
        st.markdown("---")
        st.markdown(
            "🚀 **GemStone Expert** - 企業級寶石知識RAG系統 | "
            "© 2024 | 基於 LangChain & OpenAI 構建"
        )


def main():
    """主函數"""
    app = GemStoneExpertApp()
    app.run()


if __name__ == "__main__":
    main()