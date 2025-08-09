"""
Streamlit UI 組件模組
提供可重用的UI組件和功能
"""

import streamlit as st
import pandas as pd
from typing import List, Dict, Any, Optional
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go


def render_sidebar() -> Dict[str, Any]:
    """
    渲染側邊欄
    
    Returns:
        Dict[str, Any]: 側邊欄配置
    """
    with st.sidebar:
        st.header("🔧 系統設置")
        
        # RAG 配置
        with st.expander("RAG 參數", expanded=True):
            top_k = st.slider("檢索文檔數量", 1, 20, 5)
            temperature = st.slider("回答創造性", 0.0, 1.0, 0.1, 0.1)
            max_tokens = st.slider("最大輸出長度", 100, 2000, 1000, 100)
        
        # 檢索策略
        search_strategy = st.selectbox(
            "檢索策略",
            ["hybrid", "vector", "keyword"],
            format_func=lambda x: {
                "hybrid": "混合檢索",
                "vector": "向量檢索", 
                "keyword": "關鍵字檢索"
            }.get(x, x)
        )
        
        # 語言設置
        language = st.selectbox(
            "回答語言",
            ["zh-TW", "zh-CN", "en"],
            format_func=lambda x: {
                "zh-TW": "繁體中文",
                "zh-CN": "簡體中文",
                "en": "English"
            }.get(x, x)
        )
        
        return {
            "top_k": top_k,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "search_strategy": search_strategy,
            "language": language
        }


def render_query_interface() -> Optional[str]:
    """
    渲染查詢介面
    
    Returns:
        Optional[str]: 用戶輸入的查詢
    """
    st.subheader("💬 寶石知識問答")
    
    # 預設問題按鈕
    st.markdown("**快速開始：**")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("💎 鑽石4C標準"):
            return "什麼是鑽石的4C評級標準？"
    
    with col2:
        if st.button("🔴 紅寶石特徵"):
            return "紅寶石有哪些主要特徵和品質指標？"
    
    with col3:
        if st.button("💚 翡翠保養"):
            return "如何正確保養翡翠首飾？"
    
    # 主要輸入區
    query = st.text_area(
        "請輸入您的問題：",
        placeholder="例如：什麼是藍寶石的星光效應？",
        height=100
    )
    
    # 高級選項
    with st.expander("高級選項"):
        col1, col2 = st.columns(2)
        
        with col1:
            include_images = st.checkbox("包含圖片說明")
            include_prices = st.checkbox("包含價格信息")
        
        with col2:
            detail_level = st.selectbox(
                "詳細程度",
                ["簡要", "標準", "詳細"],
                index=1
            )
    
    if st.button("🔍 提問", type="primary"):
        if query.strip():
            return query
        else:
            st.warning("請輸入問題")
    
    return None


def render_results(response: Dict[str, Any]) -> None:
    """
    渲染查詢結果
    
    Args:
        response: RAG系統的響應結果
    """
    if not response:
        return
    
    # 主要回答
    st.markdown("### 💡 回答")
    st.markdown(response.get("answer", "未找到相關信息"))
    
    # 來源文檔
    sources = response.get("sources", [])
    if sources:
        st.markdown("### 📚 參考來源")
        
        for i, source in enumerate(sources, 1):
            with st.expander(f"來源 {i}: {source.get('title', f'文檔片段 {i}')}"):
                # 來源信息
                col1, col2 = st.columns([3, 1])
                
                with col1:
                    content = source.get("content", "")
                    if len(content) > 300:
                        st.markdown(f"{content[:300]}...")
                    else:
                        st.markdown(content)
                
                with col2:
                    # 相關性分數
                    score = source.get("similarity_score", 0.0)
                    st.metric("相關性", f"{score:.2%}")
                    
                    # 文檔類型
                    doc_type = source.get("type", "unknown")
                    st.markdown(f"**類型:** {doc_type}")
    
    # 額外信息
    metadata = response.get("metadata", {})
    if metadata:
        with st.expander("🔍 查詢詳情"):
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown(f"**處理時間:** {metadata.get('processing_time', 'N/A')}")
                st.markdown(f"**檢索方法:** {metadata.get('retrieval_method', 'N/A')}")
            
            with col2:
                st.markdown(f"**文檔數量:** {len(sources)}")
                st.markdown(f"**查詢類型:** {metadata.get('query_type', 'N/A')}")


def render_document_uploader() -> List[Any]:
    """
    渲染文檔上傳器
    
    Returns:
        List[Any]: 上傳的文件列表
    """
    st.subheader("📁 文檔上傳")
    
    # 支持的文件類型
    supported_types = ['pdf', 'docx', 'txt', 'md', 'html']
    
    uploaded_files = st.file_uploader(
        "選擇寶石相關文檔",
        type=supported_types,
        accept_multiple_files=True,
        help=f"支援格式: {', '.join(supported_types).upper()}"
    )
    
    if uploaded_files:
        st.success(f"已選擇 {len(uploaded_files)} 個文件")
        
        # 顯示文件詳情
        with st.expander("文件詳情"):
            file_data = []
            for file in uploaded_files:
                file_data.append({
                    "文件名": file.name,
                    "大小": f"{file.size / 1024:.2f} KB",
                    "類型": file.type
                })
            
            df = pd.DataFrame(file_data)
            st.dataframe(df, use_container_width=True)
        
        # 處理按鈕
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🚀 處理文檔", type="primary"):
                return uploaded_files
        
        with col2:
            if st.button("🗑️ 清空選擇"):
                st.rerun()
    
    return []


def render_chat_message(role: str, content: str, sources: List[Dict] = None) -> None:
    """
    渲染聊天消息
    
    Args:
        role: 角色 ('user' 或 'assistant')
        content: 消息內容
        sources: 來源文檔列表
    """
    with st.chat_message(role):
        st.markdown(content)
        
        if role == "assistant" and sources:
            with st.expander(f"📚 查看 {len(sources)} 個來源"):
                for i, source in enumerate(sources, 1):
                    st.markdown(f"**來源 {i}:** {source.get('title', '未知')}")
                    if source.get('snippet'):
                        st.markdown(f"*{source['snippet']}*")
                    st.markdown("---")


def render_system_stats(stats: Dict[str, Any]) -> None:
    """
    渲染系統統計信息
    
    Args:
        stats: 統計數據字典
    """
    st.subheader("📊 系統統計")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "文檔總數",
            stats.get("total_documents", 0),
            delta=stats.get("documents_delta", 0)
        )
    
    with col2:
        st.metric(
            "今日查詢",
            stats.get("today_queries", 0),
            delta=stats.get("queries_delta", 0)
        )
    
    with col3:
        st.metric(
            "平均回應時間",
            f"{stats.get('avg_response_time', 0):.2f}s",
            delta=f"{stats.get('response_time_delta', 0):+.2f}s"
        )
    
    with col4:
        st.metric(
            "系統可用性",
            f"{stats.get('uptime_percentage', 99.9):.1f}%"
        )


def render_query_analytics(query_history: List[Dict]) -> None:
    """
    渲染查詢分析圖表
    
    Args:
        query_history: 查詢歷史列表
    """
    if not query_history:
        st.info("暫無查詢歷史數據")
        return
    
    st.subheader("📈 查詢分析")
    
    # 準備數據
    df = pd.DataFrame(query_history)
    
    # 時間趨勢圖
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['hour'] = df['timestamp'].dt.hour
        
        # 按小時統計查詢數量
        hourly_stats = df.groupby('hour').size().reset_index(name='count')
        
        fig = px.bar(
            hourly_stats,
            x='hour',
            y='count',
            title="每小時查詢統計",
            labels={'hour': '小時', 'count': '查詢數量'}
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # 查詢類型分析
    if 'query_type' in df.columns:
        type_stats = df['query_type'].value_counts()
        
        fig = px.pie(
            values=type_stats.values,
            names=type_stats.index,
            title="查詢類型分佈"
        )
        st.plotly_chart(fig, use_container_width=True)


def render_document_stats(documents: List[Dict]) -> None:
    """
    渲染文檔統計信息
    
    Args:
        documents: 文檔列表
    """
    if not documents:
        st.info("暫無文檔數據")
        return
    
    st.subheader("📄 文檔統計")
    
    # 基本統計
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("總文檔數", len(documents))
    
    with col2:
        total_size = sum(doc.get('size', 0) for doc in documents)
        st.metric("總大小", f"{total_size / 1024 / 1024:.2f} MB")
    
    with col3:
        avg_size = total_size / len(documents) if documents else 0
        st.metric("平均大小", f"{avg_size / 1024:.2f} KB")
    
    # 文檔類型分佈
    type_counts = {}
    for doc in documents:
        doc_type = doc.get('type', 'unknown')
        type_counts[doc_type] = type_counts.get(doc_type, 0) + 1
    
    if type_counts:
        fig = px.pie(
            values=list(type_counts.values()),
            names=list(type_counts.keys()),
            title="文檔類型分佈"
        )
        st.plotly_chart(fig, use_container_width=True)


def render_progress_bar(current: int, total: int, text: str = "") -> None:
    """
    渲染進度條
    
    Args:
        current: 當前進度
        total: 總進度
        text: 進度文本
    """
    progress = current / total if total > 0 else 0
    
    progress_bar = st.progress(progress)
    
    if text:
        st.text(f"{text} ({current}/{total})")
    else:
        st.text(f"進度: {current}/{total} ({progress:.1%})")


def render_error_message(error: str, details: str = None) -> None:
    """
    渲染錯誤消息
    
    Args:
        error: 錯誤消息
        details: 錯誤詳情
    """
    st.error(error)
    
    if details:
        with st.expander("錯誤詳情"):
            st.text(details)


def render_success_message(message: str, details: Dict = None) -> None:
    """
    渲染成功消息
    
    Args:
        message: 成功消息
        details: 詳細信息
    """
    st.success(message)
    
    if details:
        with st.expander("詳細信息"):
            st.json(details)


def create_download_link(data: str, filename: str, link_text: str = "下載") -> None:
    """
    創建下載鏈接
    
    Args:
        data: 要下載的數據
        filename: 文件名
        link_text: 鏈接文本
    """
    st.download_button(
        label=link_text,
        data=data,
        file_name=filename,
        mime='text/plain'
    )


def render_feedback_form() -> Optional[Dict[str, Any]]:
    """
    渲染反饋表單
    
    Returns:
        Optional[Dict[str, Any]]: 反饋數據
    """
    with st.expander("💭 意見反饋"):
        rating = st.slider("系統評分", 1, 5, 3)
        
        feedback_type = st.selectbox(
            "反饋類型",
            ["一般建議", "功能需求", "錯誤報告", "其他"]
        )
        
        feedback_text = st.text_area(
            "詳細說明",
            placeholder="請描述您的意見或建議..."
        )
        
        if st.button("提交反饋"):
            if feedback_text.strip():
                return {
                    "rating": rating,
                    "type": feedback_type,
                    "text": feedback_text,
                    "timestamp": datetime.now().isoformat()
                }
            else:
                st.warning("請填寫反饋內容")
    
    return None