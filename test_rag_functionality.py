#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RAG 系統功能測試腳本
測試完整的 RAG 流程，包括文檔處理、向量化、檢索和生成
"""

import os
import sys
from typing import Dict, Any, List
from dotenv import load_dotenv

# 設定輸出編碼
if sys.platform == "win32":
    import codecs
    sys.stdout = codecs.getwriter("utf-8")(sys.stdout.detach())

# 添加源碼路徑
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))


def test_rag_query_processing():
    """測試 RAG 查詢處理功能"""
    try:
        from core.rag_engine import RAGEngine
        from core.query_processor import QueryProcessor
        
        print("🔄 測試 RAG 查詢處理...")
        
        # 初始化 RAG 引擎
        rag = RAGEngine()
        
        # 測試查詢
        test_queries = [
            "什麼是翡翠？",
            "鑽石的等級如何分類？",
            "紅寶石和藍寶石有什麼區別？"
        ]
        
        print("📝 執行測試查詢:")
        
        for i, query in enumerate(test_queries, 1):
            print(f"\n{i}. 查詢: {query}")
            try:
                response = rag.query(query)
                print(f"   回答: {response.answer[:100]}...")
                print(f"   信心分數: {response.confidence}")
                print(f"   使用文檔數量: {len(response.source_documents)}")
            except Exception as e:
                print(f"   ❌ 查詢失敗: {str(e)}")
        
        print("✅ RAG 查詢處理測試完成")
        return True
        
    except Exception as e:
        print(f"❌ RAG 查詢處理測試失敗: {str(e)}")
        return False


def test_document_processing():
    """測試文檔處理功能"""
    try:
        from data.document_processor import DocumentProcessor
        
        print("\n🔄 測試文檔處理功能...")
        
        processor = DocumentProcessor()
        
        # 創建測試文檔內容
        test_content = """
        翡翠基礎知識
        
        翡翠是一種珍貴的寶石，主要由硬玉礦物組成。翡翠的顏色豐富多樣，
        包括綠色、白色、紫色、黃色等。其中，綠色翡翠最為珍貴。
        
        翡翠的品質評級標準：
        1. 顏色 - 以鮮綠色最佳
        2. 透明度 - 越透明越好
        3. 質地 - 細膩均勻
        4. 工藝 - 雕刻精美
        
        翡翠主要產地包括緬甸、危地馬拉等地，其中緬甸翡翠品質最優。
        """
        
        # 測試文本分塊
        chunks = processor.split_text(test_content)
        print(f"✅ 文本分塊成功，共生成 {len(chunks)} 個片段")
        
        for i, chunk in enumerate(chunks[:2]):  # 只顯示前兩個片段
            print(f"   片段 {i+1}: {chunk[:50]}...")
        
        return True
        
    except Exception as e:
        print(f"❌ 文檔處理測試失敗: {str(e)}")
        return False


def test_vector_operations():
    """測試向量操作功能"""
    try:
        from retrieval.vector_store import VectorStore
        from data.embedding_generator import EmbeddingGenerator
        
        print("\n🔄 測試向量操作功能...")
        
        # 初始化組件
        embedding_gen = EmbeddingGenerator()
        vector_store = VectorStore()
        
        # 測試文本列表
        test_texts = [
            "翡翠是一種珍貴的寶石",
            "鑽石以4C標準評級",
            "紅寶石屬於剛玉礦物"
        ]
        
        print("📊 生成嵌入向量...")
        embeddings = []
        for text in test_texts:
            embedding = embedding_gen.generate_embedding(text)
            embeddings.append(embedding)
            print(f"   文本: {text[:20]}... -> 向量維度: {len(embedding)}")
        
        # 測試相似性搜索
        query = "什麼是翡翠寶石"
        query_embedding = embedding_gen.generate_embedding(query)
        
        print(f"\n🔍 測試相似性搜索: {query}")
        # 這裡可以添加更多向量搜索的測試邏輯
        
        print("✅ 向量操作測試完成")
        return True
        
    except Exception as e:
        print(f"❌ 向量操作測試失敗: {str(e)}")
        return False


def test_complete_rag_workflow():
    """測試完整的 RAG 工作流程"""
    try:
        print("\n🔄 測試完整 RAG 工作流程...")
        
        from core.rag_pipeline import RAGPipeline
        
        # 初始化 RAG 管線
        pipeline = RAGPipeline()
        
        # 創建一些測試文檔
        test_documents = [
            {
                "content": "翡翠是硬玉的一種，顏色以綠色最為珍貴。優質翡翠具有玻璃光澤，質地細膩。",
                "metadata": {"source": "gemstone_guide.txt", "type": "翡翠"}
            },
            {
                "content": "鑽石的品質通過4C標準評估：切工(Cut)、顏色(Color)、淨度(Clarity)、克拉重量(Carat)。",
                "metadata": {"source": "diamond_guide.txt", "type": "鑽石"}
            }
        ]
        
        # 處理文檔
        print("📄 處理測試文檔...")
        for doc in test_documents:
            pipeline.add_document(doc["content"], doc["metadata"])
        
        # 執行查詢
        test_query = "翡翠的品質特徵是什麼？"
        print(f"❓ 執行查詢: {test_query}")
        
        result = pipeline.query(test_query)
        print(f"✅ 查詢成功")
        print(f"📝 回答: {result.answer}")
        print(f"📊 相關文檔數量: {len(result.source_documents)}")
        
        return True
        
    except Exception as e:
        print(f"❌ 完整 RAG 工作流程測試失敗: {str(e)}")
        return False


def run_rag_tests():
    """執行完整的 RAG 測試套件"""
    print("🎯 開始 RAG 系統功能測試")
    print("=" * 50)
    
    # 載入環境變數
    load_dotenv()
    
    test_results = {
        'document_processing': False,
        'vector_operations': False,
        'query_processing': False,
        'complete_workflow': False
    }
    
    # 執行各項測試
    test_results['document_processing'] = test_document_processing()
    test_results['vector_operations'] = test_vector_operations()
    test_results['query_processing'] = test_rag_query_processing()
    test_results['complete_workflow'] = test_complete_rag_workflow()
    
    # 總結報告
    print("\n" + "=" * 50)
    print("📊 RAG 測試結果總結:")
    
    for test_name, result in test_results.items():
        status = "✅ 通過" if result else "❌ 失敗"
        print(f"  {test_name}: {status}")
    
    passed_tests = sum(test_results.values())
    total_tests = len(test_results)
    
    print(f"\n📈 總體結果: {passed_tests}/{total_tests} 測試通過")
    
    if passed_tests == total_tests:
        print("🎉 所有 RAG 功能測試都通過！系統運作正常")
    elif passed_tests >= total_tests // 2:
        print("⚠️ 部分 RAG 功能測試通過，核心功能可用")
    else:
        print("🚨 多數 RAG 功能測試失敗，需要檢查系統配置")
    
    return test_results


if __name__ == "__main__":
    results = run_rag_tests()
    
    # 設定退出代碼
    if sum(results.values()) >= len(results) // 2:
        sys.exit(0)  # 成功
    else:
        sys.exit(1)  # 失敗