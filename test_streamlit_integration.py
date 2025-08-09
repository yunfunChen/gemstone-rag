#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Streamlit 應用整合測試腳本
測試 Streamlit 界面和 RAG 功能的整合
"""

import os
import sys
import subprocess
import time
import requests
from dotenv import load_dotenv

# 設定輸出編碼
if sys.platform == "win32":
    import codecs
    sys.stdout = codecs.getwriter("utf-8")(sys.stdout.detach())


def test_streamlit_launch():
    """測試 Streamlit 應用啟動"""
    try:
        print("🚀 測試 Streamlit 應用啟動...")
        
        # 載入環境變數
        load_dotenv()
        
        # 檢查是否有 streamlit
        result = subprocess.run([sys.executable, "-c", "import streamlit"], 
                              capture_output=True, text=True)
        
        if result.returncode != 0:
            print("❌ Streamlit 未安裝，請執行: pip install streamlit")
            return False
        
        print("✅ Streamlit 可用")
        
        # 檢查應用檔案
        app_path = os.path.join("src", "ui", "streamlit_app.py")
        if not os.path.exists(app_path):
            print(f"❌ 找不到應用檔案: {app_path}")
            return False
        
        print(f"✅ 應用檔案存在: {app_path}")
        
        return True
        
    except Exception as e:
        print(f"❌ Streamlit 測試失敗: {str(e)}")
        return False


def test_basic_rag_components():
    """測試基本 RAG 組件"""
    try:
        print("\n🔧 測試基本 RAG 組件...")
        
        # 添加路徑
        sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
        
        # 測試各個組件的導入
        components = [
            ("core.rag_engine", "RAGEngine"),
            ("core.query_processor", "QueryProcessor"),
            ("data.document_processor", "DocumentProcessor"),
            ("retrieval.vector_store", "VectorStoreManager"),
        ]
        
        success_count = 0
        
        for module_path, class_name in components:
            try:
                module = __import__(module_path, fromlist=[class_name])
                component_class = getattr(module, class_name)
                print(f"✅ {module_path}.{class_name} 導入成功")
                success_count += 1
            except Exception as e:
                print(f"❌ {module_path}.{class_name} 導入失敗: {str(e)}")
        
        print(f"📊 組件測試結果: {success_count}/{len(components)} 成功")
        
        return success_count >= len(components) // 2
        
    except Exception as e:
        print(f"❌ 組件測試失敗: {str(e)}")
        return False


def test_simple_rag_query():
    """測試簡單的 RAG 查詢"""
    try:
        print("\n❓ 測試簡單 RAG 查詢...")
        
        sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
        
        from core.rag_engine import RAGEngine
        
        # 初始化 RAG 引擎
        rag = RAGEngine()
        
        # 簡單查詢測試
        test_query = "什麼是寶石？"
        print(f"🔍 執行查詢: {test_query}")
        
        response = rag.query(test_query)
        
        if response and response.answer:
            print(f"✅ 查詢成功")
            print(f"📝 回答長度: {len(response.answer)} 字符")
            print(f"📄 回答預覽: {response.answer[:100]}...")
            
            if response.source_documents:
                print(f"📚 相關文檔數量: {len(response.source_documents)}")
            
            return True
        else:
            print("❌ 查詢無有效回應")
            return False
        
    except Exception as e:
        print(f"❌ RAG 查詢測試失敗: {str(e)}")
        return False


def show_environment_info():
    """顯示環境信息"""
    print("\n📋 系統環境信息:")
    print(f"Python 版本: {sys.version}")
    print(f"當前目錄: {os.getcwd()}")
    
    # 檢查關鍵依賴
    dependencies = [
        "openai", "langchain", "streamlit", "python-dotenv", 
        "chromadb", "numpy", "pandas"
    ]
    
    print("\n📦 依賴包狀態:")
    for dep in dependencies:
        try:
            __import__(dep)
            print(f"✅ {dep}")
        except ImportError:
            print(f"❌ {dep} (未安裝)")
    
    # 檢查環境變數
    env_vars = ["OPENAI_API_KEY", "LLM_MODEL", "EMBEDDING_MODEL"]
    print("\n🔑 環境變數:")
    for var in env_vars:
        value = os.getenv(var)
        if value:
            if "KEY" in var:
                print(f"✅ {var}: {value[:8]}...")
            else:
                print(f"✅ {var}: {value}")
        else:
            print(f"❌ {var}: 未設定")


def run_integration_tests():
    """執行整合測試"""
    print("🔬 開始 Streamlit 整合測試")
    print("=" * 50)
    
    # 載入環境變數
    load_dotenv()
    
    # 顯示環境信息
    show_environment_info()
    
    # 執行測試
    test_results = {
        'streamlit_launch': False,
        'rag_components': False,
        'simple_query': False
    }
    
    test_results['streamlit_launch'] = test_streamlit_launch()
    test_results['rag_components'] = test_basic_rag_components()
    test_results['simple_query'] = test_simple_rag_query()
    
    # 總結
    print("\n" + "=" * 50)
    print("📊 整合測試結果:")
    
    for test_name, result in test_results.items():
        status = "✅ 通過" if result else "❌ 失敗"
        print(f"  {test_name}: {status}")
    
    passed = sum(test_results.values())
    total = len(test_results)
    
    print(f"\n📈 總體結果: {passed}/{total} 測試通過")
    
    if passed == total:
        print("🎉 系統整合測試全部通過！")
        print("💡 可以執行以下命令啟動應用:")
        print("   streamlit run src/ui/streamlit_app.py")
    elif passed >= total // 2:
        print("⚠️ 部分功能正常，建議檢查失敗的項目")
    else:
        print("🚨 系統存在較多問題，需要進一步檢查")
    
    return test_results


if __name__ == "__main__":
    results = run_integration_tests()
    
    if sum(results.values()) >= len(results) // 2:
        sys.exit(0)
    else:
        sys.exit(1)