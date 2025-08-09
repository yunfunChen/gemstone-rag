#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OpenAI API 連接測試腳本
測試 OpenAI API 的各種功能，包括文本生成和嵌入向量生成
"""

import os
import sys
from typing import Dict, Any
from dotenv import load_dotenv

# 設定輸出編碼
if sys.platform == "win32":
    import codecs
    sys.stdout = codecs.getwriter("utf-8")(sys.stdout.detach())


def load_environment():
    """載入環境變數"""
    load_dotenv()
    
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        print("❌ 錯誤: 找不到 OPENAI_API_KEY 環境變數")
        print("請檢查 .env 檔案是否正確設定")
        return False
    
    print(f"✅ 成功載入 OpenAI API 金鑰 (前8位字符: {api_key[:8]}...)")
    return True


def test_openai_basic_connection():
    """測試基本的 OpenAI API 連接"""
    try:
        import openai
        
        # 設定 API 金鑰
        openai.api_key = os.getenv('OPENAI_API_KEY')
        
        print("\n🔄 測試 OpenAI API 基本連接...")
        
        # 測試簡單的文本生成
        response = openai.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": "你是一個寶石專家助手。"},
                {"role": "user", "content": "什麼是翡翠？請簡短回答。"}
            ],
            max_tokens=100,
            temperature=0.1
        )
        
        answer = response.choices[0].message.content
        print(f"✅ OpenAI 文本生成測試成功")
        print(f"📝 回答: {answer}")
        
        return True
        
    except ImportError:
        print("❌ 錯誤: 找不到 openai 套件")
        print("請執行: pip install openai")
        return False
    
    except Exception as e:
        print(f"❌ OpenAI API 連接失敗: {str(e)}")
        return False


def test_openai_embeddings():
    """測試 OpenAI 嵌入向量 API"""
    try:
        import openai
        
        print("\n🔄 測試 OpenAI 嵌入向量 API...")
        
        # 測試嵌入向量生成
        response = openai.embeddings.create(
            model="text-embedding-ada-002",
            input="翡翠是一種珍貴的寶石"
        )
        
        embedding = response.data[0].embedding
        print(f"✅ 嵌入向量生成成功")
        print(f"📊 向量維度: {len(embedding)}")
        print(f"📊 向量前5個值: {embedding[:5]}")
        
        return True
        
    except Exception as e:
        print(f"❌ 嵌入向量生成失敗: {str(e)}")
        return False


def test_system_integration():
    """測試與現有系統的整合"""
    try:
        print("\n🔄 測試系統整合...")
        
        # 嘗試導入系統模組
        sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
        
        try:
            from core.rag_engine import RAGEngine
            print("✅ RAG引擎模組導入成功")
            
            # 嘗試初始化 RAG 引擎
            rag = RAGEngine()
            print("✅ RAG引擎初始化成功")
            
            return True
            
        except ImportError as e:
            print(f"⚠️ 系統模組導入失敗: {str(e)}")
            print("這可能是正常的，如果還未完全配置系統")
            return False
            
    except Exception as e:
        print(f"❌ 系統整合測試失敗: {str(e)}")
        return False


def run_comprehensive_test():
    """執行完整的測試套件"""
    print("🚀 開始 OpenAI API 串接測試")
    print("=" * 50)
    
    test_results = {
        'environment': False,
        'basic_connection': False,
        'embeddings': False,
        'system_integration': False
    }
    
    # 1. 環境變數測試
    test_results['environment'] = load_environment()
    
    if not test_results['environment']:
        print("\n❌ 環境設定失敗，無法繼續測試")
        return test_results
    
    # 2. 基本連接測試
    test_results['basic_connection'] = test_openai_basic_connection()
    
    # 3. 嵌入向量測試
    test_results['embeddings'] = test_openai_embeddings()
    
    # 4. 系統整合測試
    test_results['system_integration'] = test_system_integration()
    
    # 總結報告
    print("\n" + "=" * 50)
    print("📊 測試結果總結:")
    
    for test_name, result in test_results.items():
        status = "✅ 通過" if result else "❌ 失敗"
        print(f"  {test_name}: {status}")
    
    passed_tests = sum(test_results.values())
    total_tests = len(test_results)
    
    print(f"\n📈 總體結果: {passed_tests}/{total_tests} 測試通過")
    
    if passed_tests == total_tests:
        print("🎉 所有測試都通過！OpenAI API 串接正常運作")
    elif passed_tests >= 2:
        print("⚠️ 部分測試通過，基本功能可用")
    else:
        print("🚨 多數測試失敗，需要檢查配置")
    
    return test_results


if __name__ == "__main__":
    results = run_comprehensive_test()
    
    # 設定退出代碼
    if sum(results.values()) >= 2:
        sys.exit(0)  # 成功
    else:
        sys.exit(1)  # 失敗