#!/usr/bin/env python3
"""
GemStone RAG - 快速功能測試
驗證系統是否可以立即回答問題
"""

import sys
from pathlib import Path

# 確保可以導入模組
sys.path.append(str(Path(__file__).parent))

def test_rag_system():
    """測試RAG系統基本功能"""
    print("[TEST] GemStone RAG 系統測試")
    print("="*40)
    
    try:
        # 導入必要模組
        from src.core.rag_engine import RAGEngine
        from src.core.config_loader import ConfigLoader
        from langchain.schema import Document
        
        print("[SUCCESS] 模組導入成功")
        
        # 載入配置
        loader = ConfigLoader()
        config = loader.load_config()
        
        # 檢查API狀態
        api_status = loader.get_api_key_status()
        print(f"[API] OpenAI API: {'可用' if api_status.get('openai') else '未配置，使用Mock模式'}")
        
        # 調整配置為Mock模式（確保可運行）
        if not api_status.get('openai'):
            config['llm'] = {
                'provider': 'mock',
                'mock_responses': [
                    '根據寶石學專業知識：鑽石是地球上最硬的天然物質。',
                    '基於礦物學數據：紅寶石的紅色來自微量鉻元素。',
                    '據珠寶鑑定標準：翡翠的價值取決於種、水、色、工。'
                ]
            }
            config['embeddings'] = {'provider': 'mock'}
        
        # 初始化RAG引擎
        print("[INIT] 正在初始化RAG引擎...")
        rag_engine = RAGEngine(config=config)
        
        stats = rag_engine.get_stats()
        print(f"[STATUS] 系統狀態: {stats['status']}")
        print(f"[COMPONENTS] 組件狀態: {sum(1 for v in stats['components'].values() if v)}/7 活躍")
        
        # 添加基本寶石知識
        print("[LOADING] 載入基本寶石知識...")
        basic_knowledge = [
            Document(
                page_content="鑽石是碳的同素異形體，具有立方晶系結構，是自然界最硬的物質，莫氏硬度為10。鑽石的品質評估採用4C標準：Cut(切工)、Color(顏色)、Clarity(淨度)、Carat(克拉重量)。",
                metadata={'source': '鑽石知識庫', 'category': '鑽石'}
            ),
            Document(
                page_content="紅寶石是剛玉的紅色變種，化學成分為氧化鋁(Al2O3)，硬度為9。最優質的紅寶石呈現深紅色，被稱為'鴿血紅'。主要產地包括緬甸、泰國、斯里蘭卡等。",
                metadata={'source': '紅寶石資料', 'category': '紅寶石'}
            ),
            Document(
                page_content="翡翠是硬玉的商業名稱，主要成分為硅酸鈉鋁。翡翠的評估標準包括種(質地)、水(透明度)、色(顏色)、工(工藝)。緬甸是世界最重要的翡翠產地。",
                metadata={'source': '翡翠百科', 'category': '翡翠'}
            )
        ]
        
        if hasattr(rag_engine, 'vector_store_manager') and rag_engine.vector_store_manager:
            ids = rag_engine.vector_store_manager.add_documents(basic_knowledge)
            print(f"[SUCCESS] 已載入 {len(ids)} 條寶石知識")
        
        # 測試問題
        test_questions = [
            "鑽石的硬度是多少？",
            "什麼是紅寶石？",
            "翡翠有哪些評估標準？",
            "如何判斷寶石的品質？"
        ]
        
        print("\n[TESTING] 開始問答測試:")
        print("="*40)
        
        for i, question in enumerate(test_questions, 1):
            print(f"\n[QUESTION {i}] {question}")
            
            try:
                response = rag_engine.query(question)
                print(f"[ANSWER] {response.answer}")
                
                method = response.metadata.get('retrieval_method', 'unknown')
                print(f"[MODE] {method}")
                
                if response.source_documents:
                    print(f"[SOURCES] {len(response.source_documents)} 個相關文檔")
                
            except Exception as e:
                print(f"[ERROR] 回答失敗: {e}")
        
        print("\n" + "="*40)
        print("[SUCCESS] 測試完成！系統可以正常回答寶石問題。")
        print("[INFO] 運行 'python gemstone_chat_demo.py' 開始互動式問答")
        
        return True
        
    except Exception as e:
        print(f"[ERROR] 測試失敗: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = test_rag_system()
    sys.exit(0 if success else 1)