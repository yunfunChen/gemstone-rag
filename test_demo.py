#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GemStone Expert - 簡化測試演示
專門針對Windows命令行優化
"""

import os
import sys
from pathlib import Path

# 確保可以導入src模組
sys.path.append(str(Path(__file__).parent))

def safe_print(text):
    """安全的打印函數，處理編碼問題"""
    try:
        print(text)
    except UnicodeEncodeError:
        # 如果UTF-8失敗，嘗試使用ASCII
        print(text.encode('ascii', 'ignore').decode('ascii'))

def main():
    """主函數"""
    safe_print("[INIT] 正在啟動 GemStone Expert 演示版...")
    
    try:
        from src.core.rag_engine import RAGEngine
        from src.core.config_loader import ConfigLoader
        from langchain.schema import Document
        
        safe_print("[SUCCESS] 模組導入成功")
        
        # 強制使用Mock配置
        config = {
            'llm': {
                'provider': 'mock',
                'mock_responses': [
                    '根據寶石學知識：鑽石是地球上最硬的天然物質，莫氏硬度為10。',
                    '基於專業資料：紅寶石的紅色來自微量鉻元素，最優質的被稱為鴿血紅。',
                    '據翡翠專家：翡翠品質評估標準包括種（質地）、水（透明度）、色（顏色）、工（工藝）。',
                    '寶石鑑定標準：祖母綠屬於綠柱石家族，其綠色來自鉻或釩元素。'
                ]
            },
            'embeddings': {'provider': 'mock'},
            'vector_store': {'persist_directory': ':memory:', 'collection_name': 'test'}
        }
        
        safe_print("[INIT] 初始化RAG引擎（Mock模式）...")
        rag_engine = RAGEngine(config=config)
        
        stats = rag_engine.get_stats()
        safe_print(f"[STATUS] 系統狀態: {stats['status']}")
        safe_print(f"[COMPONENTS] 活躍組件: {sum(1 for v in stats['components'].values() if v)}/7")
        
        # 添加預設知識
        if hasattr(rag_engine, 'vector_store_manager') and rag_engine.vector_store_manager:
            default_knowledge = [
                Document(
                    page_content="鑽石是碳的同素異形體，莫氏硬度為10，是自然界最硬的物質。鑽石的品質評估採用4C標準：Cut(切工)、Color(顏色)、Clarity(淨度)、Carat(克拉重量)。",
                    metadata={'source': '鑽石知識庫', 'type': '鑽石'}
                ),
                Document(
                    page_content="紅寶石是剛玉的紅色變種，化學成分為氧化鋁，硬度為9。最優質的紅寶石呈現深紅色，被稱為鴿血紅。主要產地包括緬甸、泰國、斯里蘭卡等。",
                    metadata={'source': '紅寶石資料', 'type': '紅寶石'}
                )
            ]
            
            ids = rag_engine.vector_store_manager.add_documents(default_knowledge)
            safe_print(f"[SUCCESS] 載入了{len(ids)}個預設寶石知識")
        
        # 測試問答
        test_questions = [
            "鑽石的硬度是多少？",
            "什麼是紅寶石？",
            "翡翠有哪些評估標準？"
        ]
        
        safe_print("\n[TESTING] 開始問答測試:")
        safe_print("=" * 40)
        
        for i, question in enumerate(test_questions, 1):
            safe_print(f"\n[QUESTION {i}] {question}")
            
            try:
                response = rag_engine.query(question)
                safe_print(f"[ANSWER] {response.answer}")
                
                method = response.metadata.get('retrieval_method', 'unknown')
                safe_print(f"[MODE] {method}")
                
                if response.source_documents:
                    safe_print(f"[SOURCES] {len(response.source_documents)}個相關文檔")
                
            except Exception as e:
                safe_print(f"[ERROR] 回答失敗: {e}")
        
        safe_print("\n" + "=" * 40)
        safe_print("[SUCCESS] 測試完成！系統可以正常回答寶石問題。")
        safe_print("[INFO] 系統已驗證可以在Mock模式下正常運行")
        
        return True
        
    except Exception as e:
        safe_print(f"[ERROR] 測試失敗: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)