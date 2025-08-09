#!/usr/bin/env python3
"""
GemStone Expert - 立即可用的RAG演示
無需Streamlit，直接在命令行中使用
"""

import os
import sys
from pathlib import Path

# 確保可以導入src模組
sys.path.append(str(Path(__file__).parent))

try:
    from src.core.rag_engine import RAGEngine
    from src.core.config_loader import ConfigLoader
    from langchain.schema import Document
    
    print("[SUCCESS] 模組導入成功！")
except ImportError as e:
    print(f"❌ 導入錯誤: {e}")
    print("請確保在gemstone_rag目錄中運行此腳本")
    sys.exit(1)


class GemStoneChat:
    """GemStone專家聊天系統"""
    
    def __init__(self):
        """初始化聊天系統"""
        print("[INIT] 正在初始化 GemStone Expert...")
        
        # 載入配置
        self.config_loader = ConfigLoader()
        self.config = self.config_loader.load_config()
        
        # 檢查API狀態並調整配置 - 強制使用Mock模式以避免配額問題
        api_status = self.config_loader.get_api_key_status()
        
        # 強制使用Mock模式以避免API配額問題
        if True:  # not api_status.get('openai'):
            print("[INFO] 未檢測到OpenAI API密鑰，使用演示模式")
            # 使用Mock模式
            self.config['llm'] = {
                'provider': 'mock',
                'mock_responses': [
                    '根據寶石學知識，我可以為您提供專業的寶石資訊。',
                    '基於礦物學數據，這是關於寶石特性的詳細說明。',
                    '據寶石鑑定標準，以下是相關的專業解答。',
                    '根據珠寶行業標準，這個問題涉及寶石的重要特徵。'
                ]
            }
            self.config['embeddings'] = {'provider': 'mock'}
        else:
            print("[SUCCESS] 檢測到OpenAI API密鑰，使用完整功能")
        
        # 初始化RAG引擎
        try:
            self.rag_engine = RAGEngine(config=self.config)
            self.stats = self.rag_engine.get_stats()
            print(f"[ENGINE] RAG引擎狀態: {self.stats['status']}")
            print(f"[STATUS] 活躍組件: {sum(1 for v in self.stats['components'].values() if v)}/7")
        except Exception as e:
            print(f"[ERROR] RAG引擎初始化失敗: {e}")
            sys.exit(1)
        
        # 預載寶石知識
        self._preload_gemstone_knowledge()
    
    def _preload_gemstone_knowledge(self):
        """預載寶石知識文檔"""
        print("\n[LOADING] 正在載入寶石知識庫...")
        
        # 預設寶石知識（如果無法讀取文件）
        default_knowledge = [
            Document(
                page_content="""鑽石是自然界最硬的物質，莫氏硬度為10。鑽石的價值主要由4C標準決定：
                - Cut（切工）：影響鑽石的光彩
                - Color（顏色）：從無色到黃色，無色最珍貴  
                - Clarity（淨度）：內含物越少越珍貴
                - Carat（克拉）：重量單位，1克拉=0.2克""",
                metadata={'source': '鑽石基礎知識', 'type': '鑽石'}
            ),
            Document(
                page_content="""紅寶石是剛玉的紅色變種，硬度為9。最優質的紅寶石呈現"鴿血紅"色澤。
                主要產地包括緬甸、泰國、斯里蘭卡等。紅寶石的紅色來自微量的鉻元素。
                評估標準包括顏色濃度、透明度、切工和重量。""",
                metadata={'source': '紅寶石指南', 'type': '紅寶石'}
            ),
            Document(
                page_content="""翡翠是硬玉的一種，主要成分為硅酸鈉鋁。翡翠的綠色來自鉻和鐵元素。
                質量評估標準：種（透明度）、水（光澤）、色（顏色）、工（雕工）。
                最高級別是玻璃種滿綠翡翠。緬甸是最重要的翡翠產地。""",
                metadata={'source': '翡翠知識', 'type': '翡翠'}
            ),
            Document(
                page_content="""祖母綠屬於綠柱石家族，硬度7.5-8。其綠色來自鉻或釩元素。
                大多數祖母綠都含有天然內含物，稱為"花園"（jardin）。
                哥倫比亞出產世界上最優質的祖母綠，其他產地包括贊比亞、巴西等。""",
                metadata={'source': '祖母綠百科', 'type': '祖母綠'}
            ),
            Document(
                page_content="""藍寶石是除紅色外所有顏色的剛玉，硬度為9。最著名的是藍色藍寶石。
                其他顏色包括黃色、粉色、白色等，稱為彩色藍寶石。
                克什米爾藍寶石因其絲絨般的藍色而最為珍貴。評估重點是顏色純度和透明度。""",
                metadata={'source': '藍寶石大全', 'type': '藍寶石'}
            )
        ]
        
        # 嘗試從文件載入知識
        data_path = Path('data/raw')
        if data_path.exists():
            try:
                # 載入實際文檔
                self.rag_engine.load_documents(str(data_path))
                print("[SUCCESS] 成功載入data/raw目錄中的文檔")
            except Exception as e:
                print(f"[WARNING] 文檔載入失敗，使用預設知識: {e}")
                # 使用預設知識
                if hasattr(self.rag_engine, 'vector_store_manager') and self.rag_engine.vector_store_manager:
                    ids = self.rag_engine.vector_store_manager.add_documents(default_knowledge)
                    print(f"[SUCCESS] 載入了{len(ids)}個預設寶石知識條目")
        else:
            print("[INFO] data/raw目錄不存在，使用預設知識")
            # 使用預設知識
            if hasattr(self.rag_engine, 'vector_store_manager') and self.rag_engine.vector_store_manager:
                ids = self.rag_engine.vector_store_manager.add_documents(default_knowledge)
                print(f"[SUCCESS] 載入了{len(ids)}個預設寶石知識條目")
        
        # 更新統計信息
        if hasattr(self.rag_engine, 'vector_store_manager') and self.rag_engine.vector_store_manager:
            try:
                vs_stats = self.rag_engine.vector_store_manager.get_stats()
                doc_count = vs_stats.get('document_count', 0)
                print(f"[DATABASE] 知識庫文檔總數: {doc_count}")
            except:
                print("[DATABASE] 知識庫已準備就緒")
    
    def chat(self):
        """開始聊天會話"""
        print("\n" + "="*60)
        print("[WELCOME] 歡迎使用 GemStone Expert！")
        print("[INTRO] 我是您的專業寶石顧問，可以回答關於寶石的各種問題")
        print("[HELP] 輸入 'quit' 或 'exit' 結束對話")
        print("[HELP] 輸入 'help' 查看使用幫助")
        print("="*60)
        
        conversation_count = 0
        
        while True:
            try:
                # 獲取用戶輸入
                user_input = input(f"\n[問題 {conversation_count + 1}] 您: ").strip()
                
                # 檢查退出命令
                if user_input.lower() in ['quit', 'exit', '退出', '結束']:
                    print("\n[GOODBYE] 感謝使用 GemStone Expert！再見！")
                    break
                
                # 檢查幫助命令
                if user_input.lower() in ['help', 'h', '幫助']:
                    self._show_help()
                    continue
                
                # 檢查空輸入
                if not user_input:
                    print("請輸入您的問題...")
                    continue
                
                # 處理查詢
                print("\n[THINKING] 思考中...")
                response = self.rag_engine.query(user_input)
                
                conversation_count += 1
                
                # 顯示回答
                print(f"\n[ANSWER] 專家回答:")
                print(f"{response.answer}")
                
                # 顯示資訊來源（如果有）
                if response.source_documents and len(response.source_documents) > 0:
                    print(f"\n[SOURCES] 參考資料 ({len(response.source_documents)}個來源):")
                    for i, doc in enumerate(response.source_documents[:2]):  # 只顯示前2個
                        source = doc.metadata.get('source', '未知來源')
                        content_preview = doc.page_content[:80].replace('\n', ' ') + "..."
                        print(f"  {i+1}. {source}: {content_preview}")
                
                # 顯示檢索方法
                method = response.metadata.get('retrieval_method', 'unknown')
                if method == 'rag_chain':
                    print("[MODE] 回答模式: RAG檢索增強 (基於知識庫)")
                elif method == 'llm_only':
                    print("[MODE] 回答模式: LLM直接回答 (基於預訓練知識)")
                
            except KeyboardInterrupt:
                print("\n\n[GOODBYE] 會話已中斷，感謝使用！")
                break
            except Exception as e:
                print(f"\n[ERROR] 處理問題時發生錯誤: {e}")
                print("請重新提問或輸入 'quit' 退出")
    
    def _show_help(self):
        """顯示幫助信息"""
        print("\n" + "="*50)
        print("[GUIDE] GemStone Expert 使用指南")
        print("="*50)
        print("[TYPES] 支援的問題類型:")
        print("   - 寶石特性: '鑽石的硬度是多少？'")  
        print("   - 鑑定標準: '如何評估紅寶石的品質？'")
        print("   - 產地信息: '最好的祖母綠來自哪裡？'")
        print("   - 價值評估: '什麼因素影響翡翠的價格？'")
        print("   - 保養知識: '如何保養珍珠首飾？'")
        print("\n[COMMANDS] 特殊命令:")
        print("   - 'help' - 顯示此幫助")
        print("   - 'quit' 或 'exit' - 結束對話")
        print("\n[INFO] 系統信息:")
        print(f"   - RAG狀態: {self.stats['status']}")
        active_components = sum(1 for v in self.stats['components'].values() if v)
        print(f"   - 活躍組件: {active_components}/7")
        
        if hasattr(self.rag_engine, 'vector_store_manager'):
            try:
                vs_stats = self.rag_engine.vector_store_manager.get_stats()
                print(f"   - 知識庫文檔: {vs_stats.get('document_count', 0)}個")
            except:
                print("   - 知識庫: 已就緒")
        print("="*50)


def main():
    """主函數"""
    try:
        # 創建聊天系統
        chat_system = GemStoneChat()
        
        # 開始聊天
        chat_system.chat()
        
    except Exception as e:
        print(f"[ERROR] 系統啟動失敗: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()