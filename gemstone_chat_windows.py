#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GemStone Expert - Windows專用聊天演示
解決中文編碼問題的版本
"""

import os
import sys
from pathlib import Path

# 設置編碼
os.environ['PYTHONIOENCODING'] = 'utf-8'

# 確保可以導入src模組
sys.path.append(str(Path(__file__).parent))

def safe_print(text):
    """Windows安全的打印函數"""
    try:
        # 嘗試直接打印UTF-8
        print(text, flush=True)
    except UnicodeEncodeError:
        try:
            # 嘗試使用系統默認編碼
            print(text.encode(sys.stdout.encoding or 'gbk', errors='replace').decode(sys.stdout.encoding or 'gbk'), flush=True)
        except:
            # 最後退化為ASCII
            english_text = text.encode('ascii', 'ignore').decode('ascii')
            print(f"[INFO] {english_text}", flush=True)

class GemStoneChat:
    """GemStone專家聊天系統 - Windows版本"""
    
    def __init__(self):
        """初始化聊天系統"""
        safe_print("[INIT] Starting GemStone Expert...")
        
        # 載入配置
        from src.core.config_loader import ConfigLoader
        self.config_loader = ConfigLoader()
        self.config = self.config_loader.load_config()
        
        # 強制使用Mock模式
        safe_print("[INFO] Using demonstration mode")
        self.config['llm'] = {
            'provider': 'mock',
            'mock_responses': [
                'Based on gemological knowledge: Diamond is the hardest natural material on Earth.',
                'According to professional data: Ruby gets its red color from chromium.',
                'From jade experts: Jade quality is evaluated by texture, transparency, color, and craftsmanship.',
                'Gemstone standards: Emerald belongs to the beryl family.'
            ]
        }
        self.config['embeddings'] = {'provider': 'mock'}
        
        # 初始化RAG引擎
        try:
            from src.core.rag_engine import RAGEngine
            self.rag_engine = RAGEngine(config=self.config)
            self.stats = self.rag_engine.get_stats()
            safe_print(f"[ENGINE] RAG Status: {self.stats['status']}")
            safe_print(f"[STATUS] Active Components: {sum(1 for v in self.stats['components'].values() if v)}/7")
        except Exception as e:
            safe_print(f"[ERROR] RAG engine initialization failed: {e}")
            sys.exit(1)
        
        # 預載寶石知識
        self._preload_gemstone_knowledge()
    
    def _preload_gemstone_knowledge(self):
        """預載寶石知識文檔"""
        safe_print("\n[LOADING] Loading gemstone knowledge base...")
        
        # 使用英文預設知識避免編碼問題
        from langchain.schema import Document
        default_knowledge = [
            Document(
                page_content="Diamond is an allotrope of carbon with cubic crystal structure. It has a Mohs hardness of 10, making it the hardest natural substance. Diamond quality is evaluated using the 4C standard: Cut, Color, Clarity, and Carat weight.",
                metadata={'source': 'Diamond Knowledge', 'type': 'Diamond'}
            ),
            Document(
                page_content="Ruby is the red variety of corundum (Al2O3) with a hardness of 9. The finest quality rubies display a deep red color called 'pigeon blood red'. Major sources include Myanmar, Thailand, and Sri Lanka.",
                metadata={'source': 'Ruby Guide', 'type': 'Ruby'}
            ),
            Document(
                page_content="Jade is a term for jadeite, primarily composed of sodium aluminum silicate. Quality assessment includes texture, transparency, color, and craftsmanship. Myanmar is the most important source of jadeite.",
                metadata={'source': 'Jade Encyclopedia', 'type': 'Jade'}
            )
        ]
        
        # 添加到向量存儲
        if hasattr(self.rag_engine, 'vector_store_manager') and self.rag_engine.vector_store_manager:
            ids = self.rag_engine.vector_store_manager.add_documents(default_knowledge)
            safe_print(f"[SUCCESS] Loaded {len(ids)} gemstone knowledge entries")
        
        safe_print("[DATABASE] Knowledge base ready")
    
    def chat(self):
        """開始聊天會話"""
        safe_print("\n" + "=" * 60)
        safe_print("[WELCOME] Welcome to GemStone Expert!")
        safe_print("[INTRO] I am your professional gemstone consultant")
        safe_print("[HELP] Type 'quit' or 'exit' to end conversation")
        safe_print("[HELP] Type 'help' for usage guide")
        safe_print("=" * 60)
        
        conversation_count = 0
        
        while True:
            try:
                # 獲取用戶輸入
                user_input = input(f"\n[Question {conversation_count + 1}] You: ").strip()
                
                # 檢查退出命令
                if user_input.lower() in ['quit', 'exit', 'q']:
                    safe_print("\n[GOODBYE] Thank you for using GemStone Expert! Goodbye!")
                    break
                
                # 檢查幫助命令
                if user_input.lower() in ['help', 'h']:
                    self._show_help()
                    continue
                
                # 檢查空輸入
                if not user_input:
                    safe_print("Please enter your question...")
                    continue
                
                # 處理查詢
                safe_print("\n[THINKING] Processing...")
                response = self.rag_engine.query(user_input)
                
                conversation_count += 1
                
                # 顯示回答
                safe_print(f"\n[ANSWER] Expert Response:")
                safe_print(f"{response.answer}")
                
                # 顯示資訊來源
                if response.source_documents and len(response.source_documents) > 0:
                    safe_print(f"\n[SOURCES] References ({len(response.source_documents)} sources):")
                    for i, doc in enumerate(response.source_documents[:2]):
                        source = doc.metadata.get('source', 'Unknown Source')
                        content_preview = doc.page_content[:80].replace('\n', ' ') + "..."
                        safe_print(f"  {i+1}. {source}: {content_preview}")
                
                # 顯示檢索方法
                method = response.metadata.get('retrieval_method', 'unknown')
                if method == 'rag_chain':
                    safe_print("[MODE] Answer Mode: RAG Enhanced (Knowledge Base)")
                elif method == 'llm_only':
                    safe_print("[MODE] Answer Mode: LLM Direct (Pre-trained Knowledge)")
                
            except KeyboardInterrupt:
                safe_print("\n\n[GOODBYE] Session interrupted, thank you!")
                break
            except Exception as e:
                safe_print(f"\n[ERROR] Error processing question: {e}")
                safe_print("Please try again or type 'quit' to exit")
    
    def _show_help(self):
        """顯示幫助信息"""
        safe_print("\n" + "=" * 50)
        safe_print("[GUIDE] GemStone Expert Usage Guide")
        safe_print("=" * 50)
        safe_print("[TYPES] Supported question types:")
        safe_print("   - Gemstone properties: 'What is the hardness of diamond?'")
        safe_print("   - Identification standards: 'How to evaluate ruby quality?'")
        safe_print("   - Origin information: 'Where do the best emeralds come from?'")
        safe_print("   - Value assessment: 'What factors affect jade price?'")
        safe_print("\n[COMMANDS] Special commands:")
        safe_print("   - 'help' - Show this help")
        safe_print("   - 'quit' or 'exit' - End conversation")
        safe_print("\n[INFO] System information:")
        safe_print(f"   - RAG Status: {self.stats['status']}")
        active_components = sum(1 for v in self.stats['components'].values() if v)
        safe_print(f"   - Active Components: {active_components}/7")
        safe_print("=" * 50)

def main():
    """主函數"""
    try:
        # 創建聊天系統
        chat_system = GemStoneChat()
        
        # 開始聊天
        chat_system.chat()
        
    except Exception as e:
        safe_print(f"[ERROR] System startup failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()