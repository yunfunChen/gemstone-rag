#!/usr/bin/env python3
"""
GemStone RAG - 自動安裝和啟動腳本
自動檢查依賴、安裝Streamlit並啟動Web界面
"""

import sys
import subprocess
import os
from pathlib import Path


def check_and_install_streamlit():
    """檢查並安裝Streamlit"""
    print("🔍 檢查Streamlit安裝狀態...")
    
    try:
        import streamlit
        print("✅ Streamlit 已安裝")
        return True
    except ImportError:
        print("⚠️  Streamlit 未安裝，正在安裝...")
        
        try:
            # 安裝Streamlit
            subprocess.check_call([sys.executable, "-m", "pip", "install", "streamlit"])
            print("✅ Streamlit 安裝成功")
            return True
        except subprocess.CalledProcessError as e:
            print(f"❌ Streamlit 安裝失敗: {e}")
            return False


def check_dependencies():
    """檢查其他必要依賴"""
    print("🔍 檢查系統依賴...")
    
    required_packages = [
        'langchain',
        'chromadb', 
        'openai',
        'python-dotenv',
        'pyyaml'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print(f"⚠️  缺少依賴: {', '.join(missing_packages)}")
        print("💡 請運行: pip install -r requirements.txt")
        return False
    
    print("✅ 所有依賴已安裝")
    return True


def test_rag_system():
    """快速測試RAG系統"""
    print("🧪 測試RAG系統...")
    
    try:
        sys.path.append(str(Path(__file__).parent))
        from src.core.rag_engine import RAGEngine
        from src.core.config_loader import ConfigLoader
        
        # 簡單配置測試
        config = {
            'llm': {'provider': 'mock'},
            'embeddings': {'provider': 'mock'},
            'vector_store': {'persist_directory': ':memory:', 'collection_name': 'test'}
        }
        
        rag_engine = RAGEngine(config=config)
        stats = rag_engine.get_stats()
        
        if stats['status'] in ['active', 'partial']:
            print(f"✅ RAG系統測試通過 (狀態: {stats['status']})")
            return True
        else:
            print(f"⚠️  RAG系統狀態異常: {stats['status']}")
            return False
            
    except Exception as e:
        print(f"❌ RAG系統測試失敗: {e}")
        return False


def launch_streamlit():
    """啟動Streamlit應用"""
    print("🚀 啟動 GemStone Expert Web 界面...")
    
    streamlit_app_path = Path(__file__).parent / "src" / "ui" / "streamlit_app.py"
    
    if not streamlit_app_path.exists():
        print(f"❌ 找不到Streamlit應用: {streamlit_app_path}")
        return False
    
    try:
        # 設置環境變數
        env = os.environ.copy()
        env['PYTHONPATH'] = str(Path(__file__).parent)
        
        # 啟動Streamlit
        cmd = [sys.executable, "-m", "streamlit", "run", str(streamlit_app_path)]
        print(f"💻 執行命令: {' '.join(cmd)}")
        print("🌐 Web界面將在瀏覽器中自動打開...")
        print("📝 如果未自動打開，請訪問: http://localhost:8501")
        
        subprocess.run(cmd, env=env)
        return True
        
    except KeyboardInterrupt:
        print("\\n👋 用戶中斷，關閉Web界面")
        return True
    except Exception as e:
        print(f"❌ 啟動Streamlit失敗: {e}")
        return False


def show_usage_options():
    """顯示使用選項"""
    print("\\n" + "="*60)
    print("💎 GemStone Expert - 使用選項")
    print("="*60)
    print("1️⃣  Web界面 (推薦): 運行此腳本啟動Streamlit")
    print("2️⃣  命令行聊天: python gemstone_chat_demo.py")
    print("3️⃣  快速測試: python quick_test.py")
    print("="*60)


def main():
    """主函數"""
    print("[WELCOME] 歡迎使用 GemStone Expert 設置嚮導")
    print("="*50)
    
    # 步驟1：檢查依賴
    if not check_dependencies():
        print("\\n❌ 依賴檢查失敗，請先安裝必要套件")
        show_usage_options()
        return
    
    # 步驟2：測試RAG系統
    if not test_rag_system():
        print("\\n❌ RAG系統測試失敗")
        show_usage_options()
        return
    
    # 步驟3：檢查並安裝Streamlit
    if not check_and_install_streamlit():
        print("\\n❌ Streamlit安裝失敗")
        print("💡 您仍可使用命令行版本:")
        print("   python gemstone_chat_demo.py")
        return
    
    # 步驟4：啟動Web界面
    print("\\n✅ 所有檢查通過，準備啟動Web界面...")
    print("💡 提示：")
    print("   • 可以直接提問寶石相關問題")
    print("   • 系統已預載基本寶石知識")  
    print("   • 可上傳文檔獲得更精準答案")
    print("   • 按 Ctrl+C 停止服務")
    
    input("\\n按 Enter 繼續啟動...")
    
    if not launch_streamlit():
        print("\\n❌ Web界面啟動失敗")
        print("💡 請嘗試命令行版本:")
        print("   python gemstone_chat_demo.py")


if __name__ == "__main__":
    main()