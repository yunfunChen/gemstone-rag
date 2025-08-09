#!/usr/bin/env python3
"""
端到端測試環境設置腳本
檢查和安裝端到端測試所需的依賴項
"""

import sys
import subprocess
import importlib
from pathlib import Path


def check_python_version():
    """檢查Python版本"""
    print("檢查Python版本...")
    version = sys.version_info
    
    if version >= (3, 9):
        print(f"✅ Python {version.major}.{version.minor}.{version.micro} - 版本符合要求")
        return True
    else:
        print(f"❌ Python {version.major}.{version.minor}.{version.micro} - 需要Python 3.9+")
        return False


def check_package_installation(package_name, import_name=None):
    """檢查Python包是否已安裝"""
    if import_name is None:
        import_name = package_name
    
    try:
        importlib.import_module(import_name)
        print(f"✅ {package_name} - 已安裝")
        return True
    except ImportError:
        print(f"❌ {package_name} - 未安裝")
        return False


def install_package(package_name):
    """安裝Python包"""
    print(f"正在安裝 {package_name}...")
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", package_name], 
                      check=True, capture_output=True, text=True)
        print(f"✅ {package_name} 安裝成功")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {package_name} 安裝失敗: {e}")
        print(f"錯誤輸出: {e.stderr}")
        return False


def setup_test_data():
    """設置測試數據"""
    print("\n檢查測試數據...")
    
    project_root = Path(__file__).parent
    data_dir = project_root / "data" / "raw"
    
    # 創建數據目錄
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # 檢查測試數據文件
    test_files = {
        "diamond_4c_guide.txt": "鑽石4C標準指南\n\n鑽石的品質評估主要依據4C標準：切工、顏色、淨度、克拉重量。",
        "certification_guide.md": "# 證書解讀指南\n\n## GIA證書\nGIA是世界權威的寶石鑑定機構。",
        "jade_guide.html": "<html><body><h1>翡翠知識</h1><p>A貨翡翠是天然翡翠。</p></body></html>",
        "gemstone_faq.json": '''{
    "faq": [
        {
            "id": 1,
            "question": "什麼是鑽石的4C標準？",
            "answer": "鑽石的4C標準包括切工、顏色、淨度和克拉重量。",
            "category": "diamond",
            "difficulty": "basic"
        },
        {
            "id": 2, 
            "question": "紅寶石的硬度是多少？",
            "answer": "紅寶石的硬度為摩氏9級。",
            "category": "ruby",
            "difficulty": "intermediate"
        }
    ]
}'''
    }
    
    created_files = 0
    for filename, content in test_files.items():
        file_path = data_dir / filename
        
        if not file_path.exists():
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(content)
            print(f"✅ 創建測試文件: {filename}")
            created_files += 1
        else:
            print(f"✅ 測試文件已存在: {filename}")
    
    if created_files > 0:
        print(f"✅ 創建了 {created_files} 個測試數據文件")
    
    return True


def main():
    """主函數"""
    print("="*60)
    print("寶石RAG系統端到端測試環境設置")
    print("="*60)
    
    # 檢查Python版本
    if not check_python_version():
        print("\n❌ Python版本不符合要求，請升級到Python 3.9+")
        return False
    
    # 檢查必需的包
    print("\n檢查必需的Python包...")
    
    required_packages = [
        ("numpy", None),
        ("pytest", None), 
        ("psutil", None),
        ("pandas", None),
        ("pathlib", None),
        ("json", None),
        ("time", None),
        ("threading", None),
        ("concurrent.futures", "concurrent.futures"),
    ]
    
    missing_packages = []
    
    for package_name, import_name in required_packages:
        if not check_package_installation(package_name, import_name):
            if package_name not in ["pathlib", "json", "time", "threading", "concurrent.futures"]:
                missing_packages.append(package_name)
    
    # 安裝缺失的包
    if missing_packages:
        print(f"\n需要安裝的包: {', '.join(missing_packages)}")
        
        response = input("\n是否要自動安裝這些包? (y/N): ")
        if response.lower() == 'y':
            success_count = 0
            for package in missing_packages:
                if install_package(package):
                    success_count += 1
            
            if success_count == len(missing_packages):
                print(f"✅ 所有包安裝成功")
            else:
                print(f"⚠️ 部分包安裝失敗，請手動安裝")
        else:
            print("請手動安裝缺失的包:")
            print(f"pip install {' '.join(missing_packages)}")
    else:
        print("✅ 所有必需的包都已安裝")
    
    # 設置測試數據
    setup_test_data()
    
    # 檢查項目結構
    print("\n檢查項目結構...")
    
    project_root = Path(__file__).parent
    required_dirs = [
        "src",
        "tests", 
        "config",
        "data",
        "data/raw"
    ]
    
    for dir_name in required_dirs:
        dir_path = project_root / dir_name
        if dir_path.exists():
            print(f"✅ 目錄存在: {dir_name}")
        else:
            print(f"❌ 目錄缺失: {dir_name}")
            dir_path.mkdir(parents=True, exist_ok=True)
            print(f"✅ 已創建目錄: {dir_name}")
    
    # 檢查關鍵文件
    print("\n檢查關鍵文件...")
    
    key_files = [
        "run_e2e_tests.py",
        "tests/test_e2e_data_processing.py",
        "tests/test_e2e_rag_functionality.py", 
        "tests/test_e2e_performance_benchmark.py",
        "tests/test_e2e_comprehensive.py"
    ]
    
    all_files_exist = True
    for filename in key_files:
        file_path = project_root / filename
        if file_path.exists():
            print(f"✅ 檔案存在: {filename}")
        else:
            print(f"❌ 檔案缺失: {filename}")
            all_files_exist = False
    
    # 總結
    print("\n" + "="*60)
    print("設置總結")
    print("="*60)
    
    if all_files_exist and not missing_packages:
        print("🎉 環境設置完成！可以開始執行端到端測試。")
        print("\n快速開始:")
        print("  python run_e2e_tests.py --quick")
        print("  或")
        print("  run_e2e_tests.bat")
        return True
    else:
        print("⚠️ 環境設置未完全完成，請檢查以上錯誤信息。")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)