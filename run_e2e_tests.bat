@chcp 65001 >nul
@echo off
:: 端到端測試執行批次檔案 - 支援 UTF-8 中文顯示

echo ====================================
echo 寶石RAG系統端到端測試執行器
echo ====================================

:: 檢查 Python 是否可用
python --version >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo 錯誤：未找到 Python，請確保已安裝並加入 PATH
    pause
    exit /b 1
)

:: 檢查測試需求檔案
if not exist "requirements_e2e.txt" (
    echo 警告：未找到端到端測試需求檔案
)

echo 檢查測試環境依賴項...
python -c "import psutil" 2>nul
if %ERRORLEVEL% neq 0 (
    echo 警告：缺少 psutil 套件，將使用模擬模式
    echo 建議執行: pip install psutil
)

:: 檢查是否在正確的目錄
if not exist "run_e2e_tests.py" (
    echo 錯誤：未找到 run_e2e_tests.py，請確認位置正確
    pause
    exit /b 1
)

echo 已偵測到 Python 環境，準備執行測試...
echo.

:: 測試選單
echo 請選擇測試模式：
echo 1. 完整測試（包含所有模組）
echo 2. 快速測試（跳過性能基準測試）
echo 3. 僅資料處理測試
echo 4. 僅 RAG 功能測試
echo 5. 僅性能基準測試
echo 6. 僅綜合測試
echo 7. 設置測試環境
echo.
set /p choice=請輸入選擇 (1-7): 

:: 執行對應測試
if "%choice%"=="1" (
    echo 執行完整測試...
    python run_e2e_tests.py
) else if "%choice%"=="2" (
    echo 執行快速測試...
    python run_e2e_tests.py --quick
) else if "%choice%"=="3" (
    echo 執行資料處理測試...
    python run_e2e_tests.py --modules data_processing
) else if "%choice%"=="4" (
    echo 執行 RAG 功能測試...
    python run_e2e_tests.py --modules rag_functionality
) else if "%choice%"=="5" (
    echo 執行性能基準測試...
    python run_e2e_tests.py --modules performance_benchmark
) else if "%choice%"=="6" (
    echo 執行綜合測試...
    python run_e2e_tests.py --modules comprehensive
) else if "%choice%"=="7" (
    echo 設置測試環境...
    python setup_e2e_tests.py
    pause
    exit /b 0
) else (
    echo 無效選擇，執行預設完整測試...
    python run_e2e_tests.py
)

:: 檢查執行結果
if %ERRORLEVEL% equ 0 (
    echo.
    echo ====================================
    echo 測試執行成功完成！
    echo ====================================
) else (
    echo.
    echo ====================================
    echo 測試執行失敗，請檢查錯誤訊息
    echo ====================================
)

echo.
echo 測試報告已保存在項目根目錄中。
echo 按任意鍵退出...
pause >nul
