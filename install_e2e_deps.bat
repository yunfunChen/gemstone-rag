@echo off
REM 安裝端到端測試依賴項

echo ====================================
echo 安裝端到端測試依賴項
echo ====================================

echo 檢查Python環境...
python --version
if %ERRORLEVEL% neq 0 (
    echo 錯誤：未找到Python
    pause
    exit /b 1
)

echo.
echo 安裝基本依賴項...
pip install psutil>=5.9.0

if %ERRORLEVEL% equ 0 (
    echo.
    echo ✅ psutil 安裝成功
) else (
    echo.
    echo ⚠️ psutil 安裝失敗，測試將使用模擬模式
)

echo.
echo 檢查其他依賴項...
pip install numpy pytest pandas

echo.
echo ====================================
echo 依賴項安裝完成
echo ====================================
echo.
echo 現在可以執行端到端測試:
echo   run_e2e_tests.bat
echo   或
echo   python run_e2e_tests.py
echo.
pause