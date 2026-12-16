@echo off
chcp 65001 >nul
cd /d "%~dp0"
title TX Quant Cockpit 戰情室服務

echo ========================================================
echo   TX Quant Cockpit｜台指期籌碼與保證金風控戰情室
echo ========================================================
echo.

netstat -ano | findstr ":8501 " | findstr "LISTENING" >nul
if %errorlevel%==0 (
    echo [偵測] 8501 連接埠服務已在執行中，直接為您開啟瀏覽器...
    start "" http://localhost:8501
    timeout /t 2 >nul
    exit /b 0
)

echo [啟動] 正在啟動本地 Streamlit 伺服器 (http://localhost:8501)...
echo [提示] 請保持此視窗開啟；若關閉此視窗，網頁服務將隨之停止。
echo.

python -m streamlit run app.py --server.port 8501 --server.headless false --browser.gatherUsageStats false

if %errorlevel% neq 0 (
    echo.
    echo [錯誤] 啟動失敗，請確認 Python 與相依套件是否正常。
    pause
)
