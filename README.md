# TX Quant Cockpit｜台指期籌碼分析與保證金風控戰情室

以 **期交所（TAIFEX）與證交所（TWSE）官方真實數據** 驅動，結合 **即時全球美股（費半／那指／TSM ADR／VIX／美債／台幣匯率）與 Google Gemini AI 盤後戰報** 的台指期量化風控戰情室。

## 核心功能

1. **Tab 1｜總覽戰情室**：外資大台未平倉淨口數、雙版本持倉成本線（版本 A 收盤價加權 vs 版本 B 期交所真實 VWAP）、未實現緩衝區間、期現貨正逆價差與轉倉比重、0~100 左側抄底安全評分與四因子診斷。
2. **Tab 2｜散戶反指標與融資斷頭追蹤**：微台（TMF）／小台（MTX）散戶多空比（含 +40% 過熱接刀線）、加權 20MA 負乖離、大盤融資餘額近 5 日清洗幅度與外資現貨動向。
3. **Tab 3｜金字塔掛單與爆倉壓力測試**：內建 2026/12 最新大台／小台／微台保證金參數（可微調），即時試算綜合均價、槓桿、盤後追繳點位、盤中 25% 砍倉點位與 `-800 / -1,500 / -2,400 / -3,500` 跳空壓力測試燈號。
4. **Tab 4｜AI 盤後戰報與美股聯防**：即時顯示美股費半（SOX）、那斯達克、S&P 500、台積電 ADR、輝達、VIX、10Y 美債與 USD/TWD，並透過 **Google Gemini API** 整合官方籌碼與即時財經頭條產出 5 段式盤後戰報與互動追問幕僚。

## 本地啟動方式

- **Windows 一鍵啟動**：直接雙擊 `啟動戰情室.bat`
- **終端機啟動**：
  ```bash
  python -m streamlit run app.py
  ```
- **每日手動增量更新**：
  ```bash
  python daily_update.py --days 60 --ai-brief --checkpoint
  ```

## 24H 免費雲端部署（GitHub + Streamlit Community Cloud）

- **雲端戰情室網址**：https://see3open-tx-quant-cockpit-app-3an1x4.streamlit.app/

1. 本專案已內建兩條自動化 GitHub Actions 管線：
   - `.github/workflows/daily_update.yml`：每個交易日 **15:45 / 20:45 / 21:45 / 23:15（台北時間）** 自動透過期交所官方 OpenAPI v1 ＋ 證交所 RWD 同步最新籌碼、預生成 AI 戰報並寫回 `data/taifex.db`。
   - `.github/workflows/keep_alive.yml`：每 **4 小時**（台北時間 08:15 / 12:15 / 16:15 / 20:15 / 00:15 / 04:15）透過無頭瀏覽器自動保活並於休眠時自動喚醒，確保開盤與盤後隨時秒開。
2. 在 GitHub Repo 的 **Settings → Secrets and variables → Actions** 加入 `GEMINI_API_KEY`（選配 `TELEGRAM_BOT_TOKEN`、`TELEGRAM_CHAT_ID`）。
3. 前往 [share.streamlit.io](https://share.streamlit.io/) 連接本 GitHub Repo，Main file path 填 `app.py`，並在 **App Settings → Secrets** 貼上：
   ```toml
   GEMINI_API_KEY = "您的_GOOGLE_GEMINI_API_KEY"
   ```
4. 部署完成即可取得專屬 HTTPS 網址，手機與電腦 24 小時隨時秒開。
