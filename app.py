"""TX Quant Cockpit — 台指期「全」× 外資選擇權買賣權 × 多空決策戰情室 (Streamlit Dark Mode)."""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.ai_analyst import (
    DEFAULT_GEMINI_MODEL,
    ask_ai_followup,
    generate_daily_ai_brief,
    resolve_gemini_api_key,
)
from core.analytics import (
    build_master_cockpit_frame,
    estimate_key_support_resistance,
    evaluate_market_stance,
)
from core.db import (
    DEFAULT_DB_PATH,
    get_db_summary,
    get_latest_ai_brief,
    load_cockpit_dataset,
    save_ai_brief,
)
from core.fetcher import fetch_taifex_live_tx_quote, sync_market_data
from core.us_market import fetch_live_macro_bundle

# ---------------------------------------------------------------------------
# Page Config & Dark Quant CSS
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="TX Quant Cockpit｜台指期「全」× 外資買賣權多空決策戰情室",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', 'Microsoft JhengHei', -apple-system, BlinkMacSystemFont, sans-serif;
}
.stApp { background-color: #0B0F19; color: #E6EDF3; }
[data-testid="stSidebar"] { background-color: #0F1524; border-right: 1px solid #1E293B; }

.cockpit-header {
    display: flex; justify-content: space-between; align-items: flex-end; flex-wrap: wrap; gap: 0.7rem;
    padding: 0.3rem 0 0.8rem 0; border-bottom: 1px solid #1E293B; margin-bottom: 0.85rem;
}
.cockpit-title { font-size: 1.56rem; font-weight: 700; letter-spacing: -0.02em; color: #F8FAFC; margin: 0; }
.cockpit-sub { font-size: 0.84rem; color: #94A3B8; margin-top: 0.2rem; }
.live-pill {
    display: inline-flex; align-items: center; gap: 0.45rem;
    background: rgba(0, 212, 170, 0.12); border: 1px solid rgba(0, 212, 170, 0.35);
    color: #00D4AA; font-family: 'JetBrains Mono', monospace; font-size: 0.78rem;
    font-weight: 600; padding: 0.35rem 0.75rem; border-radius: 999px;
}
.live-strip {
    background: linear-gradient(90deg, rgba(19, 27, 46, 0.96) 0%, rgba(16, 24, 42, 0.96) 100%);
    border: 1px solid #243554; border-radius: 12px; padding: 0.68rem 1rem; margin-bottom: 0.9rem;
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 0.8rem;
}
.live-strip-item { font-size: 0.83rem; color: #CBD5E1; font-variant-numeric: tabular-nums; }

.verdict-hero {
    background: linear-gradient(135deg, #131D35 0%, #0E1628 100%);
    border-radius: 14px; padding: 1.15rem 1.35rem; margin-bottom: 1rem;
    border-left: 5px solid #00D4AA; border-top: 1px solid #243554;
    border-right: 1px solid #243554; border-bottom: 1px solid #243554;
}
.verdict-title { font-size: 1.38rem; font-weight: 700; margin: 0 0 0.38rem 0; }
.verdict-desc { font-size: 0.9rem; color: #CBD5E1; line-height: 1.55; margin-bottom: 0.75rem; }

.gauge-track {
    position: relative; height: 12px; border-radius: 999px;
    background: linear-gradient(90deg, #00D4AA 0%, #334155 50%, #FF5370 100%);
    margin: 0.35rem 0 0.25rem 0;
}
.gauge-marker {
    position: absolute; top: -4px; width: 20px; height: 20px; border-radius: 50%;
    background: #F8FAFC; border: 3px solid #0B0F19; transform: translateX(-50%);
    box-shadow: 0 0 10px rgba(248, 250, 252, 0.75);
}
.gauge-labels {
    display: flex; justify-content: space-between; font-size: 0.74rem; color: #94A3B8;
    font-family: 'JetBrains Mono', monospace;
}

.kpi-card {
    background: linear-gradient(160deg, #131B2E 0%, #0F1626 100%);
    border: 1px solid #1F2D46; border-radius: 12px; padding: 0.92rem 1.08rem;
    height: 100%; transition: border-color 0.2s ease;
}
.kpi-card:hover { border-color: #334C75; }
.kpi-label { font-size: 0.78rem; font-weight: 600; color: #94A3B8; margin-bottom: 0.36rem; }
.kpi-value {
    font-family: 'JetBrains Mono', monospace; font-size: clamp(1.06rem, 1.3vw, 1.44rem);
    font-weight: 700; line-height: 1.2; font-variant-numeric: tabular-nums;
    white-space: nowrap; margin-bottom: 0.34rem;
}
.kpi-sub { font-size: 0.79rem; color: #CBD5E1; line-height: 1.48; font-variant-numeric: tabular-nums; }
.kpi-plain {
    margin-top: 0.42rem; padding-top: 0.38rem; border-top: 1px dashed rgba(148, 163, 184, 0.22);
    font-size: 0.76rem; color: #93C5FD; line-height: 1.42;
}
.badge {
    display: inline-block; padding: 0.14rem 0.52rem; border-radius: 6px;
    font-size: 0.73rem; font-weight: 600; margin-top: 0.28rem;
}
.section-title {
    font-size: 1.03rem; font-weight: 600; color: #F1F5F9;
    margin: 0.85rem 0 0.5rem 0; padding-left: 0.6rem; border-left: 3px solid #00D4AA;
}
.plain-hint { font-size: 0.8rem; color: #94A3B8; margin: -0.25rem 0 0.55rem 0.75rem; }
.factor-box {
    background: #111829; border: 1px solid #1E2A42; border-radius: 10px;
    padding: 0.68rem 0.88rem; margin-bottom: 0.48rem;
}
.alert-panel {
    background: rgba(255, 83, 112, 0.09); border: 1px solid rgba(255, 83, 112, 0.35);
    border-radius: 11px; padding: 0.85rem 1.05rem; margin: 0.65rem 0;
}
.alert-panel-bull {
    background: rgba(0, 212, 170, 0.09); border: 1px solid rgba(0, 212, 170, 0.35);
    border-radius: 11px; padding: 0.85rem 1.05rem; margin: 0.65rem 0;
}
.premarket-strip {
    background: linear-gradient(135deg, #10192D 0%, #0C1323 100%);
    border: 1px solid #223252; border-radius: 12px; padding: 0.72rem 1rem; margin-bottom: 0.85rem;
}
.ticker-pill {
    display: inline-flex; align-items: center; gap: 0.35rem;
    padding: 0.22rem 0.58rem; border-radius: 8px; font-size: 0.78rem;
    font-family: 'JetBrains Mono', monospace; font-weight: 600;
    margin: 0.18rem 0.24rem 0.18rem 0;
}
.sr-card {
    background: linear-gradient(160deg, #131B2E 0%, #0E1525 100%);
    border: 1px solid #1F2D46; border-top-width: 3px; border-radius: 12px;
    padding: 0.85rem 1rem; height: 100%;
}
.macro-strip {
    display: flex; flex-wrap: wrap; gap: 0.5rem; margin: 0.45rem 0 0.85rem 0;
}
.macro-chip {
    background: #111829; border: 1px solid #1E2A42; border-radius: 9px;
    padding: 0.42rem 0.72rem; font-size: 0.78rem; color: #CBD5E1;
    font-variant-numeric: tabular-nums;
}
.cal-panel {
    background: linear-gradient(135deg, #11192D 0%, #0D1424 100%);
    border: 1px solid #243554; border-radius: 12px; padding: 0.8rem 1rem; margin-bottom: 0.85rem;
}
.cal-row {
    display: flex; justify-content: space-between; align-items: flex-start; gap: 0.6rem;
    padding: 0.44rem 0; border-bottom: 1px dashed rgba(148, 163, 184, 0.16);
    font-size: 0.8rem; line-height: 1.45;
}
.cal-row:last-child { border-bottom: none; padding-bottom: 0.1rem; }
.stTabs [data-baseweb="tab-list"] {
    gap: 0.35rem; background-color: #101726; padding: 0.3rem;
    border-radius: 10px; border: 1px solid #1E293B;
}
.stTabs [data-baseweb="tab"] {
    height: 40px; border-radius: 8px; padding: 0 1.0rem; color: #94A3B8; font-weight: 600;
}
.stTabs [aria-selected="true"] {
    background-color: #1C2740 !important; color: #00D4AA !important;
    border: 1px solid rgba(0, 212, 170, 0.3);
}
</style>"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PLOT_BG = "#0E1422"
PAPER_BG = "#0B0F19"
GRID_COLOR = "rgba(148, 163, 184, 0.12)"
TEXT_COLOR = "#E2E8F0"
MUTED_TEXT = "#94A3B8"
UP_COLOR = "#FF5370"      # Taiwan market convention: Red = Up / Bullish
DOWN_COLOR = "#00D4AA"    # Taiwan market convention: Green = Down / Bearish
CYAN = "#38BDF8"
AMBER = "#F59E0B"
PURPLE = "#A78BFA"
ORANGE = "#FB923C"


def _fmt_num(val: Any, fmt: str = ",.2f", suffix: str = "", fallback: str = "—") -> str:
    if val is None or pd.isna(val):
        return fallback
    return f"{float(val):{fmt}}{suffix}"


def _fmt_int(val: Any, signed: bool = False, fallback: str = "0") -> str:
    if val is None or pd.isna(val):
        return fallback
    return f"{int(round(float(val))):+,}" if signed else f"{int(round(float(val))):,}"


@st.cache_data(ttl=60, show_spinner=False)
def load_cached_live_tx() -> dict[str, Any]:
    return fetch_taifex_live_tx_quote()


@st.cache_data(ttl=120, show_spinner=False)
def load_cached_macro() -> dict[str, Any]:
    return fetch_live_macro_bundle()


@st.cache_data(ttl=300, show_spinner=False)
def load_cached_data(cost_start_date: str | None = None) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, Any]]:
    dataset = load_cockpit_dataset(DEFAULT_DB_PATH)
    master = build_master_cockpit_frame(dataset, cost_start_date=cost_start_date)
    summary = get_db_summary(DEFAULT_DB_PATH)
    return master, dataset, summary


def render_kpi_card(
    label: str,
    value: str,
    value_color: str,
    sub_html: str,
    plain_text: str | None = None,
    badge_text: str | None = None,
    badge_bg: str = "rgba(56, 189, 248, 0.16)",
    badge_fg: str = "#38BDF8",
) -> None:
    badge_html = (
        f'<span class="badge" style="background:{badge_bg};color:{badge_fg};">{badge_text}</span>'
        if badge_text
        else ""
    )
    plain_html = f'<div class="kpi-plain">💡 {plain_text}</div>' if plain_text else ""
    html = (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value" style="color:{value_color};">{value}</div>'
        f'<div class="kpi-sub">{sub_html}</div>'
        f"{badge_html}"
        f"{plain_html}"
        f"</div>"
    )
    st.markdown(html, unsafe_allow_html=True)


def apply_quant_layout(fig: go.Figure, height: int = 520, title: str = "") -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#F1F5F9"), x=0.01, y=0.98) if title else None,
        height=height,
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=PLOT_BG,
        font=dict(family="Inter, Microsoft JhengHei, sans-serif", color=TEXT_COLOR, size=12),
        hovermode="x unified",
        margin=dict(l=55, r=55, t=54 if title else 42, b=56),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(11, 15, 25, 0.65)",
            font=dict(size=11, color="#CBD5E1"),
        ),
        xaxis_rangeslider_visible=False,
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor=GRID_COLOR,
        linecolor="#1E293B",
        tickfont=dict(color=MUTED_TEXT, size=11),
        type="category",
        nticks=8,
        tickangle=0,
        automargin=True,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=GRID_COLOR,
        linecolor="#1E293B",
        tickfont=dict(color=MUTED_TEXT, size=11),
        zerolinecolor="rgba(148, 163, 184, 0.28)",
        automargin=True,
    )
    return fig


def _us_quote_plain_hint(sym: str, price: float, chg_pct: float) -> str:
    if sym == "SOXX":
        return "費半 ETF 盤前最即時風向・跌幅>2% 易拖累台指跳空" if chg_pct < -1.5 else ("費半 ETF 偏強・利多台股電子" if chg_pct > 1.5 else "費半 ETF 震盪整理")
    if sym == "NVDA":
        return "AI 算力總龍頭・直接影響台灣 AI 伺服器與權值股"
    if sym == "AMD":
        return "AI GPU / CPU 二哥・觀察半導體族群是否全面轉弱或共振上攻"
    if sym == "TSM":
        return "台積電 ADR・最直接反映明日台積電與台指期開盤缺口"
    if sym == "MU":
        return "記憶體景氣指標・影響台灣半導體與記憶體族群情緒"
    if sym == "ANT":
        return "Anthropic AI 指標・觀察前沿 AI 模型與算力資本支出熱度"
    if sym == "AVGO":
        return "客製化 AI 晶片 (ASIC) 巨頭・與台積電先進製程高度連動"
    if sym == "NQ=F":
        return "24 小時那指 100 期貨・台指夜盤最強即時連動基準"
    if sym == "ES=F":
        return "24 小時標普 500 期貨・反映全球資金風險偏好"
    if sym == "^SOX":
        return "費半官方收盤指數・台股半導體中長期趨勢基準"
    if sym == "^IXIC":
        return "那斯達克綜合指數・美股科技主力基準"
    if sym == "^GSPC":
        return "標普 500 指數・觀察美股大盤整體風險情緒"
    if sym == "^VIX":
        return "恐慌指數偏高（波動大、防急殺）" if price >= 20 else "市場情緒平穩（低於 20）"
    if sym == "^TNX":
        return "美債殖利率偏高（壓抑科技股估值）" if price >= 4.5 else "利率壓力可控"
    if sym == "DX-Y.NYB":
        return "美元走強壓抑風險資產與外資買盤" if chg_pct > 0 else "美元轉弱有利資金回流新興市場與台股"
    if sym == "TWD=X":
        return "數字上升＝台幣貶值（外資較易賣超）" if chg_pct > 0 else "數字下降＝台幣升值（利於外資回流）"
    return ""


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------

master_base, raw_dataset, db_summary = load_cached_data()
all_dates = list(master_base["trade_date"]) if not master_base.empty else []

with st.sidebar:
    st.markdown("### 📡 TX Quant Cockpit")
    st.caption("台指期「全」× 外資買賣權多空決策")

    if st.button("🔄 一鍵增量更新官方最新數據", width="stretch", type="primary"):
        with st.status("正在連線期交所 / 證交所更新期貨、買賣權、十大交易人與融資...", expanded=True) as status:
            try:
                sync_stats = sync_market_data(
                    target_trading_days=60,
                    end_dt=date.today(),
                    db_path=DEFAULT_DB_PATH,
                    progress_cb=lambda msg: st.write(msg),
                )
                st.cache_data.clear()
                status.update(
                    label=f"同步完成！最新交易日：{sync_stats.get('latest_trade_date', '-')}",
                    state="complete",
                    expanded=False,
                )
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                status.update(label=f"同步失敗：{exc}", state="error")

    st.divider()

    session_mode = st.radio(
        "台指期 K 線盤別（預設「全」）",
        options=["台指期 全（夜盤＋日盤完整走勢）", "僅一般日盤（08:45~13:45）"],
        index=0,
        help="「台指期 全」合併盤後夜盤（15:00~05:00）與一般日盤（08:45~13:45），完整呈現夜盤跳空與全盤振幅。",
    )

    cost_anchor_option = st.selectbox(
        "外資成本推算起算基準",
        options=["近 60 交易日", "近 20 交易日（近月結算週期）", "全部已收錄區間", "自訂起算交易日"],
        index=0,
    )

    selected_cost_start: str | None = None
    if all_dates:
        if cost_anchor_option == "近 60 交易日":
            selected_cost_start = all_dates[max(0, len(all_dates) - 60)]
        elif cost_anchor_option == "近 20 交易日（近月結算週期）":
            selected_cost_start = all_dates[max(0, len(all_dates) - 20)]
        elif cost_anchor_option == "全部已收錄區間":
            selected_cost_start = None
        else:
            selected_cost_start = st.selectbox(
                "選擇起算交易日",
                options=all_dates[:-1] if len(all_dates) > 1 else all_dates,
                index=max(0, len(all_dates) - 21),
            )

    cost_display_mode = st.radio(
        "外資持倉成本線顯示",
        options=["雙版本對照（收盤 + 真實 VWAP）", "僅顯示版本 B（真實 VWAP）", "僅顯示版本 A（收盤加權）"],
        index=0,
    )
    show_sr_lines = st.checkbox(
        "K 線疊加強力支撐／壓力預估線 (R2/R1/S1/S2)",
        value=True,
        help="整合選擇權 CALL/PUT 最大 OI 大牆、外資 VWAP 成本、均線與波段高低點所推算的關鍵關卡。",
    )

    st.divider()
    st.markdown("#### 資料庫狀態 (`data/taifex.db`)")
    if db_summary.get("exists") and not master_base.empty:
        tx_info = db_summary.get("taifex_inst_fut", {})
        opt_info = db_summary.get("taifex_inst_opt", {})
        st.markdown(
            f"<div style='font-size:0.8rem;color:#94A3B8;line-height:1.7;'>"
            f"• 期貨涵蓋：<code>{tx_info.get('min_date', '-')}</code> ~ <code>{tx_info.get('max_date', '-')}</code><br>"
            f"• 買賣權收錄：<code>{opt_info.get('days', 0)}</code> 天<br>"
            f"• 總交易日：<code>{len(master_base)}</code> 天 ｜ 容量 <code>{db_summary.get('db_size_kb', 0)} KB</code><br>"
            f"• 上次同步：<code>{db_summary.get('last_sync_at') or '-'}</code>"
            f"</div>",
            unsafe_allow_html=True,
        )
    else:
        st.warning("尚未偵測到歷史資料，請點擊上方按鈕執行同步。")

    st.divider()
    st.markdown("#### 🤖 AI 引擎（已鎖定）")
    env_gemini_key = resolve_gemini_api_key()
    if env_gemini_key:
        st.caption(f"✅ 統一首選：`{DEFAULT_GEMINI_MODEL}`\n🌐 美股／新聞／夜盤／買賣權：永遠啟用")
        user_gemini_override = ""
    else:
        st.caption("⚠️ 未偵測到系統金鑰，可暫時輸入於此：")
        user_gemini_override = st.text_input(
            "Gemini API Key",
            type="password",
            placeholder="貼上您的 Google AI Studio Key",
            label_visibility="collapsed",
        )
    active_gemini_key = resolve_gemini_api_key(user_gemini_override)

    st.divider()
    st.caption("官方來源：臺灣期貨交易所 (TAIFEX / MIS) & 臺灣證券交易所 (TWSE)。")

if master_base.empty:
    st.error("本地資料庫尚無資料，請於左側欄點擊「🔄 一鍵增量更新官方最新數據」。")
    st.stop()

master_full, dataset_full, _ = load_cached_data(cost_start_date=selected_cost_start)
view_df = master_full.copy().reset_index(drop=True)
live_tx = load_cached_live_tx()
macro_bundle = load_cached_macro()

latest = master_full.iloc[-1]
prev_row = master_full.iloc[-2] if len(master_full) >= 2 else None
stance = evaluate_market_stance(master_full, live_tx_quote=live_tx, macro_bundle=macro_bundle)
opt_diag = stance["options_diag"]
sr_levels = estimate_key_support_resistance(
    master_full,
    opt_oi_walls_df=dataset_full.get("opt_oi_walls"),
    live_tx_quote=live_tx,
    macro_bundle=macro_bundle,
)

live_active = live_tx.get("active") if live_tx.get("ok") else None
live_ref_price = float(live_active["last"]) if live_active else float(latest["front_close"])
mg_as_of = str(latest.get("margin_as_of_date") or "")

# ---------------------------------------------------------------------------
# Header + Live TAIFEX MIS Night/Day Strip
# ---------------------------------------------------------------------------

st.markdown(
    f'<div class="cockpit-header">'
    f'<div><h1 class="cockpit-title">TX Quant Cockpit｜台指期「全」× 外資買賣權多空決策戰情室</h1>'
    f'<div class="cockpit-sub">直接告訴你現階段適合做多還是做空・整合期貨、外資 CALL/PUT 口數金額背離、十大交易人、散戶與即時美股夜盤</div></div>'
    f'<div class="live-pill">● 官方籌碼日 {latest["trade_date"]} ｜ 近月 TX {latest["front_month"]}</div>'
    f"</div>",
    unsafe_allow_html=True,
)

if live_active:
    l_diff = float(live_active["diff"])
    l_color = UP_COLOR if l_diff > 0 else (DOWN_COLOR if l_diff < 0 else TEXT_COLOR)
    vwap_cost = float(latest["avg_cost_vwap"])
    live_foreign_buf = (vwap_cost - live_ref_price) if int(latest["net_oi"]) < 0 else (live_ref_price - vwap_cost)
    day_q = live_tx.get("day")
    night_q = live_tx.get("night")
    day_summary = f"☀️ 日盤：<b>{day_q['last']:,.0f}</b> ({day_q['diff']:+,.0f})" if day_q else ""
    night_summary = f"🌙 夜盤：<b>{night_q['last']:,.0f}</b> ({night_q['diff']:+,.0f} / 量 {night_q['volume']:,})" if night_q else ""

    strip_col, btn_col = st.columns([6.5, 1.1])
    with strip_col:
        st.markdown(
            f'<div class="live-strip">'
            f'<div class="live-strip-item"><span style="color:#38BDF8;font-weight:700;">{live_tx["active_label"]}</span>'
            f'&nbsp;<b>{live_active["name"]}</b>&nbsp;'
            f'<span style="font-family:\'JetBrains Mono\',monospace;font-size:1.18rem;font-weight:700;color:{l_color};">{live_ref_price:,.0f}</span> '
            f'<span style="font-family:\'JetBrains Mono\',monospace;font-weight:600;color:{l_color};">({l_diff:+,.0f} 點 / {live_active["diff_pct"]:+.2f}%)</span></div>'
            f'<div class="live-strip-item">開 <b>{_fmt_num(live_active.get("open"), ",.0f")}</b> ｜ 高 <b>{_fmt_num(live_active.get("high"), ",.0f")}</b> ｜ 低 <b>{_fmt_num(live_active.get("low"), ",.0f")}</b> ｜ 量 <b>{_fmt_int(live_active.get("volume"))}</b></div>'
            f'<div class="live-strip-item">{day_summary} &nbsp; {night_summary}</div>'
            f'<div class="live-strip-item">即時距外資 VWAP 成本：<b style="color:{AMBER};">{live_foreign_buf:+,.0f} 點</b> <span style="color:#64748B;">（{live_active["time"]}）</span></div>'
            f"</div>",
            unsafe_allow_html=True,
        )
    with btn_col:
        if st.button("⚡ 更新即時價", width="stretch", help="重新向期交所 MIS 抓最新夜盤／日盤報價"):
            load_cached_live_tx.clear()
            st.rerun()

# ---------------------------------------------------------------------------
# 4 Focused Tabs (NO Pyramid/Margin Risk Clutter!)
# ---------------------------------------------------------------------------

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🎯 多空決策總覽（台指全）",
        "⚖️ 外資買賣權 (CALL/PUT 背離)",
        "🧭 散戶反指標與融資",
        "🤖 AI 多空戰報 (Neon)",
    ]
)

# ===========================================================================
# TAB 1: 多空決策總覽（現階段適合做多還是做空？）
# ===========================================================================
with tab1:
    # HERO VERDICT BANNER: Direct answer — Long, Short, or Wait!
    gauge_pct = max(2.0, min(98.0, (stance["score"] + 100.0) / 2.0))
    st.markdown(
        f'<div class="verdict-hero" style="border-left-color:{stance["verdict_color"]};">'
        f'<div class="verdict-title" style="color:{stance["verdict_color"]};">{stance["verdict_title"]}'
        f'&nbsp;<span style="font-family:\'JetBrains Mono\',monospace;font-size:1.0rem;background:rgba(148,163,184,0.14);padding:0.18rem 0.6rem;border-radius:8px;">'
        f'多空綜合指數 {stance["score"]:+.1f} / ±100</span></div>'
        f'<div class="verdict-desc">💡 <b>白話結論：</b>{stance["summary_plain"]}</div>'
        f'<div class="gauge-track"><div class="gauge-marker" style="left:{gauge_pct:.1f}%;"></div></div>'
        f'<div class="gauge-labels"><span>◀ -100 強力適合做空</span><span>0 震盪觀望</span><span>+100 強力適合做多 ▶</span></div>'
        f"</div>",
        unsafe_allow_html=True,
    )

    # LIVE US Pre-Market / Extended-Hours Tech Leaders Strip (SOXX, NVDA, AMD, TSM, MU, ANT, AVGO, NQ=F)
    tech_quotes_live = macro_bundle.get("tech_quotes") or []
    if tech_quotes_live:
        pills_parts = []
        for q in tech_quotes_live:
            if not q.get("ok"):
                continue
            pct = float(q.get("change_pct") or 0.0)
            p_bg = "rgba(255,83,112,0.16)" if pct > 0 else ("rgba(0,212,170,0.16)" if pct < 0 else "rgba(148,163,184,0.14)")
            p_fg = "#FF6B86" if pct > 0 else ("#00D4AA" if pct < 0 else "#CBD5E1")
            p_bd = "rgba(255,83,112,0.35)" if pct > 0 else ("rgba(0,212,170,0.35)" if pct < 0 else "rgba(148,163,184,0.28)")
            pills_parts.append(
                f'<span class="ticker-pill" style="background:{p_bg};color:{p_fg};border:1px solid {p_bd};">'
                f'{q["symbol"]} <b>{pct:+.2f}%</b> <span style="opacity:0.78;font-weight:500;">({q["price"]:,.2f})</span></span>'
            )
        pills_html = "".join(pills_parts)
        st.markdown(
            f'<div class="premarket-strip">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;margin-bottom:0.42rem;">'
            f'<span style="font-size:0.86rem;font-weight:700;color:#F1F5F9;">🇺🇸 美股盤前／即時 LIVE 科技龍頭速覽 '
            f'<span style="color:#38BDF8;font-weight:600;">[{macro_bundle.get("tech_session_label", "LIVE")}]</span></span>'
            f'<span style="font-size:0.78rem;color:#FBBF24;font-weight:600;">{macro_bundle.get("tech_sentiment", "")}</span></div>'
            f'<div>{pills_html}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # Global Macro Economic Calendar Radar (PCE, CPI, NFP, FOMC, GDP, PMI, BOJ, TW)
    macro_cal = macro_bundle.get("calendar") or {}
    if macro_cal.get("ok"):
        cal_sc = float(macro_cal.get("impact_score") or 0.0)
        cal_col = UP_COLOR if cal_sc > 1.0 else (DOWN_COLOR if cal_sc < -1.0 else AMBER)
        cal_bg = "rgba(255,83,112,0.14)" if cal_sc > 1.0 else ("rgba(0,212,170,0.14)" if cal_sc < -1.0 else "rgba(245,158,11,0.16)")
        st.markdown(
            f'<div class="cal-panel" style="border-left:4px solid {cal_col};">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;margin-bottom:0.2rem;">'
            f'<span style="font-size:0.88rem;font-weight:700;color:#F8FAFC;">📅 全球重磅總經數據雷達（PCE・CPI・非農・FOMC・GDP・央行）</span>'
            f'<span class="badge" style="margin:0;background:{cal_bg};color:{cal_col};">總經數據衝擊評分 {cal_sc:+.1f} / ±6</span></div>'
            f'<div style="font-size:0.81rem;color:#E2E8F0;line-height:1.5;">{macro_cal.get("headline_alert", "")}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        cal_l, cal_r = st.columns([1.25, 1.0])
        with cal_l:
            rel_list = macro_cal.get("recent_released") or macro_cal.get("past_48h") or []
            rel_title = "🔴 過去 24H 剛公布實際值 vs 預期（即時解讀）" if macro_cal.get("recent_released") else "📌 近 48H 已公布重磅數據"
            rows_html = []
            for ev in rel_list[:6]:
                imp_c = DOWN_COLOR if ev["impact_dir"] == "bearish" else (UP_COLOR if ev["impact_dir"] == "bullish" else AMBER)
                t_bg = "rgba(255,83,112,0.18)" if ev["tier"] == "S" else "rgba(56,189,248,0.16)"
                t_fg = "#FF8095" if ev["tier"] == "S" else "#38BDF8"
                rows_html.append(
                    f'<div class="cal-row">'
                    f'<div style="flex:1;"><span style="color:#94A3B8;font-family:\'JetBrains Mono\',monospace;">{ev["dt_tw_short"]}</span> '
                    f'{ev["flag"]} <b style="color:#F8FAFC;">{ev["zh_name"]}</b> '
                    f'<span style="background:{t_bg};color:{t_fg};padding:0.05rem 0.35rem;border-radius:5px;font-size:0.7rem;font-weight:700;">{ev["tier"]}級</span><br>'
                    f'<span style="font-size:0.75rem;color:{imp_c};">💡 {ev["plain_impact"]}</span></div>'
                    f'<div style="text-align:right;white-space:nowrap;font-family:\'JetBrains Mono\',monospace;">'
                    f'<span style="color:{imp_c};font-weight:700;font-size:0.86rem;">實 {ev["actual_str"]}</span><br>'
                    f'<span style="color:#94A3B8;font-size:0.73rem;">預 {ev["forecast_str"]}｜前 {ev["previous_str"]}</span></div>'
                    f'</div>'
                )
            body_l = "".join(rows_html) if rows_html else '<div style="font-size:0.8rem;color:#94A3B8;padding:0.4rem 0;">近 48 小時暫無 S/A 級總經數據公布。</div>'
            st.markdown(
                f'<div class="cal-panel" style="margin-top:-0.3rem;"><div style="font-weight:700;font-size:0.84rem;color:#F1F5F9;margin-bottom:0.35rem;">{rel_title}</div>{body_l}</div>',
                unsafe_allow_html=True,
            )
        with cal_r:
            up_list = (macro_cal.get("imminent_24h") or []) + (macro_cal.get("upcoming_14d") or [])
            rows_r = []
            for ev in up_list[:6]:
                is_imm = ev["status"] == "imminent"
                t_bg = "rgba(245,158,11,0.22)" if is_imm else ("rgba(255,83,112,0.16)" if ev["tier"] == "S" else "rgba(148,163,184,0.16)")
                t_fg = "#FBBF24" if is_imm else ("#FF8095" if ev["tier"] == "S" else "#CBD5E1")
                badge_lbl = ev["status_badge"] if is_imm else f"{ev['tier']}級"
                rows_r.append(
                    f'<div class="cal-row">'
                    f'<div style="flex:1;"><span style="color:#94A3B8;font-family:\'JetBrains Mono\',monospace;">{ev["dt_tw_short"]}</span> '
                    f'{ev["flag"]} <b style="color:#F8FAFC;">{ev["zh_name"]}</b> '
                    f'<span style="background:{t_bg};color:{t_fg};padding:0.05rem 0.35rem;border-radius:5px;font-size:0.7rem;font-weight:700;">{badge_lbl}</span></div>'
                    f'<div style="text-align:right;white-space:nowrap;font-family:\'JetBrains Mono\',monospace;font-size:0.75rem;color:#CBD5E1;">'
                    f'預 <b>{ev["forecast_str"]}</b><br><span style="color:#94A3B8;">前 {ev["previous_str"]}</span></div>'
                    f'</div>'
                )
            body_r = "".join(rows_r) if rows_r else '<div style="font-size:0.8rem;color:#94A3B8;padding:0.4rem 0;">未來 3 週暫無排定事件。</div>'
            st.markdown(
                f'<div class="cal-panel" style="margin-top:-0.3rem;"><div style="font-weight:700;font-size:0.84rem;color:#F1F5F9;margin-bottom:0.35rem;">⏰ 未來重磅排程預警（台北時間・慎防雙巴）</div>{body_r}</div>',
                unsafe_allow_html=True,
            )

    # Full-Spectrum Key Support & Hard-to-Break Resistance Estimates (R2 / R1 / S1 / S2)
    if sr_levels.get("available"):
        st.markdown('<div class="section-title">🧱🛡️ 全維度預估：強力壓力（難突破點位）與強力支撐點位</div>', unsafe_allow_html=True)
        imp_note = ""
        if sr_levels.get("premarket_implied_px") is not None and sr_levels.get("premarket_implied_pts") is not None:
            imp_pts = float(sr_levels["premarket_implied_pts"])
            imp_color = UP_COLOR if imp_pts > 0 else DOWN_COLOR
            imp_note = (
                f' ｜ 🇺🇸 <b>美股盤前隱含影響參考價：</b>'
                f'<span style="color:{imp_color};font-weight:700;font-family:\'JetBrains Mono\',monospace;">'
                f'{sr_levels["premarket_implied_px"]:,.0f} ({imp_pts:+,.0f} 點)</span>'
            )
        st.markdown(
            f'<div class="plain-hint">💡 融合期交所選擇權 CALL/PUT 最大 OI 大牆（{sr_levels.get("wall_date") or latest["trade_date"]}）、外資 VWAP 成本、5/10/20/60MA、波段高低點與美股盤前即時情緒推算（現價基準 {sr_levels["ref_price"]:,.0f} ｜ 5MA {sr_levels["ma5"]:,.0f} / 20MA {sr_levels["ma20"]:,.0f} / 60MA {sr_levels["ma60"]:,.0f}）{imp_note}</div>',
            unsafe_allow_html=True,
        )
        sr_cols = st.columns(4)
        sr_specs = [
            ("R2", "🧱 強力壓力・難突破天花板 (R2)", UP_COLOR, "rgba(255,83,112,0.16)", "#FF6B86"),
            ("R1", "🧱 短線反壓關卡 (R1)", ORANGE, "rgba(251,146,60,0.16)", "#FB923C"),
            ("S1", "🛡️ 短線防守關卡 (S1)", CYAN, "rgba(56,189,248,0.16)", "#38BDF8"),
            ("S2", "🛡️ 強力鐵板支撐地板 (S2)", DOWN_COLOR, "rgba(0,212,170,0.16)", "#00D4AA"),
        ]
        for col_slot, (key, title_txt, accent, b_bg, b_fg) in zip(sr_cols, sr_specs):
            lv = sr_levels[key]
            with col_slot:
                card_html = (
                    f'<div class="sr-card" style="border-top-color:{accent};">'
                    f'<div class="kpi-label">{title_txt}</div>'
                    f'<div class="kpi-value" style="color:{accent};">{lv["price"]:,.0f}</div>'
                    f'<div class="kpi-sub">距現價：<b>{lv["dist_pts"]:+,.0f} 點 ({lv["dist_pct"]:+.2f}%)</b></div>'
                    f'<span class="badge" style="background:{b_bg};color:{b_fg};">{lv["strength"]}</span>'
                    f'<div class="kpi-plain">💡 {lv["plain_note"]}</div>'
                    f'</div>'
                )
                st.markdown(card_html, unsafe_allow_html=True)
        st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)

    # Bullish vs Bearish Evidence Split + 6-Pillar Scoreboard
    ev_l, ev_r = st.columns([1.05, 1.15])
    with ev_l:
        st.markdown('<div class="section-title">為什麼這樣判？多空關鍵證據對照</div>', unsafe_allow_html=True)
        bull_items = stance["bull_reasons"] or ["目前缺乏明確強多共振因子"]
        bear_items = stance["bear_reasons"] or ["目前無明顯重磅空方警訊"]
        bull_html = "".join([f"<li style='margin-bottom:0.25rem;'>{x}</li>" for x in bull_items])
        bear_html = "".join([f"<li style='margin-bottom:0.25rem;'>{x}</li>" for x in bear_items])
        st.markdown(
            f'<div style="background:rgba(255,83,112,0.08);border:1px solid rgba(255,83,112,0.28);border-radius:10px;padding:0.75rem 0.95rem;margin-bottom:0.55rem;">'
            f'<div style="font-weight:700;color:#FF8095;margin-bottom:0.35rem;">📈 支持【做多】的有利證據</div>'
            f'<ul style="margin:0;padding-left:1.15rem;font-size:0.82rem;color:#E2E8F0;line-height:1.5;">{bull_html}</ul></div>'
            f'<div style="background:rgba(0,212,170,0.08);border:1px solid rgba(0,212,170,0.28);border-radius:10px;padding:0.75rem 0.95rem;">'
            f'<div style="font-weight:700;color:#00D4AA;margin-bottom:0.35rem;">📉 支持【做空／警戒】的壓盤證據</div>'
            f'<ul style="margin:0;padding-left:1.15rem;font-size:0.82rem;color:#E2E8F0;line-height:1.5;">{bear_html}</ul></div>',
            unsafe_allow_html=True,
        )

    with ev_r:
        st.markdown('<div class="section-title">六大官方籌碼維度評分明細（正＝偏多／負＝偏空）</div>', unsafe_allow_html=True)
        for p in stance["pillars"]:
            sc = float(p["score"])
            mx = float(p["max_abs"])
            p_color = UP_COLOR if sc > 1.5 else (DOWN_COLOR if sc < -1.5 else AMBER)
            # Position bar from center 50%
            half_w = min(50.0, abs(sc) / mx * 50.0) if mx > 0 else 0.0
            left_pos = 50.0 if sc >= 0 else (50.0 - half_w)
            st.markdown(
                f'<div class="factor-box">'
                f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.25rem;">'
                f'<span style="font-weight:600;color:#F1F5F9;font-size:0.84rem;">{p["name"]}</span>'
                f'<span style="font-family:\'JetBrains Mono\',monospace;font-weight:700;color:{p_color};font-size:0.84rem;">{sc:+.1f} / ±{int(mx)}</span></div>'
                f'<div style="position:relative;background:#1E293B;height:6px;border-radius:4px;overflow:hidden;margin-bottom:0.28rem;">'
                f'<div style="position:absolute;left:50%;top:0;bottom:0;width:1px;background:#64748B;"></div>'
                f'<div style="position:absolute;left:{left_pos:.1f}%;width:{half_w:.1f}%;height:100%;background:{p_color};"></div></div>'
                f'<div style="font-size:0.76rem;color:#CBD5E1;">{p["note"]}</div></div>',
                unsafe_allow_html=True,
            )

    # 4 Core Plain-Language KPI Cards
    k1, k2, k3, k4 = st.columns(4)
    net_oi = int(latest["net_oi"])
    oi_chg = int(latest["net_oi_change"])
    with k1:
        render_kpi_card(
            label="外資大台留倉淨單（期貨主力）",
            value=f"{net_oi:+,} 口",
            value_color=DOWN_COLOR if net_oi < 0 else UP_COLOR,
            sub_html=(
                f"單日變化：<b>{oi_chg:+,}</b> 口 ｜ 近 3 日：<b>{_fmt_int(latest['foreign_oi_3d_chg'], True)}</b> 口<br>"
                f"VWAP 成本：<b>{latest['avg_cost_vwap']:,.1f}</b>（緩衝 {latest['buffer_pts_vwap']:+,.0f} 點）"
            ),
            plain_text=f"外資大台重兵押空，距成本還有 {latest['buffer_pts_vwap']:+,.0f} 點緩衝" if net_oi < -50000 else "外資期貨部位溫和",
            badge_text="📉 期貨偏空控盤" if net_oi < -40000 else ("🟡 偏空避險" if net_oi < 0 else "📈 偏多留倉"),
            badge_bg="rgba(0,212,170,0.16)" if net_oi < 0 else "rgba(255,83,112,0.16)",
            badge_fg="#00D4AA" if net_oi < 0 else "#FF6B86",
        )

    with k2:
        put_oi_v = latest.get("put_net_oi")
        put_val_v = latest.get("put_net_val_b")
        call_oi_v = latest.get("call_net_oi")
        call_val_v = latest.get("call_net_val_b")
        is_sp_trap = bool(latest.get("put_sp_val_flip")) if pd.notna(latest.get("put_sp_val_flip")) else False
        render_kpi_card(
            label="外資選擇權 PUT 淨口數 × 金額",
            value=f"{_fmt_int(put_oi_v, True)} 口" if pd.notna(put_oi_v) else "—",
            value_color=AMBER if is_sp_trap else (DOWN_COLOR if (pd.notna(put_val_v) and put_val_v > 0) else UP_COLOR),
            sub_html=(
                f"PUT 淨金額：<b>{_fmt_num(put_val_v, '+.2f', ' 億')}</b> ｜ 買 Put 單日：<b>{_fmt_int(latest.get('put_buy_oi_chg'), True)} 口</b><br>"
                f"CALL 淨口數：<b>{_fmt_int(call_oi_v, True)}</b> 口 ｜ 金額：<b>{_fmt_num(call_val_v, '+.2f', ' 億')}</b>"
            ),
            plain_text="⚠️ 賣 Put 口數為負但金額翻正，實為買價平 Put 避險、支撐鬆動！" if is_sp_trap else "詳見 Tab 2 追蹤外資買賣權口數與金額是否同步",
            badge_text="🚨 賣 Put 金額翻正警訊" if is_sp_trap else opt_diag.get("headline", "選擇權追蹤")[:16],
            badge_bg="rgba(255,83,112,0.18)" if is_sp_trap else "rgba(56,189,248,0.15)",
            badge_fg="#FF6B86" if is_sp_trap else "#38BDF8",
        )

    with k3:
        spec_n = latest.get("spec_near_net")
        spec_c = latest.get("spec_near_chg")
        tmf_r = float(latest["tmf_retail_ratio_pct"]) if pd.notna(latest["tmf_retail_ratio_pct"]) else 0.0
        render_kpi_card(
            label="十大特定法人(近月) vs 微台散戶",
            value=f"{_fmt_int(spec_n, True)} 口" if pd.notna(spec_n) else "—",
            value_color=UP_COLOR if (pd.notna(spec_n) and spec_n > 0) else DOWN_COLOR,
            sub_html=(
                f"特定法人日變動：<b>{_fmt_int(spec_c, True)}</b> ｜ 前十大近月：<b>{_fmt_int(latest.get('top10_near_net'), True)}</b><br>"
                f"微台散戶多空比：<b>{tmf_r:+.2f}%</b> ｜ 小台：<b>{_fmt_num(latest.get('mtx_retail_ratio_pct'), '+.2f', '%')}</b>"
            ),
            plain_text="特定法人看大戶方向、微台看散戶反指標（散戶 >+40% 反而不利多方）",
            badge_text="⚠️ 特定法人減碼多單" if (pd.notna(spec_c) and spec_c < -1000) else ("📈 特定法人偏多" if (pd.notna(spec_n) and spec_n > 0) else "📉 特定法人偏空"),
            badge_bg="rgba(245,158,11,0.16)" if (pd.notna(spec_c) and spec_c < -1000) else "rgba(56,189,248,0.16)",
            badge_fg="#FBBF24" if (pd.notna(spec_c) and spec_c < -1000) else "#38BDF8",
        )

    with k4:
        basis_pts = float(latest["basis_pts"]) if pd.notna(latest["basis_pts"]) else 0.0
        render_kpi_card(
            label="台指「全」振幅與期現貨價差",
            value=_fmt_num(latest["basis_pts"], "+.2f", " 點"),
            value_color=UP_COLOR if basis_pts > 0 else DOWN_COLOR,
            sub_html=(
                f"台指全：高 <b>{_fmt_num(latest.get('all_high'), ',.0f')}</b> / 低 <b>{_fmt_num(latest.get('all_low'), ',.0f')}</b>（振幅 {_fmt_num(latest.get('all_range_pts'), ',.0f')}）<br>"
                f"外資現貨：<b>{_fmt_num(latest.get('spot_foreign_net_b'), '+.1f', ' 億')}</b> ｜ 融資5日：<b>{_fmt_num(latest.get('margin_5d_chg_pct'), '+.2f', '%')}</b>"
            ),
            plain_text="正價差代表期貨強於大盤、逆價差代表市場偏保守；融資減越多籌碼越乾淨",
            badge_text="📈 正價差（期強於現）" if basis_pts > 0 else "📉 逆價差（空方貼水）",
            badge_bg="rgba(255,83,112,0.16)" if basis_pts > 0 else "rgba(0,212,170,0.16)",
            badge_fg="#FF6B86" if basis_pts > 0 else "#00D4AA",
        )

    # Main Chart: TX Full Candlestick vs Foreign Dual Cost Lines
    use_full_session = session_mode.startswith("台指期 全")
    o_col = "all_open" if use_full_session else "front_open"
    h_col = "all_high" if use_full_session else "front_high"
    l_col = "all_low" if use_full_session else "front_low"
    c_col = "all_close" if use_full_session else "front_close"
    k_label = "台指期「全」K 線（夜盤＋日盤合併）" if use_full_session else "台指期近月「日盤」K 線"

    st.markdown(f'<div class="section-title">{k_label} vs 外資持倉成本線與淨未平倉</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="plain-hint">💡 看圖秘訣：K 線遠低於橘色外資 VWAP 成本線代表外資空單穩賺壓盤；只有反彈逼近成本線且外資回補空單時，多方才容易轉強。</div>',
        unsafe_allow_html=True,
    )

    fig_main = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07,
        row_heights=[0.68, 0.32], specs=[[{"secondary_y": False}], [{"secondary_y": True}]],
    )
    use_vwap_band = cost_display_mode != "僅顯示版本 A（收盤加權）"
    band_cost_col = "avg_cost_vwap" if use_vwap_band else "avg_cost_close"

    fig_main.add_trace(go.Scatter(x=view_df["trade_date"], y=view_df[band_cost_col], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"), row=1, col=1)
    fig_main.add_trace(go.Scatter(x=view_df["trade_date"], y=view_df[c_col], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(245,158,11,0.13)", name="外資獲利緩衝區", hoverinfo="skip"), row=1, col=1)
    fig_main.add_trace(
        go.Candlestick(
            x=view_df["trade_date"], open=view_df[o_col], high=view_df[h_col], low=view_df[l_col], close=view_df[c_col],
            name=k_label, increasing=dict(line=dict(color=UP_COLOR, width=1.2), fillcolor=UP_COLOR),
            decreasing=dict(line=dict(color=DOWN_COLOR, width=1.2), fillcolor=DOWN_COLOR),
        ),
        row=1, col=1,
    )
    if cost_display_mode in ("雙版本對照（收盤 + 真實 VWAP）", "僅顯示版本 A（收盤加權）"):
        fig_main.add_trace(go.Scatter(x=view_df["trade_date"], y=view_df["avg_cost_close"], mode="lines", name="外資成本 A（收盤）", line=dict(color=CYAN, width=2.2, dash="dash")), row=1, col=1)
    if cost_display_mode in ("雙版本對照（收盤 + 真實 VWAP）", "僅顯示版本 B（真實 VWAP）"):
        fig_main.add_trace(go.Scatter(x=view_df["trade_date"], y=view_df["avg_cost_vwap"], mode="lines", name="外資成本 B（真實 VWAP）", line=dict(color=AMBER, width=2.6)), row=1, col=1)
    if live_active:
        fig_main.add_hline(y=live_ref_price, line_color=PURPLE, line_width=1.6, line_dash="dot", row=1, col=1, annotation_text=f"{live_tx['active_label']} {live_ref_price:,.0f}", annotation_position="top right", annotation_font_color=PURPLE)
    if show_sr_lines and sr_levels.get("available"):
        for sr_key, sr_lbl, sr_col, sr_dash, sr_pos in [
            ("R2", "🧱 R2 難突破天花板", UP_COLOR, "dash", "top left"),
            ("R1", "R1 短線反壓", ORANGE, "dot", "top left"),
            ("S1", "S1 短線防守", CYAN, "dot", "bottom left"),
            ("S2", "🛡️ S2 強力鐵板支撐", DOWN_COLOR, "dash", "bottom left"),
        ]:
            lv = sr_levels[sr_key]
            fig_main.add_hline(
                y=lv["price"],
                line_color=sr_col,
                line_width=1.7 if sr_key in ("R2", "S2") else 1.2,
                line_dash=sr_dash,
                row=1,
                col=1,
                annotation_text=f"{sr_lbl} {lv['price']:,.0f}",
                annotation_position=sr_pos,
                annotation_font_color=sr_col,
                annotation_font_size=11,
            )

    fig_main.add_trace(go.Bar(x=view_df["trade_date"], y=view_df["net_oi"], name="外資大台淨未平倉(口)", marker_color=[DOWN_COLOR if v < 0 else UP_COLOR for v in view_df["net_oi"]], opacity=0.65), row=2, col=1, secondary_y=False)
    unreal_col = "unrealized_billion_vwap" if use_vwap_band else "unrealized_billion_close"
    fig_main.add_trace(go.Scatter(x=view_df["trade_date"], y=view_df[unreal_col], mode="lines", name="未實現損益(億元)", line=dict(color=AMBER, width=2.2)), row=2, col=1, secondary_y=True)

    apply_quant_layout(fig_main, height=600)
    fig_main.update_yaxes(title_text="指數點位", row=1, col=1)
    fig_main.update_yaxes(title_text="外資淨口數", row=2, col=1, secondary_y=False)
    fig_main.update_yaxes(title_text="損益 (億元)", row=2, col=1, secondary_y=True, showgrid=False)
    st.plotly_chart(fig_main, width="stretch", theme=None)

    with st.expander("📖 30 秒白話指標速查表（看不懂術語點這裡）", expanded=False):
        glossary_df = pd.DataFrame(
            [
                {"指標名稱": "外資賣 Put 金額翻正（SP 背離）", "一句白話解釋": "外資賣權淨口數雖然是負的（看似賣 Put 守底），但賣權淨金額卻翻正（>0 億）！代表外資「賣便宜價外 Put＋買昂貴價平 Put 避險」，SP 承壓、下檔支撐正在鬆動！"},
                {"指標名稱": "外資單日急買賣權避險", "一句白話解釋": "外資「買方賣權未平倉」單日暴增（例如 +9,329 口），代表大資金正在花錢買保險防大跌，千萬別被表面小幅賣 Put 騙去盲目抄底。"},
                {"指標名稱": "外資買權 (CALL) 金額變化", "一句白話解釋": "看外資是否用真金白銀押漲。若 CALL 口數正但金額大縮或翻負，代表多頭攻擊撤退或正在賣價平 Call 壓天花板。"},
                {"指標名稱": "台指期十大特定法人", "一句白話解釋": "台指期前十大交易人中的機構主力（包含外資、投信、自營商與大戶法人），看近月淨多空單變化可抓波段轉折。"},
                {"指標名稱": "台指期「全」", "一句白話解釋": "合併「盤後夜盤（15:00～05:00）」＋「一般日盤（08:45～13:45）」的完整走勢，不會漏掉美股引發的夜盤跳空！"},
                {"指標名稱": "微台／小台散戶多空比", "一句白話解釋": "反指標！散戶越愛逢低做多（> +40%）越容易再殺一段；散戶嚇到翻空（< 0%）反而常是底部。"},
                {"指標名稱": "融資餘額近 5 日清洗", "一句白話解釋": "散戶借錢買股這 5 天被洗掉多少，負越多代表浮額越乾淨（證交所每天約 21:00 後公布當日值）。"},
            ]
        )
        st.dataframe(glossary_df, width="stretch", hide_index=True)


# ===========================================================================
# TAB 2: 外資選擇權買賣權（CALL / PUT 口數×金額背離 + 十大交易人）
# ===========================================================================
with tab2:
    st.markdown('<div class="section-title">外資選擇權買賣權（CALL / PUT 口數 × 金額背離追蹤）</div>', unsafe_allow_html=True)

    if not opt_diag["available"]:
        st.warning("尚未同步期交所選擇權買賣權資料，請點擊左側「🔄 一鍵增量更新官方最新數據」。")
    else:
        # Highlight Alert Panel (directly mirrors Image 1's 3-bullet analysis, cleanly converting md bold/code to HTML!)
        import re as _re

        def _md_inline_to_html(s: str) -> str:
            s = _re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
            s = _re.sub(r"`(.+?)`", r"<code style='color:#FBBF24;background:rgba(15,23,42,0.65);padding:0.05rem 0.28rem;border-radius:4px;'>\1</code>", s)
            return s

        panel_cls = "alert-panel-bull" if opt_diag["severity"] == "bullish" else "alert-panel"
        bullets_html = "".join([f"<li style='margin-bottom:0.3rem;'>{_md_inline_to_html(b)}</li>" for b in opt_diag["bullets"]])
        st.markdown(
            f'<div class="{panel_cls}">'
            f'<div style="font-size:1.05rem;font-weight:700;color:#F8FAFC;margin-bottom:0.45rem;">{opt_diag["headline"]}</div>'
            f'<ul style="margin:0;padding-left:1.2rem;font-size:0.86rem;color:#E2E8F0;line-height:1.55;">{bullets_html}</ul>'
            f"</div>",
            unsafe_allow_html=True,
        )

        # 4 Options + Top-10 KPI Cards
        o1, o2, o3, o4 = st.columns(4)
        put_oi = int(latest["put_net_oi"])
        put_oi_chg = int(latest["put_net_oi_chg"])
        put_val = float(latest["put_net_val_b"])
        put_val_prev = float(prev_row["put_net_val_b"]) if (prev_row is not None and pd.notna(prev_row.get("put_net_val_b"))) else np.nan
        put_buy_chg = int(latest.get("put_buy_oi_chg") or 0)
        sp_streak = int(latest.get("put_sp_streak") or 0)

        call_oi = int(latest["call_net_oi"])
        call_oi_chg = int(latest["call_net_oi_chg"])
        call_val = float(latest["call_net_val_b"])
        call_val_chg = float(latest.get("call_net_val_chg_b") or 0.0)

        with o1:
            render_kpi_card(
                label=f"外資賣權 PUT 淨未平倉 ({latest['trade_date'][5:]})",
                value=f"{put_oi:+,} 口",
                value_color=UP_COLOR if (put_oi < 0 and put_val < 0) else AMBER,
                sub_html=f"單日增減：<b>{put_oi_chg:+,}</b> 口 ｜ 連賣 Put：<b>{sp_streak} 天</b><br>買方未平倉 {int(latest['put_buy_oi']):,} vs 賣方 {int(latest['put_sell_oi']):,}",
                plain_text="口數負＝淨賣 Put (SP)；但若金額同時翻正代表下檔支撐在鬆動！",
            )
        with o2:
            render_kpi_card(
                label="賣權 PUT 淨金額（億元・翻正警訊）",
                value=f"{put_val:+.2f} 億",
                value_color=UP_COLOR if put_val > 0 else DOWN_COLOR,
                sub_html=f"前日淨金額：<b>{_fmt_num(put_val_prev, '+.2f', ' 億')}</b><br>買進賣權未平倉日增：<b>{put_buy_chg:+,} 口</b>",
                plain_text="🚨 單日急買賣權避險 + 金額翻正＝防急殺警訊！" if (put_val > 0 or put_buy_chg >= 4500) else "負值越大代表外資賣 Put 守底越穩",
            )
        with o3:
            render_kpi_card(
                label="外資買權 CALL 淨未平倉與金額",
                value=f"{call_oi:+,} 口",
                value_color=UP_COLOR if (call_oi > 0 and call_val > 0) else DOWN_COLOR,
                sub_html=f"單日增減：<b>{call_oi_chg:+,}</b> 口<br>CALL 淨金額：<b>{call_val:+.2f} 億</b>（日變動 {call_val_chg:+.2f} 億）",
                plain_text="正口數＋正金額＝押漲；若金額單日急縮代表多方追價退潮",
            )
        with o4:
            spec_n = latest.get("spec_near_net")
            spec_c = latest.get("spec_near_chg")
            render_kpi_card(
                label="台指期十大特定法人（近月）",
                value=f"{_fmt_int(spec_n, True)} 口" if pd.notna(spec_n) else "—",
                value_color=UP_COLOR if (pd.notna(spec_n) and spec_n > 0) else DOWN_COLOR,
                sub_html=f"單日增減：<b>{_fmt_int(spec_c, True)}</b> 口<br>前十大合計：<b>{_fmt_int(latest.get('top10_near_net'), True)}</b> ｜ 非特法：<b>{_fmt_int(latest.get('nonspec_near_net'), True)}</b>",
                plain_text="特定法人＝外資/自營/大機構主力，看他們近月多單增減最準",
            )

        # Chart 1: Foreign PUT Net OI (Left Bar) vs Net Value in 億元 (Right Line) — Image 1 style!
        st.markdown('<div class="section-title">外資賣權 (PUT) 淨口數 vs 淨金額（億元）— SP 金額翻正背離圖</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="plain-hint">💡 必看背離訊號：下方紅柱（賣 Put 淨口數為負）期間，如果白色折線（賣權淨金額）卻往上衝破 0 億紅虛線翻正，代表外資其實在買價平貴 Put 避險、下方支撐開始鬆動！</div>',
            unsafe_allow_html=True,
        )

        opt_view = view_df.dropna(subset=["put_net_oi"]).tail(30).reset_index(drop=True)
        fig_put = make_subplots(specs=[[{"secondary_y": True}]])
        put_bar_colors = ["#E11D48" if v < 0 else "#64748B" for v in opt_view["put_net_oi"]]
        fig_put.add_trace(
            go.Bar(
                x=opt_view["trade_date"], y=opt_view["put_net_oi"],
                name="賣權淨口數（左軸，負＝淨賣 Put/SP）",
                marker_color=put_bar_colors, opacity=0.82,
                hovertemplate="賣權淨口數: %{y:+,} 口<extra></extra>",
            ),
            secondary_y=False,
        )
        fig_put.add_trace(
            go.Scatter(
                x=opt_view["trade_date"], y=opt_view["put_net_val_b"],
                mode="lines+markers", name="賣權淨金額（右軸，億元）",
                line=dict(color="#F8FAFC", width=2.6),
                marker=dict(size=7, color=AMBER, line=dict(width=1.5, color="#0B0F19")),
                hovertemplate="賣權淨金額: %{y:+.2f} 億<extra></extra>",
            ),
            secondary_y=True,
        )
        fig_put.add_hline(y=0, line_dash="dash", line_color=UP_COLOR, secondary_y=True, annotation_text="0 億翻正警戒線（>0＝買 Put 金額勝出）")
        apply_quant_layout(fig_put, height=400)
        fig_put.update_yaxes(title_text="賣權淨口數 (口)", secondary_y=False)
        fig_put.update_yaxes(title_text="賣權淨金額 (億元)", secondary_y=True, showgrid=False)
        st.plotly_chart(fig_put, width="stretch", theme=None)

        # Chart 2: Foreign CALL Net OI (Left Bar) vs Net Value in 億元 (Right Line)
        st.markdown('<div class="section-title">外資買權 (CALL) 淨口數 vs 淨金額（億元）— 多方攻擊意圖追蹤</div>', unsafe_allow_html=True)
        fig_call = make_subplots(specs=[[{"secondary_y": True}]])
        call_bar_colors = [UP_COLOR if v > 0 else DOWN_COLOR for v in opt_view["call_net_oi"]]
        fig_call.add_trace(
            go.Bar(
                x=opt_view["trade_date"], y=opt_view["call_net_oi"],
                name="買權淨口數（左軸，正＝淨買 Call/BC）",
                marker_color=call_bar_colors, opacity=0.78,
                hovertemplate="買權淨口數: %{y:+,} 口<extra></extra>",
            ),
            secondary_y=False,
        )
        fig_call.add_trace(
            go.Scatter(
                x=opt_view["trade_date"], y=opt_view["call_net_val_b"],
                mode="lines+markers", name="買權淨金額（右軸，億元）",
                line=dict(color=CYAN, width=2.5),
                marker=dict(size=6, color=CYAN),
                hovertemplate="買權淨金額: %{y:+.2f} 億<extra></extra>",
            ),
            secondary_y=True,
        )
        fig_call.add_hline(y=0, line_dash="dot", line_color="#64748B", secondary_y=True)
        apply_quant_layout(fig_call, height=370)
        fig_call.update_yaxes(title_text="買權淨口數 (口)", secondary_y=False)
        fig_call.update_yaxes(title_text="買權淨金額 (億元)", secondary_y=True, showgrid=False)
        st.plotly_chart(fig_call, width="stretch", theme=None)

        # Chart 3: TXO Strike-by-Strike Max OI Wall Distribution (Dealer CALL Ceiling vs PUT Floor)
        wall_df = sr_levels.get("wall_chart_df") if sr_levels.get("available") else pd.DataFrame()
        if wall_df is not None and not wall_df.empty:
            st.markdown(
                f'<div class="section-title">期交所臺指選擇權 (TXO) 各履約價未平倉大牆（{sr_levels.get("wall_date", "")} 莊家天花板 vs 地板）</div>',
                unsafe_allow_html=True,
            )
            c_top_str = " / ".join([f"{w['strike']:,}({w['oi']:,}口)" for w in sr_levels.get("top_call_walls", [])[:3]]) or "無"
            p_top_str = " / ".join([f"{w['strike']:,}({w['oi']:,}口)" for w in sr_levels.get("top_put_walls", [])[:3]]) or "無"
            st.markdown(
                f'<div class="plain-hint">💡 莊家賣方大量堆積的履約價就是天然關卡！上檔 CALL 最大壓力牆：<b>{c_top_str}</b> ｜ 下檔 PUT 最大支撐地板：<b>{p_top_str}</b></div>',
                unsafe_allow_html=True,
            )
            c_bars = wall_df[wall_df["option_type"] == "CALL"].sort_values("strike")
            p_bars = wall_df[wall_df["option_type"] == "PUT"].sort_values("strike")
            fig_walls = go.Figure()
            fig_walls.add_trace(
                go.Bar(
                    x=c_bars["strike"], y=c_bars["oi"], name="CALL 買權未平倉（上檔壓力牆）",
                    marker_color=UP_COLOR, opacity=0.82,
                    hovertemplate="履約價 %{x:,.0f}｜CALL OI: %{y:,} 口<extra></extra>",
                )
            )
            fig_walls.add_trace(
                go.Bar(
                    x=p_bars["strike"], y=p_bars["oi"], name="PUT 賣權未平倉（下檔支撐地板）",
                    marker_color=DOWN_COLOR, opacity=0.82,
                    hovertemplate="履約價 %{x:,.0f}｜PUT OI: %{y:,} 口<extra></extra>",
                )
            )
            fig_walls.add_vline(
                x=live_ref_price,
                line_color=AMBER,
                line_width=2.0,
                line_dash="dash",
                annotation_text=f"目前基準 {live_ref_price:,.0f}",
                annotation_position="top right",
                annotation_font_color=AMBER,
            )
            apply_quant_layout(fig_walls, height=370)
            fig_walls.update_layout(barmode="group")
            fig_walls.update_xaxes(type="linear", tickformat=",d", dtick=500, title_text="選擇權履約價 (Strike)")
            fig_walls.update_yaxes(title_text="全合約未平倉量 (口)")
            st.plotly_chart(fig_walls, width="stretch", theme=None)

        # Tables mirroring Image 2!
        t_left, t_right = st.columns(2)
        with t_left:
            st.markdown(f'<div class="section-title">外資期權淨未平倉總覽 ({latest["trade_date"]})</div>', unsafe_allow_html=True)
            foreign_summary_df = pd.DataFrame(
                [
                    {"商品項目": "大台 (TX) 淨未平倉", "合計口數": _fmt_int(latest["net_oi"], True), "單日增減": _fmt_int(latest["net_oi_change"], True), "白話解讀": "主力壓空部位" if latest["net_oi"] < -40000 else "期貨主力部位"},
                    {"商品項目": "小台 (MTX) 淨未平倉", "合計口數": _fmt_int(latest.get("mtx_foreign_net_oi"), True), "單日增減": _fmt_int(latest.get("mtx_foreign_net_chg"), True), "白話解讀": "短線靈活調節"},
                    {"商品項目": "微台 (TMF) 淨未平倉", "合計口數": _fmt_int(latest.get("tmf_foreign_net_oi"), True), "單日增減": _fmt_int(latest.get("tmf_foreign_net_chg"), True), "白話解讀": "與散戶對作籌碼"},
                    {"商品項目": "CALL 買權淨未平倉", "合計口數": _fmt_int(latest["call_net_oi"], True), "單日增減": _fmt_int(latest["call_net_oi_chg"], True), "白話解讀": f"淨金額 {call_val:+.2f} 億（日 {call_val_chg:+.2f} 億）"},
                    {"商品項目": "PUT 賣權淨未平倉", "合計口數": _fmt_int(latest["put_net_oi"], True), "單日增減": _fmt_int(latest["put_net_oi_chg"], True), "白話解讀": f"淨金額 {put_val:+.2f} 億（買Put增 {put_buy_chg:+,} 口）"},
                ]
            )
            st.dataframe(foreign_summary_df, width="stretch", hide_index=True)

        with t_right:
            st.markdown(f'<div class="section-title">台指期十大交易人未平倉 ({latest["trade_date"]})</div>', unsafe_allow_html=True)
            if pd.notna(latest.get("top10_near_net")):
                lt_df = pd.DataFrame(
                    [
                        {
                            "交易人類別": "前十大法人（合計）",
                            "近月口數": f"{_fmt_int(latest['top10_near_net'], True)} ({_fmt_int(latest['top10_near_chg'], True)})",
                            "遠月口數": f"{_fmt_int(latest['top10_far_net'], True)} ({_fmt_int(latest['top10_far_chg'], True)})",
                            "全月合計": f"{_fmt_int(latest['top10_all_net'], True)} ({_fmt_int(latest['top10_all_chg'], True)})",
                        },
                        {
                            "交易人類別": "特定法人（機構主力）",
                            "近月口數": f"{_fmt_int(latest['spec_near_net'], True)} ({_fmt_int(latest['spec_near_chg'], True)})",
                            "遠月口數": f"{_fmt_int(latest['spec_far_net'], True)} ({_fmt_int(latest['spec_far_chg'], True)})",
                            "全月合計": f"{_fmt_int(latest['spec_all_net'], True)} ({_fmt_int(latest['spec_all_chg'], True)})",
                        },
                        {
                            "交易人類別": "非特定法人（大戶自然人）",
                            "近月口數": f"{_fmt_int(latest['nonspec_near_net'], True)} ({_fmt_int(latest['nonspec_near_chg'], True)})",
                            "遠月口數": f"{_fmt_int(latest['nonspec_far_net'], True)} ({_fmt_int(latest['nonspec_far_chg'], True)})",
                            "全月合計": f"{_fmt_int(latest['nonspec_all_net'], True)} ({_fmt_int(latest['nonspec_all_chg'], True)})",
                        },
                    ]
                )
                st.dataframe(lt_df, width="stretch", hide_index=True)
                st.caption("括號內為「單日增減口數」。特定法人大幅減碼多單時，留意多方撐盤力道減弱。")
            else:
                st.info("尚無十大交易人資料，請點擊左側欄更新。")


# ===========================================================================
# TAB 3: 散戶反指標與融資斷頭追蹤
# ===========================================================================
with tab3:
    r1, r2, r3, r4 = st.columns(4)
    with r1:
        tmf_r = float(latest["tmf_retail_ratio_pct"]) if pd.notna(latest["tmf_retail_ratio_pct"]) else 0.0
        render_kpi_card(
            label="微台 (TMF) 散戶多空比",
            value=_fmt_num(latest["tmf_retail_ratio_pct"], "+.2f", "%"),
            value_color=UP_COLOR if tmf_r > 40 else (AMBER if tmf_r > 20 else DOWN_COLOR),
            sub_html=f"散戶淨單：<b>{_fmt_int(latest['tmf_retail_net_oi'], True)}</b> 口<br>全市場總 OI：<b>{_fmt_int(latest['tmf_total_oi'])}</b> 口",
            plain_text="> +40% 過熱接刀（偏空）；< 0% 散戶翻空（偏多買訊）",
        )
    with r2:
        mtx_r = float(latest["mtx_retail_ratio_pct"]) if pd.notna(latest["mtx_retail_ratio_pct"]) else 0.0
        render_kpi_card(
            label="小台 (MTX) 散戶多空比",
            value=_fmt_num(latest["mtx_retail_ratio_pct"], "+.2f", "%"),
            value_color=UP_COLOR if mtx_r > 25 else CYAN,
            sub_html=f"散戶淨單：<b>{_fmt_int(latest['mtx_retail_net_oi'], True)}</b> 口<br>全市場總 OI：<b>{_fmt_int(latest['mtx_total_oi'])}</b> 口",
            plain_text="中實戶與散戶指標，與微台同步飆高時須提防回殺",
        )
    with r3:
        m5_pct = float(latest["margin_5d_chg_pct"]) if pd.notna(latest["margin_5d_chg_pct"]) else 0.0
        m5_b = float(latest["margin_5d_chg_billion"]) if pd.notna(latest["margin_5d_chg_billion"]) else 0.0
        mg_lbl = f"（基準 {mg_as_of[5:]}，今晚21:00更新）" if latest.get("margin_is_pending") and len(mg_as_of) >= 10 else ""
        render_kpi_card(
            label=f"大盤融資餘額{mg_lbl}",
            value=_fmt_num(latest.get("margin_balance_billion"), ",.2f", " 億"),
            value_color=DOWN_COLOR if m5_pct < 0 else UP_COLOR,
            sub_html=f"單日增減：<b>{_fmt_num(latest.get('margin_change_billion'), '+.2f', ' 億')}</b><br>近 5 日清洗：<b>{m5_b:+.2f} 億 ({m5_pct:+.2f}%)</b>",
            plain_text="近 5 日大減 5% 以上才算徹底斷頭洗盤" if m5_pct < 0 else "融資仍在增加，散戶槓桿偏重",
        )
    with r4:
        spot_t = float(latest["spot_total_net_b"]) if pd.notna(latest.get("spot_total_net_b")) else 0.0
        render_kpi_card(
            label="證交所三大法人現貨買賣超",
            value=_fmt_num(latest.get("spot_total_net_b"), "+.2f", " 億"),
            value_color=UP_COLOR if spot_t > 0 else DOWN_COLOR,
            sub_html=f"外資現貨：<b>{_fmt_num(latest.get('spot_foreign_net_b'), '+.2f', ' 億')}</b><br>投信：<b>{_fmt_num(latest.get('spot_trust_net_b'), '+.2f', ' 億')}</b> ｜ 自營：<b>{_fmt_num(latest.get('spot_dealer_net_b'), '+.2f', ' 億')}</b>",
            plain_text="正數＝法人買超推升；負數＝外資／投信提款賣股",
        )

    st.markdown('<div class="section-title">台指期收盤價 vs 微台 (TMF) / 小台 (MTX) 散戶多空比</div>', unsafe_allow_html=True)
    fig_retail = make_subplots(specs=[[{"secondary_y": True}]])
    fig_retail.add_trace(
        go.Bar(
            x=view_df["trade_date"], y=view_df["tmf_retail_ratio_pct"], name="微台 (TMF) 散戶多空比 (%)",
            marker_color=[UP_COLOR if (pd.notna(v) and v > 40) else (ORANGE if (pd.notna(v) and v > 0) else DOWN_COLOR) for v in view_df["tmf_retail_ratio_pct"]],
            opacity=0.68,
        ),
        secondary_y=True,
    )
    fig_retail.add_trace(go.Scatter(x=view_df["trade_date"], y=view_df["mtx_retail_ratio_pct"], mode="lines+markers", name="小台 (MTX) 散戶多空比 (%)", line=dict(color=CYAN, width=2.0), marker=dict(size=4)), secondary_y=True)
    fig_retail.add_trace(go.Scatter(x=view_df["trade_date"], y=view_df["front_close"], mode="lines", name="台指期收盤價", line=dict(color="#F8FAFC", width=2.6)), secondary_y=False)
    fig_retail.add_hline(y=40, line_dash="dash", line_color=UP_COLOR, secondary_y=True, annotation_text="+40% 散戶過熱接刀線")
    fig_retail.add_hline(y=0, line_dash="dot", line_color="#64748B", secondary_y=True)
    apply_quant_layout(fig_retail, height=420)
    fig_retail.update_yaxes(title_text="台指期點位", secondary_y=False)
    fig_retail.update_yaxes(title_text="散戶多空比 (%)", secondary_y=True, showgrid=False)
    st.plotly_chart(fig_retail, width="stretch", theme=None)

    st.markdown('<div class="section-title">加權指數 (20MA 月線) vs 大盤融資餘額與外資現貨動向</div>', unsafe_allow_html=True)
    mg_bal_plot = view_df["margin_balance_billion_raw"] if "margin_balance_billion_raw" in view_df.columns else view_df["margin_balance_billion"]
    mg_chg_plot = view_df["margin_change_billion_raw"] if "margin_change_billion_raw" in view_df.columns else view_df["margin_change_billion"]

    fig_margin = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.62, 0.38], specs=[[{"secondary_y": True}], [{"secondary_y": True}]])
    fig_margin.add_trace(go.Scatter(x=view_df["trade_date"], y=view_df["taiex_close"], mode="lines", name="加權指數收盤", line=dict(color="#F8FAFC", width=2.3)), row=1, col=1, secondary_y=False)
    fig_margin.add_trace(go.Scatter(x=view_df["trade_date"], y=view_df["taiex_ma20"], mode="lines", name="加權 20 日均線", line=dict(color=CYAN, width=1.8, dash="dash")), row=1, col=1, secondary_y=False)
    fig_margin.add_trace(go.Scatter(x=view_df["trade_date"], y=mg_bal_plot, mode="lines", name="大盤融資餘額 (億元)", line=dict(color=AMBER, width=2.4), fill="tozeroy", fillcolor="rgba(245,158,11,0.12)"), row=1, col=1, secondary_y=True)
    fig_margin.add_trace(go.Bar(x=view_df["trade_date"], y=mg_chg_plot, name="融資單日增減 (億元)", marker_color=[UP_COLOR if (pd.notna(v) and v > 0) else DOWN_COLOR for v in mg_chg_plot], opacity=0.78), row=2, col=1, secondary_y=False)
    if "spot_foreign_net_b" in view_df.columns:
        fig_margin.add_trace(go.Scatter(x=view_df["trade_date"], y=view_df["spot_foreign_net_b"], mode="lines+markers", name="外資現貨買賣超 (億元)", line=dict(color=PURPLE, width=2.0), marker=dict(size=4)), row=2, col=1, secondary_y=True)
    apply_quant_layout(fig_margin, height=490)
    fig_margin.update_yaxes(title_text="加權指數", row=1, col=1, secondary_y=False)
    fig_margin.update_yaxes(title_text="融資餘額 (億)", row=1, col=1, secondary_y=True, showgrid=False)
    fig_margin.update_yaxes(title_text="融資日增減 (億)", row=2, col=1, secondary_y=False)
    fig_margin.update_yaxes(title_text="外資現貨 (億)", row=2, col=1, secondary_y=True, showgrid=False)
    st.plotly_chart(fig_margin, width="stretch", theme=None)


# ===========================================================================
# TAB 4: AI 多空戰報 (統一 Gemini 4 Neon + 買賣權背離 + 永遠聯網美股／夜盤)
# ===========================================================================
with tab4:
    th_l, th_r = st.columns([6.0, 1.4])
    with th_l:
        st.markdown(
            f'<div class="section-title">🇺🇸 美股盤前／盤中 LIVE 關鍵科技股監控（SOXX・NVDA・AMD・TSM・MU・ANT・AVGO・NQ=F）</div>',
            unsafe_allow_html=True,
        )
    with th_r:
        if st.button("⚡ 刷新美股盤前 LIVE", width="stretch", help="重新向 Yahoo Finance 抓取最新盤前／盤中／盤後 5 分 K 報價"):
            load_cached_macro.clear()
            st.rerun()

    st.markdown(
        f'<div class="plain-hint">💡 <b>{macro_bundle.get("tech_sentiment", "")}</b> ｜ 抓取時間：{macro_bundle.get("fetched_at", "")}（美股盤前 17:00~22:30 台北時間自動顯示 <code>🌅 盤前 LIVE</code> 漲跌幅）</div>',
        unsafe_allow_html=True,
    )

    tech_list = macro_bundle.get("tech_quotes", [])
    if tech_list:
        t_row1 = st.columns(4)
        t_row2 = st.columns(4)
        for idx, q in enumerate(tech_list[:8]):
            col_slot = t_row1[idx] if idx < 4 else t_row2[idx - 4]
            with col_slot:
                if q.get("ok"):
                    chg_pct = float(q["change_pct"]) if q.get("change_pct") is not None else 0.0
                    q_color = UP_COLOR if chg_pct > 0 else (DOWN_COLOR if chg_pct < 0 else TEXT_COLOR)
                    reg_sub = (
                        f"正規收盤：<b>{q['reg_price']:,.2f}</b> ｜ "
                        if q.get("is_extended") and q.get("reg_price") is not None
                        else ""
                    )
                    sess_badge = str(q.get("session_label") or "LIVE")
                    b_bg = "rgba(56,189,248,0.18)" if q.get("is_extended") or q.get("kind") == "future" else "rgba(148,163,184,0.16)"
                    b_fg = "#38BDF8" if q.get("is_extended") or q.get("kind") == "future" else "#CBD5E1"
                    render_kpi_card(
                        label=q["label"],
                        value=f"{q['price']:,.2f}",
                        value_color=q_color,
                        sub_html=f"即時漲跌：<b>{chg_pct:+.2f}%</b><br>{reg_sub}更新：{q['as_of']}",
                        plain_text=_us_quote_plain_hint(q["symbol"], float(q["price"]), chg_pct),
                        badge_text=sess_badge,
                        badge_bg=b_bg,
                        badge_fg=b_fg,
                    )
                else:
                    render_kpi_card(label=q["label"], value="暫無報價", value_color=MUTED_TEXT, sub_html="稍後自動重試")

    macro_list = macro_bundle.get("macro_quotes", [])
    if macro_list:
        chips = []
        for q in macro_list:
            if not q.get("ok"):
                continue
            chg_pct = float(q["change_pct"]) if q.get("change_pct") is not None else 0.0
            unit = "%" if q["kind"] == "rate" else ""
            c_col = UP_COLOR if chg_pct > 0 else (DOWN_COLOR if chg_pct < 0 else TEXT_COLOR)
            chips.append(
                f'<div class="macro-chip"><span style="color:#94A3B8;">{q["label"]}</span> '
                f'<b style="color:#F8FAFC;font-family:\'JetBrains Mono\',monospace;">{q["price"]:,.2f}{unit}</b> '
                f'<span style="color:{c_col};font-weight:700;font-family:\'JetBrains Mono\',monospace;">({chg_pct:+.2f}%)</span></div>'
            )
        st.markdown(f'<div class="macro-strip">{"".join(chips)}</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">🤖 Gemini 4 Neon 多空決策白話戰報（全球重磅總經日曆＋美股盤前 LIVE＋買賣權背離＋支撐壓力）</div>', unsafe_allow_html=True)

    ai_bar1, ai_bar2 = st.columns([1.85, 1.15])
    with ai_bar1:
        st.markdown(
            f'<div style="background:#111829;border:1px solid #1E2A42;border-radius:10px;padding:0.65rem 0.9rem;font-size:0.85rem;">'
            f'🎯 <b>系統量化初步判定：</b><span style="color:{stance["verdict_color"]};font-weight:700;">{stance["action"]}（{stance["score"]:+.1f}）</span>'
            f' &nbsp;｜&nbsp; <b>AI 引擎：</b><code>{DEFAULT_GEMINI_MODEL}</code>（永遠聯網總經日曆＋美股盤前＋新聞＋夜盤）<br>'
            f'<span style="font-size:0.77rem;color:#94A3B8;">💡 自動納入 PCE/CPI/非農/FOMC/GDP/央行實際值 vs 預期值、美股 LIVE、外資買賣權背離與選擇權大牆。</span></div>',
            unsafe_allow_html=True,
        )
    with ai_bar2:
        st.markdown("<div style='height:0.2rem;'></div>", unsafe_allow_html=True)
        run_brief_btn = st.button(
            "✨ 生成最新【總經＋多空＋支撐壓力】AI 戰報",
            type="primary",
            width="stretch",
            disabled=not bool(active_gemini_key),
        )

    if not active_gemini_key:
        st.info("尚未偵測到 `GEMINI_API_KEY`。請於左側欄或 Streamlit Cloud Secrets 填入您的 Google AI Studio Key。")

    # Automatic Stale-Brief Detection when a new S/A-tier macro event (PCE/CPI/NFP/FOMC) just dropped!
    pre_cached_brief = st.session_state.get("ai_brief_live") or get_latest_ai_brief(db_path=DEFAULT_DB_PATH)
    latest_macro_ts = str((macro_bundle.get("calendar") or {}).get("latest_release_ts") or "")
    brief_created_at = str((pre_cached_brief or {}).get("created_at") or "")
    is_brief_stale_after_macro = bool(latest_macro_ts and brief_created_at and latest_macro_ts > brief_created_at)

    auto_trigger_stale = False
    if is_brief_stale_after_macro:
        if active_gemini_key and st.session_state.get("auto_macro_refresh_ts") != latest_macro_ts:
            auto_trigger_stale = True
            st.session_state["auto_macro_refresh_ts"] = latest_macro_ts
        else:
            st.warning(
                f"🚨 偵測到最新重磅總經數據已於 `{latest_macro_ts}` 公布，但快取戰報產出於 `{brief_created_at}` 尚未納入！請點擊上方按鈕重新生成最新戰報。"
            )

    if (run_brief_btn or auto_trigger_stale) and active_gemini_key:
        spin_msg = (
            f"偵測到 {latest_macro_ts} 新公布重磅總經數據，正在自動重跑最新 AI 戰報..."
            if auto_trigger_stale
            else f"正在抓最新全球總經日曆、美股盤前 LIVE、台指夜盤、選擇權大牆，並呼叫 {DEFAULT_GEMINI_MODEL} 產出戰報..."
        )
        with st.spinner(spin_msg):
            try:
                fresh_macro = fetch_live_macro_bundle()
                fresh_live_tx = fetch_taifex_live_tx_quote()
                fresh_stance = evaluate_market_stance(master_full, live_tx_quote=fresh_live_tx, macro_bundle=fresh_macro)
                fresh_sr = estimate_key_support_resistance(
                    master_full,
                    opt_oi_walls_df=dataset_full.get("opt_oi_walls"),
                    live_tx_quote=fresh_live_tx,
                    macro_bundle=fresh_macro,
                )
                ai_res = generate_daily_ai_brief(
                    master_full,
                    fresh_stance,
                    api_key=active_gemini_key,
                    macro_bundle=fresh_macro,
                    live_tx_quote=fresh_live_tx,
                    sr_levels=fresh_sr,
                )
                save_ai_brief(
                    trade_date=ai_res["trade_date"],
                    model=ai_res["model"],
                    markdown=ai_res["markdown"],
                    queries_json=ai_res["queries_json"],
                    sources_json=ai_res["sources_json"],
                    interaction_id=ai_res["interaction_id"],
                    db_path=DEFAULT_DB_PATH,
                )
                st.session_state["ai_brief_live"] = ai_res
                st.session_state["ai_chat_interaction_id"] = ai_res.get("interaction_id")
                st.success(f"AI 多空戰報已更新（{ai_res['model']}，引用 `{len(ai_res['sources'])}` 筆即時來源）。")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Gemini API 呼叫失敗：{exc}")

    cached_brief = st.session_state.get("ai_brief_live") or get_latest_ai_brief(db_path=DEFAULT_DB_PATH)
    if cached_brief:
        brief_queries = cached_brief.get("queries")
        if brief_queries is None:
            try:
                brief_queries = json.loads(cached_brief.get("queries_json") or "[]")
            except json.JSONDecodeError:
                brief_queries = []
        brief_sources = cached_brief.get("sources")
        if brief_sources is None:
            try:
                brief_sources = json.loads(cached_brief.get("sources_json") or "[]")
            except json.JSONDecodeError:
                brief_sources = []

        st.markdown(
            f'<div style="display:flex;flex-wrap:wrap;gap:0.55rem;margin:0.45rem 0 0.75rem 0;">'
            f'<span class="badge" style="background:rgba(0,212,170,0.14);color:#00D4AA;">資料日：{cached_brief["trade_date"]}</span>'
            f'<span class="badge" style="background:rgba(56,189,248,0.14);color:#38BDF8;">引擎：{cached_brief["model"]}</span>'
            f'<span class="badge" style="background:rgba(148,163,184,0.14);color:#CBD5E1;">產出時間：{cached_brief["created_at"]}</span>'
            f'<span class="badge" style="background:rgba(245,158,11,0.14);color:#FBBF24;">聯網引用來源：{len(brief_sources)} 筆</span></div>',
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            st.markdown(cached_brief["markdown"])

        if brief_queries or brief_sources:
            with st.expander(f"🔍 檢視本次即時聯網來源（共 {len(brief_sources)} 筆）", expanded=False):
                if brief_queries:
                    st.markdown("**聯網來源模組：** " + " ｜ ".join([f"`{q}`" for q in brief_queries]))
                for idx, src in enumerate(brief_sources, 1):
                    title = src.get("title") or src.get("url")
                    url = src.get("url") or ""
                    if url:
                        st.markdown(f"{idx}. [{title}]({url})")
    else:
        st.info("目前尚無快取的 AI 戰報，請點擊上方按鈕立即生成。")

    st.divider()
    st.markdown('<div class="section-title">💬 AI 多空幕僚即時追問（直接問現在做多還是做空）</div>', unsafe_allow_html=True)

    if "ai_chat_history" not in st.session_state:
        st.session_state["ai_chat_history"] = []

    qp1, qp2, qp3 = st.columns(3)
    quick_question = None
    if qp1.button("⚖️ 白話解讀今天外資賣 Put 金額翻正代表什麼？", width="stretch", disabled=not bool(active_gemini_key)):
        quick_question = "請用最淺顯的白話解釋今天外資選擇權 CALL 與 PUT 的口數和金額變化（特別是賣 Put 金額與買進賣權避險），告訴我這是真支撐還是假撐盤？"
    if qp2.button("📅 白話解讀剛公布的重磅總經（PCE/CPI/非農）與未來事件", width="stretch", disabled=not bool(active_gemini_key)):
        quick_question = "請根據過去 24 小時最新公布的全球重磅總經數據（實際值 vs 預期值）以及未來兩週即將公布的重磅事件，白話解讀對 Fed 利率、美股科技股與台指期的多空衝擊！"
    if qp3.button("🧱 檢核今日強力支撐與難突破壓力點位＋美股盤前衝擊", width="stretch", disabled=not bool(active_gemini_key)):
        quick_question = "請結合目前美股盤前 LIVE 個股（SOXX/NVDA/AMD/TSM/MU/ANT）、台指夜盤、選擇權 CALL/PUT 大牆與外資成本，評估今天哪一個支撐最穩、哪一個壓力最難突破，明天容易怎麼走？"

    custom_q = st.chat_input(
        "直接用白話提問（例如：SOXX 與 NVDA 盤前大跌，台指會回測哪個強力支撐？哪個壓力最難過？）",
        disabled=not bool(active_gemini_key),
    )
    active_question = quick_question or custom_q

    if active_question and active_gemini_key:
        st.session_state["ai_chat_history"].append({"role": "user", "content": active_question, "sources": []})
        with st.spinner("AI 幕僚正在綜合美股盤前 LIVE、選擇權大牆、外資籌碼與關鍵支撐壓力..."):
            try:
                prev_id = st.session_state.get("ai_chat_interaction_id")
                ans = ask_ai_followup(
                    question=active_question,
                    master_df=master_full,
                    stance=stance,
                    api_key=active_gemini_key,
                    previous_interaction_id=prev_id,
                    macro_bundle=macro_bundle,
                    live_tx_quote=live_tx,
                    sr_levels=sr_levels,
                )
                st.session_state["ai_chat_interaction_id"] = ans.get("interaction_id")
                st.session_state["ai_chat_history"].append(
                    {"role": "assistant", "content": ans["markdown"], "sources": ans.get("sources", [])}
                )
            except Exception as exc:  # noqa: BLE001
                st.session_state["ai_chat_history"].append(
                    {"role": "assistant", "content": f"⚠️ 查詢失敗：{exc}", "sources": []}
                )

    for msg in st.session_state["ai_chat_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                links = " ｜ ".join([f"[{s.get('title') or '來源'}]({s.get('url')})" for s in msg["sources"][:5] if s.get("url")])
                if links:
                    st.caption(f"參考來源：{links}")

    if st.session_state["ai_chat_history"]:
        if st.button("🗑️ 清除對話紀錄"):
            st.session_state["ai_chat_history"] = []
            st.session_state["ai_chat_interaction_id"] = None
            st.rerun()
