"""TX Quant Cockpit — 台指期「全」籌碼分析、保證金風控與 Gemini AI 戰情室 (Streamlit Dark Mode)."""

from __future__ import annotations

import copy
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
    DEFAULT_MARGIN_SPECS,
    DEFAULT_STRESS_DROPS,
    build_master_cockpit_frame,
    calc_pyramid_risk,
    evaluate_dip_safety_row,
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
    page_title="TX Quant Cockpit｜台指期「全」籌碼與保證金風控戰情室",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', 'Microsoft JhengHei', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background-color: #0B0F19;
    color: #E6EDF3;
}

[data-testid="stSidebar"] {
    background-color: #0F1524;
    border-right: 1px solid #1E293B;
}

.cockpit-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    flex-wrap: wrap;
    gap: 0.7rem;
    padding: 0.35rem 0 0.85rem 0;
    border-bottom: 1px solid #1E293B;
    margin-bottom: 0.9rem;
}

.cockpit-title {
    font-size: 1.58rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #F8FAFC;
    margin: 0;
}

.cockpit-sub {
    font-size: 0.85rem;
    color: #94A3B8;
    margin-top: 0.22rem;
}

.live-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    background: rgba(0, 212, 170, 0.12);
    border: 1px solid rgba(0, 212, 170, 0.35);
    color: #00D4AA;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    font-weight: 600;
    padding: 0.35rem 0.75rem;
    border-radius: 999px;
}

.live-strip {
    background: linear-gradient(90deg, rgba(19, 27, 46, 0.95) 0%, rgba(16, 24, 42, 0.95) 100%);
    border: 1px solid #243554;
    border-radius: 12px;
    padding: 0.72rem 1rem;
    margin-bottom: 0.95rem;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.8rem;
}

.live-strip-item {
    font-size: 0.83rem;
    color: #CBD5E1;
    font-variant-numeric: tabular-nums;
}

.kpi-card {
    background: linear-gradient(160deg, #131B2E 0%, #0F1626 100%);
    border: 1px solid #1F2D46;
    border-radius: 12px;
    padding: 0.95rem 1.1rem;
    height: 100%;
    transition: border-color 0.2s ease;
}

.kpi-card:hover {
    border-color: #334C75;
}

.kpi-label {
    font-size: 0.78rem;
    font-weight: 600;
    color: #94A3B8;
    letter-spacing: 0.02em;
    margin-bottom: 0.38rem;
}

.kpi-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: clamp(1.06rem, 1.3vw, 1.44rem);
    font-weight: 700;
    line-height: 1.2;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
    margin-bottom: 0.35rem;
}

.kpi-sub {
    font-size: 0.79rem;
    color: #CBD5E1;
    line-height: 1.48;
    font-variant-numeric: tabular-nums;
}

.kpi-plain {
    margin-top: 0.42rem;
    padding-top: 0.38rem;
    border-top: 1px dashed rgba(148, 163, 184, 0.22);
    font-size: 0.76rem;
    color: #93C5FD;
    line-height: 1.42;
}

.badge {
    display: inline-block;
    padding: 0.14rem 0.52rem;
    border-radius: 6px;
    font-size: 0.73rem;
    font-weight: 600;
    margin-top: 0.28rem;
}

.section-title {
    font-size: 1.03rem;
    font-weight: 600;
    color: #F1F5F9;
    margin: 0.85rem 0 0.5rem 0;
    padding-left: 0.6rem;
    border-left: 3px solid #00D4AA;
}

.plain-hint {
    font-size: 0.8rem;
    color: #94A3B8;
    margin: -0.25rem 0 0.55rem 0.75rem;
}

.factor-box {
    background: #111829;
    border: 1px solid #1E2A42;
    border-radius: 10px;
    padding: 0.72rem 0.88rem;
    margin-bottom: 0.52rem;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 0.35rem;
    background-color: #101726;
    padding: 0.3rem;
    border-radius: 10px;
    border: 1px solid #1E293B;
}

.stTabs [data-baseweb="tab"] {
    height: 40px;
    border-radius: 8px;
    padding: 0 1.0rem;
    color: #94A3B8;
    font-weight: 600;
}

.stTabs [aria-selected="true"] {
    background-color: #1C2740 !important;
    color: #00D4AA !important;
    border: 1px solid rgba(0, 212, 170, 0.3);
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PLOT_BG = "#0E1422"
PAPER_BG = "#0B0F19"
GRID_COLOR = "rgba(148, 163, 184, 0.12)"
TEXT_COLOR = "#E2E8F0"
MUTED_TEXT = "#94A3B8"
UP_COLOR = "#FF5370"      # Taiwan market convention: Red = Up
DOWN_COLOR = "#00D4AA"    # Taiwan market convention: Green = Down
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


@st.cache_data(ttl=300, show_spinner=False)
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
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value" style="color:{value_color};">{value}</div>
            <div class="kpi-sub">{sub_html}</div>
            {badge_html}
            {plain_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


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
        nticks=7,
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
    if sym == "^SOX":
        return "半導體風向球・直接牽動台積電與台指" if chg_pct < -1 else ("半導體偏強・利多台股電子" if chg_pct > 1 else "費半震盪整理")
    if sym == "^IXIC":
        return "美股科技主力・影響台指夜盤氣勢"
    if sym == "^GSPC":
        return "美股大盤基準・觀察資金避險情緒"
    if sym == "TSM":
        return "台積電美股溢價・明日台股開盤最準風向"
    if sym == "NVDA":
        return "AI 權值核心・牽動台灣 AI 供應鏈"
    if sym == "^VIX":
        return "恐慌指數偏高（波動大、防急殺）" if price >= 20 else "市場情緒平穩（低於 20）"
    if sym == "^TNX":
        return "美債殖利率偏高（壓抑科技股估值）" if price >= 4.5 else "利率壓力可控"
    if sym == "TWD=X":
        return "數字上升＝台幣貶值（外資較易賣超）" if chg_pct > 0 else "數字下降＝台幣升值（利於外資回流）"
    return ""


# ---------------------------------------------------------------------------
# Session Defaults
# ---------------------------------------------------------------------------
if "strategy_direction" not in st.session_state:
    st.session_state["strategy_direction"] = "多單"

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------

master_base, raw_dataset, db_summary = load_cached_data()
all_dates = list(master_base["trade_date"]) if not master_base.empty else []

with st.sidebar:
    st.markdown("### 📡 TX Quant Cockpit")
    st.caption("台指期「全」籌碼與保證金風控戰情室")

    if st.button("🔄 一鍵增量更新官方最新數據", width="stretch", type="primary"):
        with st.status("正在連線期交所 / 證交所更新缺失交易日...", expanded=True) as status:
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
        help="「台指期 全」合併盤後夜盤（15:00~05:00）與一般日盤（08:45~13:45），完整保留美股夜盤跳空與全盤高低點。",
    )

    cost_anchor_option = st.selectbox(
        "外資成本推算起算基準",
        options=["近 60 交易日", "近 20 交易日（近月結算週期）", "全部已收錄區間", "自訂起算交易日"],
        index=0,
        help="外資長期維持淨空單時，可切換近 60 日波段成本或近 20 日結算週期成本。",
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

    st.divider()
    st.markdown("#### 資料庫狀態 (`data/taifex.db`)")
    if db_summary.get("exists") and not master_base.empty:
        tx_info = db_summary.get("taifex_inst_fut", {})
        st.markdown(
            f"<div style='font-size:0.8rem;color:#94A3B8;line-height:1.7;'>"
            f"• 涵蓋區間：<code>{tx_info.get('min_date', '-')}</code> ~ <code>{tx_info.get('max_date', '-')}</code><br>"
            f"• 總收錄交易日：<code>{len(master_base)}</code> 天<br>"
            f"• 成本起算日：<code>{selected_cost_start or all_dates[0]}</code><br>"
            f"• 資料庫容量：<code>{db_summary.get('db_size_kb', 0)} KB</code><br>"
            f"• 上次同步：<code>{db_summary.get('last_sync_at') or '-'}</code>"
            f"</div>",
            unsafe_allow_html=True,
        )
    else:
        st.warning("尚未偵測到歷史資料，請點擊上方按鈕執行同步。")

    st.divider()
    st.markdown("#### 🤖 AI 引擎設定（已鎖定）")
    env_gemini_key = resolve_gemini_api_key()
    if env_gemini_key:
        st.caption(f"✅ 統一首選：`{DEFAULT_GEMINI_MODEL}`\n🌐 即時美股／新聞／夜盤聯網：永遠啟用")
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

# Guard if empty
if master_base.empty:
    st.error("本地資料庫尚無資料，請於左側欄點擊「🔄 一鍵增量更新官方最新數據」或於終端機執行 `python daily_update.py`。")
    st.stop()

master_full, _, _ = load_cached_data(cost_start_date=selected_cost_start)
view_df = master_full.copy().reset_index(drop=True)
live_tx = load_cached_live_tx()

latest = master_full.iloc[-1]
safety_eval = evaluate_dip_safety_row(
    bias_pct=latest.get("taiex_bias_20d_pct"),
    margin_5d_pct=latest.get("margin_5d_chg_pct"),
    tmf_ratio_pct=latest.get("tmf_retail_ratio_pct"),
    foreign_oi_3d_chg=latest.get("foreign_oi_3d_chg"),
)

# Latest live reference price (prefer live TAIFEX MIS quote over closed day quote)
live_active = live_tx.get("active") if live_tx.get("ok") else None
live_ref_price = float(live_active["last"]) if live_active else float(latest["front_close"])

# ---------------------------------------------------------------------------
# Header + Live TX Full (Night & Day) Quote Strip
# ---------------------------------------------------------------------------

st.markdown(
    f"""
    <div class="cockpit-header">
        <div>
            <h1 class="cockpit-title">TX Quant Cockpit｜台指期「全」籌碼與保證金風控戰情室</h1>
            <div class="cockpit-sub">
                台指期「全」（夜盤＋日盤）× 官方真實籌碼 × 白話訊號指標 × Gemini 4 Neon 即時美股聯防
            </div>
        </div>
        <div class="live-pill">● 官方籌碼日 {latest['trade_date']} ｜ 近月 TX {latest['front_month']}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Live TAIFEX MIS Strip (Real-time Night Session & Day Session)
if live_active:
    l_diff = float(live_active["diff"])
    l_color = UP_COLOR if l_diff > 0 else (DOWN_COLOR if l_diff < 0 else TEXT_COLOR)
    vwap_cost = float(latest["avg_cost_vwap"])
    live_foreign_buf = (vwap_cost - live_ref_price) if int(latest["net_oi"]) < 0 else (live_ref_price - vwap_cost)

    day_q = live_tx.get("day")
    night_q = live_tx.get("night")
    day_summary = (
        f"☀️ 日盤：<b>{day_q['last']:,.0f}</b> ({day_q['diff']:+,.0f})"
        if day_q
        else ""
    )
    night_summary = (
        f"🌙 夜盤：<b>{night_q['last']:,.0f}</b> ({night_q['diff']:+,.0f} / 量 {night_q['volume']:,})"
        if night_q
        else ""
    )

    strip_col, btn_col = st.columns([6.5, 1.1])
    with strip_col:
        st.markdown(
            f"""
            <div class="live-strip">
                <div class="live-strip-item">
                    <span style="color:#38BDF8;font-weight:700;">{live_tx['active_label']}</span>
                    &nbsp;<b>{live_active['name']}</b>&nbsp;
                    <span style="font-family:'JetBrains Mono',monospace;font-size:1.18rem;font-weight:700;color:{l_color};">
                        {live_ref_price:,.0f}
                    </span>
                    <span style="font-family:'JetBrains Mono',monospace;font-weight:600;color:{l_color};">
                        ({l_diff:+,.0f} 點 / {live_active['diff_pct']:+.2f}%)
                    </span>
                </div>
                <div class="live-strip-item">
                    開 <b>{_fmt_num(live_active.get('open'), ',.0f')}</b> ｜
                    高 <b>{_fmt_num(live_active.get('high'), ',.0f')}</b> ｜
                    低 <b>{_fmt_num(live_active.get('low'), ',.0f')}</b> ｜
                    量 <b>{_fmt_int(live_active.get('volume'))}</b>
                </div>
                <div class="live-strip-item">
                    {day_summary} &nbsp; {night_summary}
                </div>
                <div class="live-strip-item">
                    即時距外資 VWAP 成本：<b style="color:{AMBER};">{live_foreign_buf:+,.0f} 點</b>
                    <span style="color:#64748B;">（{live_active['time']}）</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with btn_col:
        if st.button("⚡ 更新即時價", width="stretch", help="重新向期交所 MIS 抓最新夜盤／日盤報價"):
            load_cached_live_tx.clear()
            st.rerun()

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 總覽戰情室（台指全）",
        "🧭 散戶反指標與融資",
        "🛡️ 金字塔多空風控",
        "🤖 AI 盤後戰報 (Neon)",
    ]
)

# ===========================================================================
# TAB 1: 總覽戰情室（台指期全）
# ===========================================================================
with tab1:
    k1, k2, k3, k4 = st.columns(4)

    # KPI 1: 外資淨空單與成本
    net_oi = int(latest["net_oi"])
    oi_chg = int(latest["net_oi_change"])
    oi_color = DOWN_COLOR if net_oi < 0 else UP_COLOR
    oi_plain = (
        f"外資留倉押空 {abs(net_oi):,} 口，離平均成本還有 {latest['buffer_pts_vwap']:+,.0f} 點獲利緩衝，暫無軋空壓力"
        if net_oi < -40000
        else (
            "外資小幅偏空避險，持續觀察是否擴大空單"
            if net_oi < 0
            else "外資翻多留倉，有利盤勢偏多"
        )
    )
    with k1:
        render_kpi_card(
            label="外資大台留倉淨單（大戶方向）",
            value=f"{net_oi:+,} 口",
            value_color=oi_color,
            sub_html=(
                f"單日變化：<b>{oi_chg:+,}</b> 口 ｜ 近 3 日：<b>{_fmt_int(latest['foreign_oi_3d_chg'], signed=True)}</b> 口<br>"
                f"收盤成本：<b>{latest['avg_cost_close']:,.1f}</b> ｜ VWAP 成本：<b>{latest['avg_cost_vwap']:,.1f}</b><br>"
                f"未實現(VWAP)：<b>{latest['unrealized_billion_vwap']:+.2f} 億</b>（緩衝 {latest['buffer_pts_vwap']:+.0f} 點）"
            ),
            plain_text=oi_plain,
            badge_text="🔴 外資重兵壓空" if net_oi < -40000 else ("🟡 外資偏空避險" if net_oi < 0 else "🟢 外資偏多佈局"),
            badge_bg="rgba(255, 77, 109, 0.16)" if net_oi < 0 else "rgba(0, 212, 170, 0.16)",
            badge_fg="#FF6B86" if net_oi < 0 else "#00D4AA",
        )

    # KPI 2: 微台散戶多空比
    tmf_ratio = float(latest["tmf_retail_ratio_pct"]) if pd.notna(latest["tmf_retail_ratio_pct"]) else 0.0
    tmf_color = UP_COLOR if tmf_ratio > 40 else (AMBER if tmf_ratio > 20 else DOWN_COLOR)
    tmf_badge = (
        "🔴 散戶過度接刀 (>+40%)"
        if tmf_ratio > 40
        else ("🟢 散戶嚇到翻空 (<0%)" if tmf_ratio < 0 else ("🟡 散戶偏多搶反彈" if tmf_ratio > 20 else "🟢 散戶籌碼降溫"))
    )
    tmf_plain = (
        "反指標！散戶狂抄底做多時往往容易再殺一段，切勿跟著硬接"
        if tmf_ratio > 40
        else ("反指標亮綠燈！散戶翻空停損時通常離底部不遠" if tmf_ratio < 0 else "散戶熱度尚在可控範圍，需配合外資與融資一起看")
    )
    with k2:
        render_kpi_card(
            label="微台 (TMF) 散戶多空比（反指標）",
            value=_fmt_num(latest["tmf_retail_ratio_pct"], "+.2f", "%"),
            value_color=tmf_color,
            sub_html=(
                f"微台散戶淨單：<b>{_fmt_int(latest['tmf_retail_net_oi'], signed=True)}</b> 口 / 總 OI {_fmt_int(latest['tmf_total_oi'])}<br>"
                f"小台 (MTX) 散戶比：<b>{_fmt_num(latest['mtx_retail_ratio_pct'], '+.2f', '%')}</b>（淨單 {_fmt_int(latest['mtx_retail_net_oi'], signed=True)} 口）<br>"
                f"大台全市場總 OI：<b>{_fmt_int(latest['total_oi'])}</b> 口"
            ),
            plain_text=tmf_plain,
            badge_text=tmf_badge,
            badge_bg="rgba(255, 77, 109, 0.18)" if tmf_ratio > 40 else ("rgba(0, 212, 170, 0.16)" if tmf_ratio < 0 else "rgba(245, 158, 11, 0.16)"),
            badge_fg="#FF6B86" if tmf_ratio > 40 else ("#00D4AA" if tmf_ratio < 0 else "#FBBF24"),
        )

    # KPI 3: 期現貨正逆價差與全盤振幅
    basis_pts = float(latest["basis_pts"]) if pd.notna(latest["basis_pts"]) else 0.0
    basis_color = UP_COLOR if basis_pts > 0 else DOWN_COLOR
    rollover_pct = (
        (float(latest["next_oi"]) / float(latest["total_oi"]) * 100.0)
        if pd.notna(latest["total_oi"]) and float(latest["total_oi"]) > 0
        else 0.0
    )
    basis_plain = (
        f"期貨比大盤貴 {abs(basis_pts):.0f} 點（正價差），代表期貨買盤較積極"
        if basis_pts > 0
        else f"期貨比大盤便宜 {abs(basis_pts):.0f} 點（逆價差），市場氣氛偏保守觀望"
    )
    with k3:
        render_kpi_card(
            label="期現貨正逆價差與「全盤」振幅",
            value=_fmt_num(latest["basis_pts"], "+.2f", " 點"),
            value_color=basis_color,
            sub_html=(
                f"台指全 ({latest['front_month']})：高 <b>{_fmt_num(latest.get('all_high'), ',.0f')}</b> / 低 <b>{_fmt_num(latest.get('all_low'), ',.0f')}</b>（振幅 {_fmt_num(latest.get('all_range_pts'), ',.0f')} 點）<br>"
                f"日盤收 <b>{_fmt_num(latest['front_close'], ',.0f')}</b> ｜ 加權 <b>{_fmt_num(latest['taiex_close'], ',.2f')}</b><br>"
                f"全盤總量：<b>{_fmt_int(latest.get('all_volume'))}</b>（夜 {_fmt_int(latest.get('night_volume'))}＋日 {_fmt_int(latest['front_volume'])}）｜ 次月佔 {rollover_pct:.1f}%"
            ),
            plain_text=basis_plain,
            badge_text="📈 正價差（期強於現）" if basis_pts > 0 else "📉 逆價差（空方貼水）",
            badge_bg="rgba(255, 83, 112, 0.16)" if basis_pts > 0 else "rgba(0, 212, 170, 0.16)",
            badge_fg="#FF6B86" if basis_pts > 0 else "#00D4AA",
        )

    # KPI 4: 左側抄底安全評分（保證永遠有融資 5 日清洗數據！）
    mg_as_of = str(latest.get("margin_as_of_date") or "")
    mg_tag = f"（截至 {mg_as_of[5:]}，今晚21:00更新）" if latest.get("margin_is_pending") and len(mg_as_of) >= 10 else ""
    score_plain = (
        "四項條件多數達標，可開始分批低接（仍須控槓桿）"
        if safety_eval["score_total"] >= 75
        else (
            "條件部分改善，僅適合輕倉試單觀察，勿一次歐印"
            if safety_eval["score_total"] >= 55
            else "籌碼還沒洗乾淨，這時候急著抄底容易接到掉下來的刀子"
        )
    )
    with k4:
        render_kpi_card(
            label="左側抄底安全評分（0~100 撿便宜指標）",
            value=f"{safety_eval['score_total']:.1f} 分",
            value_color=safety_eval["signal_color"],
            sub_html=(
                f"跌離月線：<b>{_fmt_num(latest['taiex_bias_20d_pct'], '+.2f', '%')}</b>（{safety_eval['score_bias']}/30）<br>"
                f"融資 5 日清洗：<b>{_fmt_num(latest['margin_5d_chg_pct'], '+.2f', '%')}</b>{mg_tag}（{safety_eval['score_margin']}/25）<br>"
                f"散戶不接刀（{safety_eval['score_retail']}/25）｜ 外資回補（{safety_eval['score_foreign']}/20）"
            ),
            plain_text=score_plain,
            badge_text=safety_eval["signal_label"],
            badge_bg="rgba(148, 163, 184, 0.14)",
            badge_fg=safety_eval["signal_color"],
        )

    use_full_session = session_mode.startswith("台指期 全")
    o_col = "all_open" if use_full_session else "front_open"
    h_col = "all_high" if use_full_session else "front_high"
    l_col = "all_low" if use_full_session else "front_low"
    c_col = "all_close" if use_full_session else "front_close"
    k_label = "台指期「全」K 線（夜盤＋日盤合併）" if use_full_session else "台指期近月「日盤」K 線"

    st.markdown(
        f'<div class="section-title">{k_label} vs 外資持倉成本線（雙版本對照）與獲利緩衝區</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="plain-hint">💡 看圖秘訣：當 K 線遠低於橘色外資 VWAP 成本線時，代表外資空單賺很大、沒急迫回補壓力；若反彈逼近成本線，外資才會有軋空回補壓力。</div>',
        unsafe_allow_html=True,
    )

    fig_main = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        row_heights=[0.68, 0.32],
        specs=[[{"secondary_y": False}], [{"secondary_y": True}]],
    )

    use_vwap_band = cost_display_mode != "僅顯示版本 A（收盤加權）"
    band_cost_col = "avg_cost_vwap" if use_vwap_band else "avg_cost_close"
    band_label = "外資獲利緩衝區（VWAP）" if use_vwap_band else "外資獲利緩衝區（收盤）"

    fig_main.add_trace(
        go.Scatter(
            x=view_df["trade_date"],
            y=view_df[band_cost_col],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fig_main.add_trace(
        go.Scatter(
            x=view_df["trade_date"],
            y=view_df[c_col],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(245, 158, 11, 0.13)",
            name=band_label,
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )

    fig_main.add_trace(
        go.Candlestick(
            x=view_df["trade_date"],
            open=view_df[o_col],
            high=view_df[h_col],
            low=view_df[l_col],
            close=view_df[c_col],
            name=k_label,
            increasing=dict(line=dict(color=UP_COLOR, width=1.2), fillcolor=UP_COLOR),
            decreasing=dict(line=dict(color=DOWN_COLOR, width=1.2), fillcolor=DOWN_COLOR),
        ),
        row=1,
        col=1,
    )

    if cost_display_mode in ("雙版本對照（收盤 + 真實 VWAP）", "僅顯示版本 A（收盤加權）"):
        fig_main.add_trace(
            go.Scatter(
                x=view_df["trade_date"],
                y=view_df["avg_cost_close"],
                mode="lines",
                name="外資成本 A（收盤加權）",
                line=dict(color=CYAN, width=2.2, dash="dash"),
                hovertemplate="成本 A(收盤): %{y:,.2f}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    if cost_display_mode in ("雙版本對照（收盤 + 真實 VWAP）", "僅顯示版本 B（真實 VWAP）"):
        fig_main.add_trace(
            go.Scatter(
                x=view_df["trade_date"],
                y=view_df["avg_cost_vwap"],
                mode="lines",
                name="外資成本 B（真實 VWAP）",
                line=dict(color=AMBER, width=2.6),
                hovertemplate="成本 B(VWAP): %{y:,.2f}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    # Overlay live MIS night/day price horizontal reference line on chart!
    if live_active:
        fig_main.add_hline(
            y=live_ref_price,
            line_color=PURPLE,
            line_width=1.6,
            line_dash="dot",
            row=1,
            col=1,
            annotation_text=f"{live_tx['active_label']} {live_ref_price:,.0f}",
            annotation_position="top right",
            annotation_font_color=PURPLE,
        )

    oi_bar_colors = [DOWN_COLOR if v < 0 else UP_COLOR for v in view_df["net_oi"]]
    fig_main.add_trace(
        go.Bar(
            x=view_df["trade_date"],
            y=view_df["net_oi"],
            name="外資大台淨未平倉(口)",
            marker_color=oi_bar_colors,
            opacity=0.65,
            hovertemplate="外資淨單: %{y:+,} 口<extra></extra>",
        ),
        row=2,
        col=1,
        secondary_y=False,
    )

    unreal_col = "unrealized_billion_vwap" if use_vwap_band else "unrealized_billion_close"
    real_col = "realized_billion_vwap" if use_vwap_band else "realized_billion_close"
    fig_main.add_trace(
        go.Scatter(
            x=view_df["trade_date"],
            y=view_df[unreal_col],
            mode="lines",
            name="未實現損益(億元)",
            line=dict(color=AMBER, width=2.2),
            hovertemplate="未實現損益: %{y:+.2f} 億<extra></extra>",
        ),
        row=2,
        col=1,
        secondary_y=True,
    )
    fig_main.add_trace(
        go.Scatter(
            x=view_df["trade_date"],
            y=view_df[real_col],
            mode="lines",
            name="累計已實現損益(億元)",
            line=dict(color=PURPLE, width=1.8, dash="dot"),
            hovertemplate="已實現損益: %{y:+.2f} 億<extra></extra>",
        ),
        row=2,
        col=1,
        secondary_y=True,
    )

    apply_quant_layout(fig_main, height=620)
    fig_main.update_yaxes(title_text="指數點位", row=1, col=1)
    fig_main.update_yaxes(title_text="外資淨口數", row=2, col=1, secondary_y=False)
    fig_main.update_yaxes(title_text="損益 (億元)", row=2, col=1, secondary_y=True, showgrid=False)
    st.plotly_chart(fig_main, width="stretch", theme=None)

    col_l, col_r = st.columns([1.18, 1.0])

    with col_l:
        st.markdown('<div class="section-title">外資雙版本持倉成本與近 10 日「台指期全」明細</div>', unsafe_allow_html=True)
        compare_df = pd.DataFrame(
            [
                {
                    "模型版本": "版本 A｜收盤價加權",
                    "推估成本": f"{latest['avg_cost_close']:,.2f}",
                    "緩衝點數": f"{latest['buffer_pts_close']:+.1f}",
                    "未實現(億)": f"{latest['unrealized_billion_close']:+.2f}",
                    "已實現(億)": f"{latest['realized_billion_close']:+.2f}",
                },
                {
                    "模型版本": "版本 B｜真實 VWAP",
                    "推估成本": f"{latest['avg_cost_vwap']:,.2f}",
                    "緩衝點數": f"{latest['buffer_pts_vwap']:+.1f}",
                    "未實現(億)": f"{latest['unrealized_billion_vwap']:+.2f}",
                    "已實現(億)": f"{latest['realized_billion_vwap']:+.2f}",
                },
            ]
        )
        st.dataframe(compare_df, width="stretch", hide_index=True)

        recent_tx = view_df.tail(10).sort_values("trade_date", ascending=False)[
            [
                "trade_date",
                "all_open",
                "all_high",
                "all_low",
                "front_close",
                "night_volume",
                "all_volume",
                "net_oi",
                "avg_cost_vwap",
            ]
        ].rename(
            columns={
                "trade_date": "日期",
                "all_open": "全盤開",
                "all_high": "全盤高",
                "all_low": "全盤低",
                "front_close": "全盤收",
                "night_volume": "夜盤量",
                "all_volume": "全盤總量",
                "net_oi": "外資淨OI",
                "avg_cost_vwap": "外資VWAP",
            }
        )
        st.dataframe(recent_tx, width="stretch", hide_index=True, height=270)

    with col_r:
        st.markdown('<div class="section-title">左側抄底安全評分・四因子白話診斷</div>', unsafe_allow_html=True)
        for item in safety_eval["breakdown"]:
            pct = min(1.0, max(0.0, float(item["score"]) / float(item["max_score"])))
            bar_color = DOWN_COLOR if pct >= 0.65 else (AMBER if pct >= 0.35 else UP_COLOR)
            extra_date = (
                f"（基準 {mg_as_of[5:]}，今晚更新）"
                if "融資" in item["factor"] and latest.get("margin_is_pending") and len(mg_as_of) >= 10
                else ""
            )
            st.markdown(
                f"""
                <div class="factor-box">
                    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.28rem;">
                        <span style="font-weight:600;color:#F1F5F9;font-size:0.86rem;">{item['factor']}{extra_date}</span>
                        <span style="font-family:'JetBrains Mono',monospace;font-weight:700;color:{bar_color};font-size:0.85rem;">
                            {item['score']:.1f}/{item['max_score']} 分（{item['raw_value']}）
                        </span>
                    </div>
                    <div style="background:#1E293B;height:6px;border-radius:4px;overflow:hidden;margin-bottom:0.32rem;">
                        <div style="width:{pct*100:.1f}%;height:100%;background:{bar_color};"></div>
                    </div>
                    <div style="font-size:0.77rem;color:#CBD5E1;">{item['note']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        fig_score = go.Figure()
        fig_score.add_trace(
            go.Scatter(
                x=view_df["trade_date"],
                y=view_df["dip_safety_score"],
                mode="lines+markers",
                name="左側抄底安全評分",
                line=dict(color=CYAN, width=2.2),
                marker=dict(size=4),
                fill="tozeroy",
                fillcolor="rgba(56, 189, 248, 0.12)",
            )
        )
        fig_score.add_hline(y=75, line_dash="dash", line_color=DOWN_COLOR, annotation_text="高勝率撿便宜 (75)")
        fig_score.add_hline(y=35, line_dash="dash", line_color=UP_COLOR, annotation_text="切勿接刀警戒 (35)")
        apply_quant_layout(fig_score, height=220, title="抄底安全評分歷史軌跡")
        fig_score.update_yaxes(range=[0, 105])
        st.plotly_chart(fig_score, width="stretch", theme=None)

    with st.expander("📖 30 秒白話指標速查表（看不懂金融術語點這裡）", expanded=False):
        glossary_df = pd.DataFrame(
            [
                {"指標名稱": "台指期「全」", "一句白話解釋": "把「昨天下午 15:00～凌晨 05:00 的夜盤」＋「今天 08:45～13:45 的日盤」合起來看，不會漏掉美股引發的夜盤大跳空！"},
                {"指標名稱": "外資未平倉淨口數", "一句白話解釋": "外資留在帳上的大台淨多空單。負越多（如 -9 萬口）代表押跌／避險越重，大盤不易直接 V 轉。"},
                {"指標名稱": "外資 VWAP 成本線", "一句白話解釋": "用期交所真實「成交金額 ÷ 口數」算出的外資平均建倉成本。現價離成本越遠，外資賺越多、越不怕軋空。"},
                {"指標名稱": "微台／小台散戶多空比", "一句白話解釋": "知名反指標！散戶越勇敢逢低買多（> +40%），主力越愛再殺一段；等散戶嚇到翻空（< 0%）反而常是底部。"},
                {"指標名稱": "大盤 20MA 負乖離", "一句白話解釋": "大盤跌到比過去 20 天平均價還低多少 %。負越多代表短線超跌越深，反彈橡皮筋拉越緊。"},
                {"指標名稱": "融資餘額近 5 日清洗", "一句白話解釋": "散戶借錢買股（融資）這 5 天被殺出多少。減少越多代表浮額斷頭越乾淨（證交所每天約 21:00 後公布當日值）。"},
                {"指標名稱": "正價差／逆價差", "一句白話解釋": "期貨減大盤現貨。負數（逆價差）代表期貨先跌一步、市場偏保守；正數代表市場樂觀搶買。"},
                {"指標名稱": "盤後追繳／盤中 25% 砍倉", "一句白話解釋": "權益數低於「維持保證金」收盤後券商會通知補錢（追繳）；盤中低於原始保證金 25% 會被券商直接市價強制斷頭（砍倉）！"},
            ]
        )
        st.dataframe(glossary_df, width="stretch", hide_index=True)


# ===========================================================================
# TAB 2: 散戶反指標與融資斷頭追蹤
# ===========================================================================
with tab2:
    r1, r2, r3, r4 = st.columns(4)
    with r1:
        tmf_r = float(latest["tmf_retail_ratio_pct"]) if pd.notna(latest["tmf_retail_ratio_pct"]) else 0.0
        render_kpi_card(
            label="微台 (TMF) 散戶多空比",
            value=_fmt_num(latest["tmf_retail_ratio_pct"], "+.2f", "%"),
            value_color=UP_COLOR if tmf_r > 40 else (AMBER if tmf_r > 20 else DOWN_COLOR),
            sub_html=f"散戶淨單：<b>{_fmt_int(latest['tmf_retail_net_oi'], signed=True)}</b> 口<br>全市場總 OI：<b>{_fmt_int(latest['tmf_total_oi'])}</b> 口",
            plain_text="> +40% 過熱警戒；< 0% 散戶翻空是反指標買訊",
        )
    with r2:
        mtx_r = float(latest["mtx_retail_ratio_pct"]) if pd.notna(latest["mtx_retail_ratio_pct"]) else 0.0
        render_kpi_card(
            label="小台 (MTX) 散戶多空比",
            value=_fmt_num(latest["mtx_retail_ratio_pct"], "+.2f", "%"),
            value_color=UP_COLOR if mtx_r > 25 else CYAN,
            sub_html=f"散戶淨單：<b>{_fmt_int(latest['mtx_retail_net_oi'], signed=True)}</b> 口<br>全市場總 OI：<b>{_fmt_int(latest['mtx_total_oi'])}</b> 口",
            plain_text="中實戶與散戶混合指標，與微台同步偏多時須提防回殺",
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
            plain_text="近 5 日大減 5% 以上才算徹底斷頭洗盤，目前為緩步減肥" if m5_pct < 0 else "融資還在增加，代表散戶仍在借錢進場扛單",
        )
    with r4:
        spot_t = float(latest["spot_total_net_b"]) if pd.notna(latest.get("spot_total_net_b")) else 0.0
        render_kpi_card(
            label="證交所三大法人現貨買賣超",
            value=_fmt_num(latest.get("spot_total_net_b"), "+.2f", " 億"),
            value_color=UP_COLOR if spot_t > 0 else DOWN_COLOR,
            sub_html=f"外資現貨：<b>{_fmt_num(latest.get('spot_foreign_net_b'), '+.2f', ' 億')}</b><br>大盤成交值：<b>{_fmt_num(latest.get('trade_value_billion'), ',.1f', ' 億')}</b>",
            plain_text="正數＝法人真金白銀買股票；負數＝法人提款賣股",
        )

    st.markdown('<div class="section-title">台指期收盤價 vs 微台 (TMF) / 小台 (MTX) 散戶多空比（反指標追蹤）</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="plain-hint">💡 看圖秘訣：柱狀圖衝破紅色 +40% 線代表散戶狂買接刀（高風險）；柱狀圖掉到 0% 以下變綠色代表散戶嚇到翻空（易現轉折）。</div>',
        unsafe_allow_html=True,
    )

    fig_retail = make_subplots(specs=[[{"secondary_y": True}]])
    fig_retail.add_trace(
        go.Bar(
            x=view_df["trade_date"],
            y=view_df["tmf_retail_ratio_pct"],
            name="微台 (TMF) 散戶多空比 (%)",
            marker_color=[UP_COLOR if (pd.notna(v) and v > 40) else (ORANGE if (pd.notna(v) and v > 0) else DOWN_COLOR) for v in view_df["tmf_retail_ratio_pct"]],
            opacity=0.68,
            hovertemplate="微台散戶比: %{y:+.2f}%<extra></extra>",
        ),
        secondary_y=True,
    )
    fig_retail.add_trace(
        go.Scatter(
            x=view_df["trade_date"],
            y=view_df["mtx_retail_ratio_pct"],
            mode="lines+markers",
            name="小台 (MTX) 散戶多空比 (%)",
            line=dict(color=CYAN, width=2.0),
            marker=dict(size=4),
            hovertemplate="小台散戶比: %{y:+.2f}%<extra></extra>",
        ),
        secondary_y=True,
    )
    fig_retail.add_trace(
        go.Scatter(
            x=view_df["trade_date"],
            y=view_df["front_close"],
            mode="lines",
            name="台指期收盤價",
            line=dict(color="#F8FAFC", width=2.6),
            hovertemplate="台指收盤: %{y:,.0f}<extra></extra>",
        ),
        secondary_y=False,
    )
    fig_retail.add_hline(y=40, line_dash="dash", line_color=UP_COLOR, secondary_y=True, annotation_text="+40% 散戶過熱接刀線")
    fig_retail.add_hline(y=0, line_dash="dot", line_color="#64748B", secondary_y=True)

    apply_quant_layout(fig_retail, height=430)
    fig_retail.update_yaxes(title_text="台指期點位", secondary_y=False)
    fig_retail.update_yaxes(title_text="散戶多空比 (%)", secondary_y=True, showgrid=False)
    st.plotly_chart(fig_retail, width="stretch", theme=None)

    st.markdown('<div class="section-title">加權指數 (20MA 月線) vs 大盤融資餘額與外資現貨動向</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="plain-hint">💡 看圖秘訣：大盤急跌時若「黃色融資餘額線」同步明顯往下掉（下方出現大綠柱），代表斷頭浮額被洗出來，籌碼才算乾淨。</div>',
        unsafe_allow_html=True,
    )

    # Use raw margin columns for charts so a pending day before 21:00 does not plot a fake flat bar
    mg_bal_plot = view_df["margin_balance_billion_raw"] if "margin_balance_billion_raw" in view_df.columns else view_df["margin_balance_billion"]
    mg_chg_plot = view_df["margin_change_billion_raw"] if "margin_change_billion_raw" in view_df.columns else view_df["margin_change_billion"]

    fig_margin = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.62, 0.38],
        specs=[[{"secondary_y": True}], [{"secondary_y": True}]],
    )
    fig_margin.add_trace(
        go.Scatter(x=view_df["trade_date"], y=view_df["taiex_close"], mode="lines", name="加權指數收盤", line=dict(color="#F8FAFC", width=2.3)),
        row=1,
        col=1,
        secondary_y=False,
    )
    fig_margin.add_trace(
        go.Scatter(x=view_df["trade_date"], y=view_df["taiex_ma20"], mode="lines", name="加權 20 日均線 (月線)", line=dict(color=CYAN, width=1.8, dash="dash")),
        row=1,
        col=1,
        secondary_y=False,
    )
    fig_margin.add_trace(
        go.Scatter(
            x=view_df["trade_date"],
            y=mg_bal_plot,
            mode="lines",
            name="大盤融資餘額 (億元)",
            line=dict(color=AMBER, width=2.4),
            fill="tozeroy",
            fillcolor="rgba(245, 158, 11, 0.12)",
        ),
        row=1,
        col=1,
        secondary_y=True,
    )

    mg_chg_colors = [UP_COLOR if (pd.notna(v) and v > 0) else DOWN_COLOR for v in mg_chg_plot]
    fig_margin.add_trace(
        go.Bar(x=view_df["trade_date"], y=mg_chg_plot, name="融資單日增減 (億元)", marker_color=mg_chg_colors, opacity=0.78),
        row=2,
        col=1,
        secondary_y=False,
    )
    if "spot_foreign_net_b" in view_df.columns:
        fig_margin.add_trace(
            go.Scatter(
                x=view_df["trade_date"],
                y=view_df["spot_foreign_net_b"],
                mode="lines+markers",
                name="外資現貨買賣超 (億元)",
                line=dict(color=PURPLE, width=2.0),
                marker=dict(size=4),
            ),
            row=2,
            col=1,
            secondary_y=True,
        )

    apply_quant_layout(fig_margin, height=500)
    fig_margin.update_yaxes(title_text="加權指數", row=1, col=1, secondary_y=False)
    fig_margin.update_yaxes(title_text="融資餘額 (億)", row=1, col=1, secondary_y=True, showgrid=False)
    fig_margin.update_yaxes(title_text="融資日增減 (億)", row=2, col=1, secondary_y=False)
    fig_margin.update_yaxes(title_text="外資現貨 (億)", row=2, col=1, secondary_y=True, showgrid=False)
    st.plotly_chart(fig_margin, width="stretch", theme=None)

    with st.expander("📋 檢視近 20 日散戶多空比與融資籌碼明細表", expanded=False):
        detail_cols = [
            "trade_date",
            "front_close",
            "tmf_retail_net_oi",
            "tmf_retail_ratio_pct",
            "mtx_retail_net_oi",
            "mtx_retail_ratio_pct",
            "margin_balance_billion",
            "margin_change_billion",
            "margin_5d_chg_pct",
            "spot_foreign_net_b",
        ]
        avail_cols = [c for c in detail_cols if c in view_df.columns]
        st.dataframe(
            view_df.tail(20).sort_values("trade_date", ascending=False)[avail_cols].rename(
                columns={
                    "trade_date": "日期",
                    "front_close": "台指收盤",
                    "tmf_retail_net_oi": "微台散戶淨OI",
                    "tmf_retail_ratio_pct": "微台散戶比(%)",
                    "mtx_retail_net_oi": "小台散戶淨OI",
                    "mtx_retail_ratio_pct": "小台散戶比(%)",
                    "margin_balance_billion": "融資餘額(億)",
                    "margin_change_billion": "融資日增減(億)",
                    "margin_5d_chg_pct": "融資5日清洗(%)",
                    "spot_foreign_net_b": "外資現貨(億)",
                }
            ),
            width="stretch",
            hide_index=True,
        )


# ===========================================================================
# TAB 3: 金字塔多空風控試算（明確區分 多單 vs 空單，直接連動 AI 戰報）
# ===========================================================================
with tab3:
    st.markdown(
        '<div class="section-title">金字塔分批建倉與爆倉壓力測試（選擇多單／空單 → 自動連動 AI 盤後戰報分析）</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="plain-hint">💡 操作方式：先決定你這波要試算「做多（多單）」還是「做空（空單）」，下方掛單與壓力測試會自動對應方向，切換到 Tab 4 生成 AI 戰報時會直接依此方向幫你做風控體檢！</div>',
        unsafe_allow_html=True,
    )

    dir_choice = st.radio(
        "請選擇本次試算與 AI 分析的操作方向",
        options=["📈 做多（多單分批承接）", "📉 做空（空單分批佈局）"],
        index=0 if st.session_state.get("strategy_direction", "多單") == "多單" else 1,
        horizontal=True,
        key="tab3_direction_radio",
    )
    is_long_mode = dir_choice.startswith("📈")
    active_dir_short = "多單" if is_long_mode else "空單"
    active_dir_char = "多" if is_long_mode else "空"
    st.session_state["strategy_direction"] = active_dir_short

    cfg_col1, cfg_col2 = st.columns([1.0, 1.65])

    with cfg_col1:
        account_capital = st.number_input(
            "帳戶總資金 (NT$)",
            min_value=50_000,
            max_value=500_000_000,
            value=1_000_000,
            step=50_000,
            format="%d",
            help="你放在期貨保證金專戶裡的總現金。",
        )

        with st.expander("⚙️ 手動調整 2026/12 期交所保證金參數", expanded=False):
            custom_specs = copy.deepcopy(DEFAULT_MARGIN_SPECS)
            for code in ("TX", "MTX", "TMF"):
                st.markdown(f"**{custom_specs[code]['name']}**")
                mc1, mc2, mc3 = st.columns(3)
                custom_specs[code]["multiplier"] = mc1.number_input(
                    f"{code} 乘數",
                    value=int(custom_specs[code]["multiplier"]),
                    min_value=1,
                    step=10,
                    key=f"mult_{code}",
                )
                custom_specs[code]["initial_margin"] = mc2.number_input(
                    f"{code} 原始保證金",
                    value=int(custom_specs[code]["initial_margin"]),
                    min_value=1_000,
                    step=1_000,
                    key=f"init_{code}",
                )
                custom_specs[code]["maintenance_margin"] = mc3.number_input(
                    f"{code} 維持保證金",
                    value=int(custom_specs[code]["maintenance_margin"]),
                    min_value=1_000,
                    step=1_000,
                    key=f"maint_{code}",
                )

        st.caption(
            f"現行保證金：大台 TX `200元/點・原始 {int(custom_specs['TX']['initial_margin']):,}` ｜ "
            f"小台 MTX `50元/點・原始 {int(custom_specs['MTX']['initial_margin']):,}` ｜ "
            f"微台 TMF `10元/點・原始 {int(custom_specs['TMF']['initial_margin']):,}`"
        )

    with cfg_col2:
        st.caption(f"金字塔分批掛單表（目前全數為【{active_dir_short}】；可雙擊改點位、口數、商品或增刪列）")
        if is_long_mode:
            default_orders_df = pd.DataFrame(
                [
                    {"商品": "TMF", "掛單點位": 35300.0, "口數": 2},
                    {"商品": "TMF", "掛單點位": 34300.0, "口數": 3},
                    {"商品": "TMF", "掛單點位": 33500.0, "口數": 5},
                ]
            )
            editor_key = "pyramid_orders_long"
        else:
            base_short = round(live_ref_price / 100.0) * 100.0
            default_orders_df = pd.DataFrame(
                [
                    {"商品": "TMF", "掛單點位": float(base_short + 300), "口數": 2},
                    {"商品": "TMF", "掛單點位": float(base_short + 1000), "口數": 3},
                    {"商品": "TMF", "掛單點位": float(base_short + 1800), "口數": 5},
                ]
            )
            editor_key = "pyramid_orders_short"

        edited_orders = st.data_editor(
            default_orders_df,
            width="stretch",
            num_rows="dynamic",
            hide_index=True,
            column_config={
                "商品": st.column_config.SelectboxColumn("商品", options=["TMF", "MTX", "TX"], required=True),
                "掛單點位": st.column_config.NumberColumn("掛單點位", min_value=1000.0, max_value=100000.0, step=50.0, format="%.0f", required=True),
                "口數": st.column_config.NumberColumn("口數", min_value=1, max_value=1000, step=1, format="%d", required=True),
            },
            key=editor_key,
        )

    orders_payload = [
        {
            "contract": r["商品"],
            "price": r["掛單點位"],
            "qty": r["口數"],
            "direction": active_dir_char,
        }
        for _, r in edited_orders.dropna().iterrows()
    ]

    risk_res = calc_pyramid_risk(
        account_capital=float(account_capital),
        orders=orders_payload,
        margin_specs=custom_specs,
        reference_price=live_ref_price,
        stress_drops=DEFAULT_STRESS_DROPS,
    )

    if not risk_res.get("valid"):
        st.warning(risk_res.get("error", "請輸入有效掛單資料。"))
    else:
        st.session_state["latest_pyramid_risk"] = risk_res

        if not risk_res["can_open_all"]:
            st.error(
                f"⚠️ 帳戶總資金 {account_capital:,.0f} 元低於總原始保證金 {risk_res['total_initial_margin']:,.0f} 元，"
                f"資金缺口 {risk_res['total_initial_margin'] - account_capital:,.0f} 元，無法全數建立此組部位！"
            )

        p1, p2, p3, p4 = st.columns(4)
        with p1:
            render_kpi_card(
                label=f"綜合建倉均價（{active_dir_short}）",
                value=f"{risk_res['avg_entry_price']:,.1f}",
                value_color=CYAN,
                sub_html=(
                    f"總口數：<b>{risk_res['total_qty']}</b> 口 ｜ 每跳 1 點損益：<b>NT${risk_res['net_exposure_per_pt']:+,.0f}</b><br>"
                    f"最新即時參考價：<b>{live_ref_price:,.0f}</b>（試算損益 {risk_res['pnl_at_ref']:+,.0f} 元）"
                ),
                plain_text="全數成交後的平均成本，指數每波動 100 點影響 "
                f"{abs(risk_res['net_exposure_per_pt']) * 100:,.0f} 元",
            )
        with p2:
            lev = risk_res["actual_leverage"]
            lev_color = UP_COLOR if lev >= 6 else (AMBER if lev >= 3.5 else DOWN_COLOR)
            lev_plain = (
                "槓桿超過 6 倍偏高，急殺／急軋極易觸發追繳！"
                if lev >= 6
                else ("槓桿中等（3.5~6 倍），須嚴格留好備用保證金" if lev >= 3.5 else "槓桿低於 3.5 倍，防禦空間相對健康")
            )
            render_kpi_card(
                label="合約總值與實際槓桿",
                value=f"{lev:.2f} 倍",
                value_color=lev_color,
                sub_html=(
                    f"合約名目總值：<b>NT${risk_res['total_notional']:,.0f}</b><br>"
                    f"原始保：<b>NT${risk_res['total_initial_margin']:,.0f}</b> ｜ 維持保：<b>NT${risk_res['total_maintenance_margin']:,.0f}</b>"
                ),
                plain_text=lev_plain,
            )
        with p3:
            mc_px = risk_res["margin_call_price"]
            mc_dist = risk_res["pts_to_margin_call"]
            mc_verb = "跌到" if is_long_mode else "漲到"
            render_kpi_card(
                label="盤後追繳點位（補錢警報線）",
                value=f"{mc_px:,.1f}" if mc_px is not None else "—",
                value_color=ORANGE,
                sub_html=(
                    f"距均價安全空間：<b>{mc_dist:,.0f} 點</b><br>初始風險指標：<b>{risk_res['initial_risk_ratio_pct']:.1f}%</b>"
                    if mc_dist is not None
                    else "淨曝險為 0"
                ),
                plain_text=f"{mc_verb}這價位時，收盤後券商會發追繳通知要求補錢",
                badge_text="🟠 權益數 < 維持保證金",
                badge_bg="rgba(251, 146, 60, 0.16)",
                badge_fg=ORANGE,
            )
        with p4:
            liq_px = risk_res["liquidation_price"]
            liq_dist = risk_res["pts_to_liquidation"]
            liq_verb = "跌到" if is_long_mode else "漲到"
            render_kpi_card(
                label="盤中強制砍倉點位（斷頭紅線）",
                value=f"{liq_px:,.1f}" if liq_px is not None else "—",
                value_color=UP_COLOR,
                sub_html=(
                    f"距均價極限緩衝：<b>{liq_dist:,.0f} 點</b><br>25% 門檻權益：<b>NT${risk_res['total_initial_margin']*0.25:,.0f}</b>"
                    if liq_dist is not None
                    else "淨曝險為 0"
                ),
                plain_text=f"盤中{liq_verb}這裡，券商會直接幫你市價強制平倉斷頭！",
                badge_text="🔴 風險指標 < 25% 代為沖銷",
                badge_bg="rgba(255, 77, 109, 0.18)",
                badge_fg="#FF6B86",
            )

        st.markdown(
            f'<div class="section-title">水位視覺化：台指期「全」走勢 vs 【{active_dir_short}】均價線・追繳線・砍倉線</div>',
            unsafe_allow_html=True,
        )

        recent_30 = master_full.tail(30).reset_index(drop=True)
        fig_risk = go.Figure()
        fig_risk.add_trace(
            go.Scatter(
                x=recent_30["trade_date"],
                y=recent_30["all_close"],
                mode="lines",
                name="台指期「全」收盤走勢（近30日）",
                line=dict(color="#E2E8F0", width=2.2),
            )
        )

        n_legs = len(risk_res["legs"])
        dates_tail = list(recent_30["trade_date"])
        for idx, leg in enumerate(risk_res["legs"], 1):
            x_idx = max(0, len(dates_tail) - 1 - (n_legs - idx) * 2)
            fig_risk.add_trace(
                go.Scatter(
                    x=[dates_tail[x_idx]],
                    y=[leg["price"]],
                    mode="markers",
                    name=f"掛單 #{idx}: {leg['contract']} {leg['direction_label']}{leg['qty']}口 @ {leg['price']:,.0f}",
                    marker=dict(size=11, symbol="diamond", color=PURPLE, line=dict(width=1.5, color="#F8FAFC")),
                    hovertemplate=f"掛單 #{idx} ({leg['contract']} {leg['direction_label']}{leg['qty']}口)<br>點位: {leg['price']:,.0f}<extra></extra>",
                )
            )

        if live_active:
            fig_risk.add_hline(
                y=live_ref_price,
                line_color=PURPLE,
                line_width=1.8,
                line_dash="dashdot",
                annotation_text=f"⚡ 即時價 {live_ref_price:,.0f}",
                annotation_position="top right",
                annotation_font_color=PURPLE,
            )

        fig_risk.add_hline(
            y=risk_res["avg_entry_price"],
            line_color=CYAN,
            line_width=2.4,
            annotation_text=f"綜合均價線 {risk_res['avg_entry_price']:,.1f}",
            annotation_position="top left",
            annotation_font_color=CYAN,
        )
        mc_sign_txt = "-" if is_long_mode else "+"
        if risk_res["margin_call_price"] is not None:
            fig_risk.add_hline(
                y=risk_res["margin_call_price"],
                line_color=ORANGE,
                line_width=2.2,
                line_dash="dash",
                annotation_text=f"盤後追繳線 {risk_res['margin_call_price']:,.1f} ({mc_sign_txt}{risk_res['pts_to_margin_call']:,.0f}點)",
                annotation_position="bottom left" if is_long_mode else "top left",
                annotation_font_color=ORANGE,
            )
        if risk_res["liquidation_price"] is not None:
            fig_risk.add_hline(
                y=risk_res["liquidation_price"],
                line_color=UP_COLOR,
                line_width=2.4,
                line_dash="dot",
                annotation_text=f"盤中 25% 砍倉線 {risk_res['liquidation_price']:,.1f} ({mc_sign_txt}{risk_res['pts_to_liquidation']:,.0f}點)",
                annotation_position="bottom right" if is_long_mode else "top right",
                annotation_font_color=UP_COLOR,
            )

        key_prices = list(recent_30["all_close"].dropna().values) + [
            leg["price"] for leg in risk_res["legs"]
        ] + [risk_res["avg_entry_price"], live_ref_price]
        if risk_res["margin_call_price"] is not None:
            key_prices.append(risk_res["margin_call_price"])
        if risk_res["liquidation_price"] is not None:
            key_prices.append(risk_res["liquidation_price"])
        y_min, y_max = min(key_prices), max(key_prices)
        y_pad = max(600.0, (y_max - y_min) * 0.12)

        apply_quant_layout(fig_risk, height=440)
        fig_risk.update_yaxes(title_text="指數點位", range=[y_min - y_pad, y_max + y_pad])
        st.plotly_chart(fig_risk, width="stretch", theme=None)

        stress_title = (
            "極端跳空下跌壓力測試表（多單抗跌模擬）"
            if is_long_mode
            else "極端跳空大漲軋空壓力測試表（空單抗軋模擬）"
        )
        st.markdown(f'<div class="section-title">{stress_title}</div>', unsafe_allow_html=True)
        stress_display = risk_res["stress_df"].drop(columns=["_color"]).copy()
        stress_display["模擬指數點位"] = stress_display["模擬指數點位"].map(lambda x: f"{x:,.1f}")
        stress_display["試算損益(元)"] = stress_display["試算損益(元)"].map(lambda x: f"{x:+,.0f}")
        stress_display["試算權益數(元)"] = stress_display["試算權益數(元)"].map(lambda x: f"{x:,.0f}")
        stress_display["風險指標(%)"] = stress_display["風險指標(%)"].map(lambda x: f"{x:.2f}%")
        stress_display["需補繳金額(元)"] = stress_display["需補繳金額(元)"].map(lambda x: f"{x:,.0f}" if x > 0 else "—")
        stress_display = stress_display.rename(
            columns={
                "跳空衝擊(點)": "反向跳空",
                "模擬指數點位": "模擬點位",
                "試算損益(元)": "試算損益",
                "試算權益數(元)": "試算權益",
                "風險指標(%)": "風險指標",
                "需補繳金額(元)": "補繳金額",
                "風控燈號": "風控燈號",
            }
        )
        st.dataframe(stress_display, width="stretch", hide_index=True)


# ===========================================================================
# TAB 4: AI 盤後戰報 (統一 Gemini 4 Neon + 永遠啟用即時美股／新聞／夜盤聯網)
# ===========================================================================
with tab4:
    st.markdown(
        '<div class="section-title">🇺🇸 即時全球連動市場行情（美股・台積電 ADR・VIX・美債・台幣匯率）</div>',
        unsafe_allow_html=True,
    )

    macro_bundle = load_cached_macro()
    quotes_list = macro_bundle.get("quotes", [])
    if quotes_list:
        q_row1 = st.columns(4)
        q_row2 = st.columns(4)
        for idx, q in enumerate(quotes_list[:8]):
            col_slot = q_row1[idx] if idx < 4 else q_row2[idx - 4]
            with col_slot:
                if q.get("ok"):
                    chg_pct = float(q["change_pct"]) if q.get("change_pct") is not None else 0.0
                    unit = "%" if q["kind"] == "rate" else ""
                    q_color = UP_COLOR if chg_pct > 0 else (DOWN_COLOR if chg_pct < 0 else TEXT_COLOR)
                    render_kpi_card(
                        label=q["label"],
                        value=f"{q['price']:,.2f}{unit}",
                        value_color=q_color,
                        sub_html=f"漲跌幅：<b>{chg_pct:+.2f}%</b> ｜ 更新：{q['as_of']}",
                        plain_text=_us_quote_plain_hint(q["symbol"], float(q["price"]), chg_pct),
                    )
                else:
                    render_kpi_card(
                        label=q["label"],
                        value="暫無報價",
                        value_color=MUTED_TEXT,
                        sub_html="稍後自動重試",
                    )

    st.markdown(
        '<div class="section-title">🤖 Gemini 4 Neon 盤後白話戰報（永遠聯網美股／新聞／台指夜盤）</div>',
        unsafe_allow_html=True,
    )

    cur_dir = st.session_state.get("strategy_direction", "多單")
    ai_bar1, ai_bar2 = st.columns([1.8, 1.2])
    with ai_bar1:
        st.markdown(
            f"<div style='background:#111829;border:1px solid #1E2A42;border-radius:10px;padding:0.65rem 0.9rem;font-size:0.86rem;'>"
            f"🎯 <b>目前連動分析方向：</b>"
            f"<span style='color:{UP_COLOR if cur_dir == '多單' else DOWN_COLOR};font-weight:700;'>"
            f"{'📈 多單策略（做多）' if cur_dir == '多單' else '📉 空單策略（做空）'}</span>"
            f"&nbsp;｜&nbsp; <b>AI 引擎：</b><code>{DEFAULT_GEMINI_MODEL}</code>（自動聯網即時美股＋新聞＋夜盤）<br>"
            f"<span style='font-size:0.77rem;color:#94A3B8;'>💡 若想切換「多單／空單」風控視角，直接到「🛡️ 金字塔多空風控」切換後再按右側按鈕重新生成即可。</span>"
            f"</div>",
            unsafe_allow_html=True,
        )
    with ai_bar2:
        st.markdown("<div style='height:0.25rem;'></div>", unsafe_allow_html=True)
        run_brief_btn = st.button(
            f"✨ 生成【{cur_dir}】即時 AI 盤後戰報",
            type="primary",
            width="stretch",
            disabled=not bool(active_gemini_key),
        )

    if not active_gemini_key:
        st.info(
            "尚未偵測到 `GEMINI_API_KEY`。請於左側欄輸入您的 Google AI Studio API Key，"
            "或在 Streamlit Cloud 的 **App Settings → Secrets** 填入 `GEMINI_API_KEY = \"...\"`。"
        )

    if run_brief_btn and active_gemini_key:
        with st.spinner(f"正在抓最新台指夜盤、美股行情與財經新聞，並呼叫 {DEFAULT_GEMINI_MODEL} 產出【{cur_dir}】白話戰報..."):
            try:
                fresh_macro = fetch_live_macro_bundle()
                fresh_live_tx = fetch_taifex_live_tx_quote()
                ai_res = generate_daily_ai_brief(
                    master_full,
                    safety_eval,
                    api_key=active_gemini_key,
                    strategy_direction=cur_dir,
                    pyramid_risk=st.session_state.get("latest_pyramid_risk"),
                    macro_bundle=fresh_macro,
                    live_tx_quote=fresh_live_tx,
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
                st.success(f"AI 戰報已更新（{ai_res['model']}，引用 `{len(ai_res['sources'])}` 筆即時來源）。")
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
            f"<div style='display:flex;flex-wrap:wrap;gap:0.55rem;margin:0.45rem 0 0.75rem 0;'>"
            f"<span class='badge' style='background:rgba(0,212,170,0.14);color:#00D4AA;'>資料日：{cached_brief['trade_date']}</span>"
            f"<span class='badge' style='background:rgba(56,189,248,0.14);color:#38BDF8;'>引擎：{cached_brief['model']}</span>"
            f"<span class='badge' style='background:rgba(148,163,184,0.14);color:#CBD5E1;'>產出時間：{cached_brief['created_at']}</span>"
            f"<span class='badge' style='background:rgba(245,158,11,0.14);color:#FBBF24;'>聯網引用來源：{len(brief_sources)} 筆</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            st.markdown(cached_brief["markdown"])

        if brief_queries or brief_sources:
            with st.expander(f"🔍 檢視本次即時聯網來源（台指夜盤＋美股＋新聞共 {len(brief_sources)} 筆）", expanded=False):
                if brief_queries:
                    st.markdown("**聯網來源模組：**")
                    st.markdown(" ｜ ".join([f"`{q}`" for q in brief_queries]))
                if brief_sources:
                    st.markdown("**即時財經頭條來源：**")
                    for idx, src in enumerate(brief_sources, 1):
                        title = src.get("title") or src.get("url")
                        url = src.get("url") or ""
                        if url:
                            st.markdown(f"{idx}. [{title}]({url})")
    else:
        st.info("目前尚無快取的 AI 戰報，請點擊上方按鈕立即生成。")

    st.divider()
    st.markdown('<div class="section-title">💬 AI 量化幕僚即時追問（永遠連動台指夜盤＋美股＋最新籌碼）</div>', unsafe_allow_html=True)

    if "ai_chat_history" not in st.session_state:
        st.session_state["ai_chat_history"] = []

    qp1, qp2, qp3 = st.columns(3)
    quick_question = None
    if qp1.button("🌙 解讀目前台指夜盤＋美股費半影響", width="stretch", disabled=not bool(active_gemini_key)):
        quick_question = "請用白話解讀目前台指期夜盤最新走勢、美股費半／台積電 ADR 與重要財經新聞，評估明天台指開盤容易跳空開高還是開低？"
    if qp2.button(f"🛡️ 幫我體檢目前的【{cur_dir}】風控安全嗎？", width="stretch", disabled=not bool(active_gemini_key)):
        quick_question = f"我目前打算操作【{cur_dir}】，請結合台指期「全」走勢、外資 VWAP 成本與我在金字塔風控試算出的均價／追繳／砍倉水位，用白話告訴我這組部位安不安全、最該注意什麼風險？"
    if qp3.button("🔄 用白話整理近 5 日外資與散戶籌碼變化", width="stretch", disabled=not bool(active_gemini_key)):
        quick_question = "請用最淺顯的白話，幫我整理近 5 天外資淨空單、微台散戶多空比與融資餘額近 5 日清洗幅度有沒有出現反轉訊號？"

    custom_q = st.chat_input(
        "直接用白話提問（例如：現在適合進場嗎？今晚有什麼美股消息要小心？）",
        disabled=not bool(active_gemini_key),
    )
    active_question = quick_question or custom_q

    if active_question and active_gemini_key:
        st.session_state["ai_chat_history"].append({"role": "user", "content": active_question, "sources": []})
        with st.spinner("AI 幕僚正在綜合即時台指夜盤、美股新聞與官方籌碼..."):
            try:
                prev_id = st.session_state.get("ai_chat_interaction_id")
                ans = ask_ai_followup(
                    question=active_question,
                    master_df=master_full,
                    safety_eval=safety_eval,
                    api_key=active_gemini_key,
                    previous_interaction_id=prev_id,
                    strategy_direction=cur_dir,
                    pyramid_risk=st.session_state.get("latest_pyramid_risk"),
                    macro_bundle=macro_bundle,
                    live_tx_quote=live_tx,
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
