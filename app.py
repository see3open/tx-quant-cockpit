"""TX Quant Cockpit — 台指期籌碼分析與保證金風控戰情室 (Streamlit Dark Mode)."""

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
    SUPPORTED_GEMINI_MODELS,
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
from core.fetcher import sync_market_data
from core.us_market import fetch_live_macro_bundle

# ---------------------------------------------------------------------------
# Page Config & Dark Quant CSS
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="TX Quant Cockpit｜台指期籌碼與保證金風控戰情室",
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
    padding: 0.4rem 0 1rem 0;
    border-bottom: 1px solid #1E293B;
    margin-bottom: 1.1rem;
}

.cockpit-title {
    font-size: 1.65rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #F8FAFC;
    margin: 0;
}

.cockpit-sub {
    font-size: 0.86rem;
    color: #94A3B8;
    margin-top: 0.25rem;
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

.kpi-card {
    background: linear-gradient(160deg, #131B2E 0%, #0F1626 100%);
    border: 1px solid #1F2D46;
    border-radius: 12px;
    padding: 1rem 1.15rem;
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
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 0.45rem;
}

.kpi-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: clamp(1.08rem, 1.32vw, 1.48rem);
    font-weight: 700;
    line-height: 1.2;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
    margin-bottom: 0.4rem;
}

.kpi-sub {
    font-size: 0.8rem;
    color: #CBD5E1;
    line-height: 1.45;
    font-variant-numeric: tabular-nums;
}

.badge {
    display: inline-block;
    padding: 0.14rem 0.52rem;
    border-radius: 6px;
    font-size: 0.74rem;
    font-weight: 600;
    margin-top: 0.25rem;
}

.section-title {
    font-size: 1.05rem;
    font-weight: 600;
    color: #F1F5F9;
    margin: 0.85rem 0 0.55rem 0;
    padding-left: 0.6rem;
    border-left: 3px solid #00D4AA;
}

.factor-box {
    background: #111829;
    border: 1px solid #1E2A42;
    border-radius: 10px;
    padding: 0.75rem 0.9rem;
    margin-bottom: 0.55rem;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 0.4rem;
    background-color: #101726;
    padding: 0.3rem;
    border-radius: 10px;
    border: 1px solid #1E293B;
}

.stTabs [data-baseweb="tab"] {
    height: 40px;
    border-radius: 8px;
    padding: 0 1.1rem;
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


def _fmt_num(val: Any, fmt: str = ",.2f", suffix: str = "", fallback: str = "待公布") -> str:
    if val is None or pd.isna(val):
        return fallback
    return f"{float(val):{fmt}}{suffix}"


def _fmt_int(val: Any, signed: bool = False, fallback: str = "0") -> str:
    if val is None or pd.isna(val):
        return fallback
    return f"{int(round(float(val))):+,}" if signed else f"{int(round(float(val))):,}"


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
    badge_text: str | None = None,
    badge_bg: str = "rgba(56, 189, 248, 0.16)",
    badge_fg: str = "#38BDF8",
) -> None:
    badge_html = (
        f'<span class="badge" style="background:{badge_bg};color:{badge_fg};">{badge_text}</span>'
        if badge_text
        else ""
    )
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value" style="color:{value_color};">{value}</div>
            <div class="kpi-sub">{sub_html}</div>
            {badge_html}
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


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------

master_base, raw_dataset, db_summary = load_cached_data()

all_dates = list(master_base["trade_date"]) if not master_base.empty else []

with st.sidebar:
    st.markdown("### 📡 TX Quant Cockpit")
    st.caption("台指期籌碼分析與保證金風控戰情室")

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

    cost_anchor_option = st.selectbox(
        "外資成本推算起算基準",
        options=["近 60 交易日", "近 20 交易日（近月結算週期）", "全部已收錄區間", "自訂起算交易日"],
        index=0,
        help="外資長期維持淨空單時，起算點會影響移動加權成本基準。可切換近 60 日波段成本或近 20 日結算週期成本。",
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
    st.markdown("#### 🤖 Gemini AI 連線")
    env_gemini_key = resolve_gemini_api_key()
    if env_gemini_key:
        st.caption("✅ 已載入 `GEMINI_API_KEY`（Secrets / 環境變數）")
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
    st.caption("資料來源：臺灣期貨交易所 (TAIFEX) & 臺灣證券交易所 (TWSE) 官方公開數據。")

# Guard if empty
if master_base.empty:
    st.error("本地資料庫尚無資料，請於左側欄點擊「🔄 一鍵增量更新官方最新數據」或於終端機執行 `python daily_update.py`。")
    st.stop()

master_full, _, _ = load_cached_data(cost_start_date=selected_cost_start)
view_df = master_full.copy().reset_index(drop=True)

latest = master_full.iloc[-1]
prev = master_full.iloc[-2] if len(master_full) >= 2 else latest

safety_eval = evaluate_dip_safety_row(
    bias_pct=latest.get("taiex_bias_20d_pct"),
    margin_5d_pct=latest.get("margin_5d_chg_pct"),
    tmf_ratio_pct=latest.get("tmf_retail_ratio_pct"),
    foreign_oi_3d_chg=latest.get("foreign_oi_3d_chg"),
)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.markdown(
    f"""
    <div class="cockpit-header">
        <div>
            <h1 class="cockpit-title">TX Quant Cockpit｜台指期籌碼與保證金風控戰情室</h1>
            <div class="cockpit-sub">
                TAIFEX × TWSE 官方真實籌碼驅動・外資雙版本成本線・微台／小台散戶反指標・金字塔壓力測試
            </div>
        </div>
        <div class="live-pill">● 最新資料日 {latest['trade_date']} ｜ 近月 TX {latest['front_month']}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 Tab 1｜總覽戰情室",
        "🧭 Tab 2｜散戶反指標與融資斷頭追蹤",
        "🛡️ Tab 3｜金字塔掛單與爆倉壓力測試",
        "🤖 Tab 4｜AI 盤後戰報與美股聯防",
    ]
)

# ===========================================================================
# TAB 1: 總覽戰情室
# ===========================================================================
with tab1:
    k1, k2, k3, k4 = st.columns(4)

    # KPI 1: 外資淨空單與成本
    net_oi = int(latest["net_oi"])
    oi_chg = int(latest["net_oi_change"])
    oi_color = DOWN_COLOR if net_oi < 0 else UP_COLOR
    with k1:
        render_kpi_card(
            label="外資大台未平倉淨口數與成本",
            value=f"{net_oi:+,} 口",
            value_color=oi_color,
            sub_html=(
                f"單日變化：<b>{oi_chg:+,}</b> 口 ｜ 近 3 日：<b>{latest['foreign_oi_3d_chg']:+,.0f}</b> 口<br>"
                f"收盤成本：<b>{latest['avg_cost_close']:,.1f}</b> ｜ VWAP 成本：<b>{latest['avg_cost_vwap']:,.1f}</b><br>"
                f"未實現(VWAP)：<b>{latest['unrealized_billion_vwap']:+.2f} 億</b>（緩衝 {latest['buffer_pts_vwap']:+.0f} 點）"
            ),
            badge_text="空方強勢壓盤" if net_oi < -40000 else ("偏空避險" if net_oi < 0 else "偏多佈局"),
            badge_bg="rgba(255, 77, 109, 0.16)" if net_oi < 0 else "rgba(0, 212, 170, 0.16)",
            badge_fg="#FF6B86" if net_oi < 0 else "#00D4AA",
        )

    # KPI 2: 微台散戶多空比
    tmf_ratio = float(latest["tmf_retail_ratio_pct"]) if pd.notna(latest["tmf_retail_ratio_pct"]) else 0.0
    mtx_ratio = float(latest["mtx_retail_ratio_pct"]) if pd.notna(latest["mtx_retail_ratio_pct"]) else 0.0
    tmf_color = UP_COLOR if tmf_ratio > 40 else (AMBER if tmf_ratio > 20 else DOWN_COLOR)
    tmf_badge = (
        "⚠️ 散戶過度接刀 (>40%)" if tmf_ratio > 40 else ("✅ 散戶翻空反指標 (<0%)" if tmf_ratio < 0 else "散戶籌碼中性")
    )
    with k2:
        render_kpi_card(
            label="微台 (TMF) 散戶多空比",
            value=_fmt_num(latest["tmf_retail_ratio_pct"], "+.2f", "%"),
            value_color=tmf_color,
            sub_html=(
                f"微台散戶淨單：<b>{_fmt_int(latest['tmf_retail_net_oi'], signed=True)}</b> 口 / 總 OI {_fmt_int(latest['tmf_total_oi'])}<br>"
                f"小台 (MTX) 散戶比：<b>{_fmt_num(latest['mtx_retail_ratio_pct'], '+.2f', '%')}</b>（淨單 {_fmt_int(latest['mtx_retail_net_oi'], signed=True)} 口）<br>"
                f"全市場大台總 OI：<b>{_fmt_int(latest['total_oi'])}</b> 口"
            ),
            badge_text=tmf_badge,
            badge_bg="rgba(255, 77, 109, 0.18)" if tmf_ratio > 40 else ("rgba(0, 212, 170, 0.16)" if tmf_ratio < 0 else "rgba(245, 158, 11, 0.16)"),
            badge_fg="#FF6B86" if tmf_ratio > 40 else ("#00D4AA" if tmf_ratio < 0 else "#FBBF24"),
        )

    # KPI 3: 期現貨正逆價差
    basis_pts = float(latest["basis_pts"]) if pd.notna(latest["basis_pts"]) else 0.0
    basis_color = UP_COLOR if basis_pts > 0 else DOWN_COLOR
    rollover_pct = (
        (float(latest["next_oi"]) / float(latest["total_oi"]) * 100.0)
        if pd.notna(latest["total_oi"]) and float(latest["total_oi"]) > 0
        else 0.0
    )
    spread_next_front = (
        float(latest["next_close"]) - float(latest["front_close"])
        if pd.notna(latest["next_close"]) and pd.notna(latest["front_close"])
        else np.nan
    )
    with k3:
        render_kpi_card(
            label="期現貨正逆價差與轉倉進度",
            value=_fmt_num(latest["basis_pts"], "+.2f", " 點"),
            value_color=basis_color,
            sub_html=(
                f"台指近月 ({latest['front_month']})：<b>{_fmt_num(latest['front_close'], ',.0f')}</b> ｜ 加權：<b>{_fmt_num(latest['taiex_close'], ',.2f')}</b><br>"
                f"次月契約 ({latest['next_month']})：<b>{_fmt_num(latest['next_close'], ',.0f')}</b>（價差 {_fmt_num(spread_next_front, '+.0f')}）<br>"
                f"次月 OI 佔比：<b>{rollover_pct:.1f}%</b>（次月 {_fmt_int(latest['next_oi'])} / 近月 {_fmt_int(latest['front_oi'])}）"
            ),
            badge_text="正價差（期強於現）" if basis_pts > 0 else "逆價差（空方貼水）",
            badge_bg="rgba(255, 83, 112, 0.16)" if basis_pts > 0 else "rgba(0, 212, 170, 0.16)",
            badge_fg="#FF6B86" if basis_pts > 0 else "#00D4AA",
        )

    # KPI 4: 左側抄底安全評分
    with k4:
        render_kpi_card(
            label="左側抄底安全評分 (0~100)",
            value=f"{safety_eval['score_total']:.1f} 分",
            value_color=safety_eval["signal_color"],
            sub_html=(
                f"20MA 乖離：<b>{_fmt_num(latest['taiex_bias_20d_pct'], '+.2f', '%')}</b>（{safety_eval['score_bias']}/30）<br>"
                f"融資 5 日：<b>{_fmt_num(latest['margin_5d_chg_pct'], '+.2f', '%', fallback='20:00後公布')}</b>（{safety_eval['score_margin']}/25）<br>"
                f"微台散戶（{safety_eval['score_retail']}/25）｜ 外資回補（{safety_eval['score_foreign']}/20）"
            ),
            badge_text=safety_eval["signal_label"],
            badge_bg="rgba(148, 163, 184, 0.14)",
            badge_fg=safety_eval["signal_color"],
        )

    st.markdown('<div class="section-title">台指期 K 線 vs 外資持倉成本線（雙版本對照）與未實現損益緩衝區間</div>', unsafe_allow_html=True)

    # Chart 1: 2-row Subplot (Row 1: TX Candlestick + Foreign Cost A/B + Buffer Band; Row 2: Foreign Net OI + Unrealized/Realized PnL)
    fig_main = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        row_heights=[0.68, 0.32],
        specs=[[{"secondary_y": False}], [{"secondary_y": True}]],
    )

    # Determine active cost line for buffer shading
    use_vwap_band = cost_display_mode != "僅顯示版本 A（收盤加權）"
    band_cost_col = "avg_cost_vwap" if use_vwap_band else "avg_cost_close"
    band_label = "VWAP 成本緩衝區間" if use_vwap_band else "收盤成本緩衝區間"

    # Buffer shaded band between TX Close and Foreign Avg Cost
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
            y=view_df["front_close"],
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

    # TX Front-Month Candlestick
    fig_main.add_trace(
        go.Candlestick(
            x=view_df["trade_date"],
            open=view_df["front_open"],
            high=view_df["front_high"],
            low=view_df["front_low"],
            close=view_df["front_close"],
            name="台指期近月 K 線",
            increasing=dict(line=dict(color=UP_COLOR, width=1.2), fillcolor=UP_COLOR),
            decreasing=dict(line=dict(color=DOWN_COLOR, width=1.2), fillcolor=DOWN_COLOR),
        ),
        row=1,
        col=1,
    )

    # Version A: Close-weighted foreign cost
    if cost_display_mode in ("雙版本對照（收盤 + 真實 VWAP）", "僅顯示版本 A（收盤加權）"):
        fig_main.add_trace(
            go.Scatter(
                x=view_df["trade_date"],
                y=view_df["avg_cost_close"],
                mode="lines",
                name="外資成本線 A（收盤加權）",
                line=dict(color=CYAN, width=2.2, dash="dash"),
                hovertemplate="成本 A(收盤): %{y:,.2f}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    # Version B: Real TAIFEX VWAP foreign cost
    if cost_display_mode in ("雙版本對照（收盤 + 真實 VWAP）", "僅顯示版本 B（真實 VWAP）"):
        fig_main.add_trace(
            go.Scatter(
                x=view_df["trade_date"],
                y=view_df["avg_cost_vwap"],
                mode="lines",
                name="外資成本線 B（期交所真實 VWAP）",
                line=dict(color=AMBER, width=2.6),
                hovertemplate="成本 B(VWAP): %{y:,.2f}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    # Row 2: Foreign Net OI Bar (Left Y) + Unrealized & Realized PnL (Right Y)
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

    # Bottom row: Dual-cost comparison table + Dip Safety 4-factor breakdown
    col_l, col_r = st.columns([1.15, 1.0])

    with col_l:
        st.markdown('<div class="section-title">外資雙版本持倉成本與損益對照</div>', unsafe_allow_html=True)
        compare_df = pd.DataFrame(
            [
                {
                    "模型版本": "版本 A｜收盤價加權法",
                    "推估成本點位": f"{latest['avg_cost_close']:,.2f}",
                    "緩衝點數": f"{latest['buffer_pts_close']:+.2f}",
                    "未實現損益(億)": f"{latest['unrealized_billion_close']:+.2f}",
                    "已實現損益(億)": f"{latest['realized_billion_close']:+.2f}",
                },
                {
                    "模型版本": "版本 B｜期交所真實 VWAP 法",
                    "推估成本點位": f"{latest['avg_cost_vwap']:,.2f}",
                    "緩衝點數": f"{latest['buffer_pts_vwap']:+.2f}",
                    "未實現損益(億)": f"{latest['unrealized_billion_vwap']:+.2f}",
                    "已實現損益(億)": f"{latest['realized_billion_vwap']:+.2f}",
                },
            ]
        )
        st.dataframe(compare_df, width="stretch", hide_index=True)

        st.caption(
            f"當日外資真實成交均價參考：多方 VWAP `{latest['long_vwap']:,.2f}` ｜ "
            f"空方 VWAP `{latest['short_vwap']:,.2f}` ｜ 綜合 VWAP `{latest['combined_vwap']:,.2f}`"
        )

        # Recent 10 trading days detail
        recent_tx = view_df.tail(10).sort_values("trade_date", ascending=False)[
            [
                "trade_date",
                "front_close",
                "net_oi",
                "net_oi_change",
                "avg_cost_close",
                "avg_cost_vwap",
                "buffer_pts_vwap",
                "unrealized_billion_vwap",
            ]
        ].rename(
            columns={
                "trade_date": "日期",
                "front_close": "近月收盤",
                "net_oi": "外資淨OI",
                "net_oi_change": "日增減",
                "avg_cost_close": "成本A(收盤)",
                "avg_cost_vwap": "成本B(VWAP)",
                "buffer_pts_vwap": "緩衝點數",
                "unrealized_billion_vwap": "未實現(億)",
            }
        )
        st.dataframe(recent_tx, width="stretch", hide_index=True, height=270)

    with col_r:
        st.markdown('<div class="section-title">左側抄底安全評分・四因子診斷</div>', unsafe_allow_html=True)
        for item in safety_eval["breakdown"]:
            pct = min(1.0, max(0.0, float(item["score"]) / float(item["max_score"])))
            bar_color = DOWN_COLOR if pct >= 0.65 else (AMBER if pct >= 0.35 else UP_COLOR)
            st.markdown(
                f"""
                <div class="factor-box">
                    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.3rem;">
                        <span style="font-weight:600;color:#F1F5F9;font-size:0.88rem;">{item['factor']}</span>
                        <span style="font-family:'JetBrains Mono',monospace;font-weight:700;color:{bar_color};font-size:0.88rem;">
                            {item['score']:.1f} / {item['max_score']} 分（現值 {item['raw_value']}）
                        </span>
                    </div>
                    <div style="background:#1E293B;height:6px;border-radius:4px;overflow:hidden;margin-bottom:0.35rem;">
                        <div style="width:{pct*100:.1f}%;height:100%;background:{bar_color};"></div>
                    </div>
                    <div style="font-size:0.78rem;color:#94A3B8;">{item['note']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Dip Safety Score Trend Mini Chart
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
        fig_score.add_hline(y=75, line_dash="dash", line_color=DOWN_COLOR, annotation_text="高勝率佈局 (75)")
        fig_score.add_hline(y=35, line_dash="dash", line_color=UP_COLOR, annotation_text="高風險警戒 (35)")
        apply_quant_layout(fig_score, height=220, title="抄底安全評分歷史軌跡")
        fig_score.update_yaxes(range=[0, 105])
        st.plotly_chart(fig_score, width="stretch", theme=None)


# ===========================================================================
# TAB 2: 散戶反指標與融資斷頭追蹤
# ===========================================================================
with tab2:
    r1, r2, r3, r4 = st.columns(4)
    with r1:
        render_kpi_card(
            label="微台 (TMF) 散戶多空比",
            value=_fmt_num(latest["tmf_retail_ratio_pct"], "+.2f", "%"),
            value_color=UP_COLOR if (pd.notna(latest["tmf_retail_ratio_pct"]) and latest["tmf_retail_ratio_pct"] > 40) else DOWN_COLOR,
            sub_html=f"散戶淨單：<b>{_fmt_int(latest['tmf_retail_net_oi'], signed=True)}</b> 口<br>全市場總 OI：<b>{_fmt_int(latest['tmf_total_oi'])}</b> 口",
        )
    with r2:
        render_kpi_card(
            label="小台 (MTX) 散戶多空比",
            value=_fmt_num(latest["mtx_retail_ratio_pct"], "+.2f", "%"),
            value_color=UP_COLOR if (pd.notna(latest["mtx_retail_ratio_pct"]) and latest["mtx_retail_ratio_pct"] > 25) else CYAN,
            sub_html=f"散戶淨單：<b>{_fmt_int(latest['mtx_retail_net_oi'], signed=True)}</b> 口<br>全市場總 OI：<b>{_fmt_int(latest['mtx_total_oi'])}</b> 口",
        )
    with r3:
        valid_mg = master_full.dropna(subset=["margin_balance_billion"])
        mg_row = valid_mg.iloc[-1] if not valid_mg.empty else latest
        mg_is_today = pd.notna(latest["margin_balance_billion"])
        m5_pct = float(mg_row["margin_5d_chg_pct"]) if pd.notna(mg_row.get("margin_5d_chg_pct")) else 0.0
        m5_b = float(mg_row["margin_5d_chg_billion"]) if pd.notna(mg_row.get("margin_5d_chg_billion")) else 0.0
        mg_note = "" if mg_is_today else f"（{mg_row['trade_date']}，今日待公布）"
        render_kpi_card(
            label=f"大盤融資餘額{mg_note}",
            value=_fmt_num(mg_row.get("margin_balance_billion"), ",.2f", " 億"),
            value_color=DOWN_COLOR if m5_pct < 0 else UP_COLOR,
            sub_html=f"單日增減：<b>{_fmt_num(mg_row.get('margin_change_billion'), '+.2f', ' 億')}</b><br>近 5 日清洗：<b>{m5_b:+.2f} 億 ({m5_pct:+.2f}%)</b>",
        )
    with r4:
        spot_f = float(latest["spot_foreign_net_b"]) if pd.notna(latest.get("spot_foreign_net_b")) else 0.0
        spot_t = float(latest["spot_total_net_b"]) if pd.notna(latest.get("spot_total_net_b")) else 0.0
        render_kpi_card(
            label="證交所三大法人現貨買賣超",
            value=_fmt_num(latest.get("spot_total_net_b"), "+.2f", " 億"),
            value_color=UP_COLOR if spot_t > 0 else DOWN_COLOR,
            sub_html=f"外資現貨：<b>{_fmt_num(latest.get('spot_foreign_net_b'), '+.2f', ' 億')}</b><br>大盤成交值：<b>{_fmt_num(latest.get('trade_value_billion'), ',.1f', ' 億')}</b>",
        )

    st.markdown('<div class="section-title">台指期收盤價 vs 微台 (TMF) / 小台 (MTX) 散戶多空比（反指標追蹤）</div>', unsafe_allow_html=True)

    fig_retail = make_subplots(specs=[[{"secondary_y": True}]])
    fig_retail.add_trace(
        go.Bar(
            x=view_df["trade_date"],
            y=view_df["tmf_retail_ratio_pct"],
            name="微台 (TMF) 散戶多空比 (%)",
            marker_color=[UP_COLOR if v > 40 else (ORANGE if v > 0 else DOWN_COLOR) for v in view_df["tmf_retail_ratio_pct"]],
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
            name="台指期近月收盤價",
            line=dict(color="#F8FAFC", width=2.6),
            hovertemplate="台指收盤: %{y:,.0f}<extra></extra>",
        ),
        secondary_y=False,
    )
    fig_retail.add_hline(y=40, line_dash="dash", line_color=UP_COLOR, secondary_y=True, annotation_text="+40% 散戶過熱接刀線")
    fig_retail.add_hline(y=0, line_dash="dot", line_color="#64748B", secondary_y=True)

    apply_quant_layout(fig_retail, height=430)
    fig_retail.update_yaxes(title_text="台指期收盤點位", secondary_y=False)
    fig_retail.update_yaxes(title_text="散戶多空比 (%)", secondary_y=True, showgrid=False)
    st.plotly_chart(fig_retail, width="stretch", theme=None)

    st.markdown('<div class="section-title">加權指數 (20MA 乖離) vs 大盤融資餘額與三大法人現貨動向</div>', unsafe_allow_html=True)

    fig_margin = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.62, 0.38],
        specs=[[{"secondary_y": True}], [{"secondary_y": True}]],
    )

    fig_margin.add_trace(
        go.Scatter(
            x=view_df["trade_date"],
            y=view_df["taiex_close"],
            mode="lines",
            name="加權指數收盤",
            line=dict(color="#F8FAFC", width=2.3),
        ),
        row=1,
        col=1,
        secondary_y=False,
    )
    fig_margin.add_trace(
        go.Scatter(
            x=view_df["trade_date"],
            y=view_df["taiex_ma20"],
            mode="lines",
            name="加權 20 日均線",
            line=dict(color=CYAN, width=1.8, dash="dash"),
        ),
        row=1,
        col=1,
        secondary_y=False,
    )
    fig_margin.add_trace(
        go.Scatter(
            x=view_df["trade_date"],
            y=view_df["margin_balance_billion"],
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

    # Row 2: Daily Margin Change (Bar) + Foreign Spot Net Buy/Sell (Line/Bar)
    mg_chg_colors = [UP_COLOR if (pd.notna(v) and v > 0) else DOWN_COLOR for v in view_df["margin_change_billion"]]
    fig_margin.add_trace(
        go.Bar(
            x=view_df["trade_date"],
            y=view_df["margin_change_billion"],
            name="融資單日增減 (億元)",
            marker_color=mg_chg_colors,
            opacity=0.78,
        ),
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
            "tmf_total_oi",
            "tmf_retail_ratio_pct",
            "mtx_retail_net_oi",
            "mtx_total_oi",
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
                    "tmf_total_oi": "微台總OI",
                    "tmf_retail_ratio_pct": "微台散戶比(%)",
                    "mtx_retail_net_oi": "小台散戶淨OI",
                    "mtx_total_oi": "小台總OI",
                    "mtx_retail_ratio_pct": "小台散戶比(%)",
                    "margin_balance_billion": "融資餘額(億)",
                    "margin_change_billion": "融資日增減(億)",
                    "margin_5d_chg_pct": "融資5日(%)",
                    "spot_foreign_net_b": "外資現貨(億)",
                }
            ),
            width="stretch",
            hide_index=True,
        )


# ===========================================================================
# TAB 3: 金字塔掛單與爆倉壓力測試
# ===========================================================================
with tab3:
    st.markdown(
        '<div class="section-title">金字塔分批建倉設定與保證金風控參數（內建 2026/12 最新台指期參數）</div>',
        unsafe_allow_html=True,
    )

    cfg_col1, cfg_col2 = st.columns([1.0, 1.65])

    with cfg_col1:
        account_capital = st.number_input(
            "帳戶總資金 (NT$)",
            min_value=50_000,
            max_value=500_000_000,
            value=1_000_000,
            step=50_000,
            format="%d",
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
            f"現行基準參數：大台 TX `200 / {int(custom_specs['TX']['initial_margin']):,} / {int(custom_specs['TX']['maintenance_margin']):,}` ｜ "
            f"小台 MTX `50 / {int(custom_specs['MTX']['initial_margin']):,} / {int(custom_specs['MTX']['maintenance_margin']):,}` ｜ "
            f"微台 TMF `10 / {int(custom_specs['TMF']['initial_margin']):,} / {int(custom_specs['TMF']['maintenance_margin']):,}`"
        )

    with cfg_col2:
        st.caption("互動式金字塔分批掛單表（可直接雙擊修改點位、口數、商品或方向，亦可新增／刪除列）")
        default_orders_df = pd.DataFrame(
            [
                {"商品": "TMF", "掛單點位": 35300.0, "口數": 2, "方向": "多"},
                {"商品": "TMF", "掛單點位": 34300.0, "口數": 3, "方向": "多"},
                {"商品": "TMF", "掛單點位": 33500.0, "口數": 5, "方向": "多"},
            ]
        )
        edited_orders = st.data_editor(
            default_orders_df,
            width="stretch",
            num_rows="dynamic",
            hide_index=True,
            column_config={
                "商品": st.column_config.SelectboxColumn("商品", options=["TMF", "MTX", "TX"], required=True),
                "掛單點位": st.column_config.NumberColumn("掛單點位", min_value=1000.0, max_value=100000.0, step=50.0, format="%.0f", required=True),
                "口數": st.column_config.NumberColumn("口數", min_value=1, max_value=1000, step=1, format="%d", required=True),
                "方向": st.column_config.SelectboxColumn("方向", options=["多", "空"], required=True),
            },
            key="pyramid_orders_editor",
        )

    orders_payload = [
        {
            "contract": r["商品"],
            "price": r["掛單點位"],
            "qty": r["口數"],
            "direction": r["方向"],
        }
        for _, r in edited_orders.dropna().iterrows()
    ]

    risk_res = calc_pyramid_risk(
        account_capital=float(account_capital),
        orders=orders_payload,
        margin_specs=custom_specs,
        reference_price=float(latest["front_close"]),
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

        # Risk KPI Row
        p1, p2, p3, p4 = st.columns(4)
        with p1:
            render_kpi_card(
                label=f"綜合建倉均價 ({risk_res['net_direction']})",
                value=f"{risk_res['avg_entry_price']:,.1f}",
                value_color=CYAN,
                sub_html=(
                    f"總口數：<b>{risk_res['total_qty']}</b> 口 ｜ 每點損益：<b>NT${risk_res['net_exposure_per_pt']:+,.0f}</b><br>"
                    f"最新收盤參考：{latest['front_close']:,.0f}"
                ),
            )
        with p2:
            lev = risk_res["actual_leverage"]
            lev_color = UP_COLOR if lev >= 6 else (AMBER if lev >= 3.5 else DOWN_COLOR)
            render_kpi_card(
                label="總合約名目價值與槓桿",
                value=f"{lev:.2f}x",
                value_color=lev_color,
                sub_html=(
                    f"合約名目總值：<b>NT${risk_res['total_notional']:,.0f}</b><br>"
                    f"原始保：<b>NT${risk_res['total_initial_margin']:,.0f}</b> ｜ 維持保：<b>NT${risk_res['total_maintenance_margin']:,.0f}</b>"
                ),
            )
        with p3:
            mc_px = risk_res["margin_call_price"]
            mc_dist = risk_res["pts_to_margin_call"]
            render_kpi_card(
                label="盤後追繳點位（跌破維持保）",
                value=f"{mc_px:,.1f}" if mc_px is not None else "鎖倉無單邊追繳",
                value_color=ORANGE,
                sub_html=(
                    f"距綜合均價緩衝：<b>{mc_dist:,.1f} 點</b><br>初始風險指標：<b>{risk_res['initial_risk_ratio_pct']:.1f}%</b>"
                    if mc_dist is not None
                    else "淨曝險為 0"
                ),
                badge_text="權益數 < 維持保證金",
                badge_bg="rgba(251, 146, 60, 0.16)",
                badge_fg=ORANGE,
            )
        with p4:
            liq_px = risk_res["liquidation_price"]
            liq_dist = risk_res["pts_to_liquidation"]
            render_kpi_card(
                label="盤中強制砍倉點位（風險 <25%）",
                value=f"{liq_px:,.1f}" if liq_px is not None else "鎖倉無單邊砍倉",
                value_color=UP_COLOR,
                sub_html=(
                    f"距綜合均價緩衝：<b>{liq_dist:,.1f} 點</b><br>25% 砍倉權益門檻：<b>NT${risk_res['total_initial_margin']*0.25:,.0f}</b>"
                    if liq_dist is not None
                    else "淨曝險為 0"
                ),
                badge_text="盤中代為沖銷紅線",
                badge_bg="rgba(255, 77, 109, 0.18)",
                badge_fg="#FF6B86",
            )

        # Visual Price Ladder + Recent TX Price with Entry / Margin Call / Liquidation Lines
        st.markdown('<div class="section-title">掛單水位視覺化：台指期走勢 vs 均價線・盤後追繳線・盤中砍倉線</div>', unsafe_allow_html=True)

        recent_30 = master_full.tail(30).reset_index(drop=True)
        fig_risk = go.Figure()
        fig_risk.add_trace(
            go.Scatter(
                x=recent_30["trade_date"],
                y=recent_30["front_close"],
                mode="lines",
                name="台指期近月收盤價（近30日）",
                line=dict(color="#E2E8F0", width=2.2),
            )
        )

        # Plot each pyramid order leg cleanly with staggered marker positions to avoid label overlap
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
                    hovertemplate=(
                        f"掛單 #{idx} ({leg['contract']} {leg['direction_label']}{leg['qty']}口)<br>"
                        f"掛單點位: {leg['price']:,.0f}<extra></extra>"
                    ),
                )
            )

        # Horizontal Reference Lines: Avg Entry, Margin Call, Liquidation
        fig_risk.add_hline(
            y=risk_res["avg_entry_price"],
            line_color=CYAN,
            line_width=2.4,
            annotation_text=f"綜合均價線 {risk_res['avg_entry_price']:,.1f}",
            annotation_position="top left",
            annotation_font_color=CYAN,
        )
        if risk_res["margin_call_price"] is not None:
            fig_risk.add_hline(
                y=risk_res["margin_call_price"],
                line_color=ORANGE,
                line_width=2.2,
                line_dash="dash",
                annotation_text=f"盤後追繳線 {risk_res['margin_call_price']:,.1f} (-{risk_res['pts_to_margin_call']:,.0f}點)",
                annotation_position="bottom left",
                annotation_font_color=ORANGE,
            )
        if risk_res["liquidation_price"] is not None:
            fig_risk.add_hline(
                y=risk_res["liquidation_price"],
                line_color=UP_COLOR,
                line_width=2.4,
                line_dash="dot",
                annotation_text=f"盤中 25% 砍倉線 {risk_res['liquidation_price']:,.1f} (-{risk_res['pts_to_liquidation']:,.0f}點)",
                annotation_position="bottom right",
                annotation_font_color=UP_COLOR,
            )

        # Smart Y-axis bounds so all three lines remain visible
        key_prices = list(recent_30["front_close"].dropna().values) + [
            leg["price"] for leg in risk_res["legs"]
        ] + [risk_res["avg_entry_price"]]
        if risk_res["margin_call_price"] is not None:
            key_prices.append(risk_res["margin_call_price"])
        if risk_res["liquidation_price"] is not None:
            key_prices.append(risk_res["liquidation_price"])
        y_min = min(key_prices)
        y_max = max(key_prices)
        y_pad = max(600.0, (y_max - y_min) * 0.12)

        apply_quant_layout(fig_risk, height=440)
        fig_risk.update_yaxes(title_text="指數點位", range=[y_min - y_pad, y_max + y_pad])
        st.plotly_chart(fig_risk, width="stretch", theme=None)

        # Stress Test Table (Gap Down 800 / 1500 / 2400 / 3500 pts)
        st.markdown('<div class="section-title">極端跳空壓力測試表（以綜合建倉均價向下模擬）</div>', unsafe_allow_html=True)
        stress_display = risk_res["stress_df"].drop(columns=["_color"]).copy()
        stress_display["模擬指數點位"] = stress_display["模擬指數點位"].map(lambda x: f"{x:,.1f}")
        stress_display["試算損益(元)"] = stress_display["試算損益(元)"].map(lambda x: f"{x:+,.0f}")
        stress_display["試算權益數(元)"] = stress_display["試算權益數(元)"].map(lambda x: f"{x:,.0f}")
        stress_display["風險指標(%)"] = stress_display["風險指標(%)"].map(lambda x: f"{x:.2f}%")
        stress_display["需補繳金額(元)"] = stress_display["需補繳金額(元)"].map(lambda x: f"{x:,.0f}" if x > 0 else "—")
        stress_display = stress_display.rename(
            columns={
                "跳空跌幅(點)": "跌幅(點)",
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
# TAB 4: AI 盤後戰報與即時美股檢索 (Google Gemini API + Live Global Grounding)
# ===========================================================================
with tab4:
    st.markdown(
        '<div class="section-title">🇺🇸 即時全球連動市場行情（費半・那指・台積電 ADR・VIX・美債・台幣匯率）</div>',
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
                    # Taiwan color convention: Red = up, Green = down
                    q_color = UP_COLOR if chg_pct > 0 else (DOWN_COLOR if chg_pct < 0 else TEXT_COLOR)
                    render_kpi_card(
                        label=q["label"],
                        value=f"{q['price']:,.2f}{unit}",
                        value_color=q_color,
                        sub_html=f"漲跌幅：<b>{chg_pct:+.2f}%</b> ｜ 更新：{q['as_of']}",
                    )
                else:
                    render_kpi_card(
                        label=q["label"],
                        value="暫無報價",
                        value_color=MUTED_TEXT,
                        sub_html="稍後自動重試",
                    )

    st.markdown(
        '<div class="section-title">🤖 Google Gemini AI 量化幕僚・籌碼數據 × 即時美股／新聞聯防戰報</div>',
        unsafe_allow_html=True,
    )

    ai_c1, ai_c2, ai_c3 = st.columns([1.2, 1.35, 1.15])
    with ai_c1:
        selected_ai_model = st.selectbox(
            "Gemini 模型（自動容錯切換）",
            options=list(SUPPORTED_GEMINI_MODELS),
            index=0,
            help="預設 gemini-3.5-flash-lite（免費額度極速穩定）；若尖峰 503/429 會自動無縫備援切換。",
        )
    with ai_c2:
        st.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
        enable_search_grounding = st.toggle(
            "🌐 啟用即時美股／新聞聯網檢索",
            value=True,
            help="優先嘗試 Gemini 原生 Google Search，並同步注入即時費半／TSM ADR 報價與 Google News 財經頭條。",
        )
    with ai_c3:
        st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
        run_brief_btn = st.button(
            "✨ 生成／更新即時 AI 戰報",
            type="primary",
            width="stretch",
            disabled=not bool(active_gemini_key),
        )

    if not active_gemini_key:
        st.info(
            "尚未偵測到 `GEMINI_API_KEY`。請於左側欄輸入您的 Google AI Studio API Key，"
            "或在 Streamlit Community Cloud 的 **App Settings → Secrets** 貼上 `GEMINI_API_KEY = \"...\"`。"
        )

    if run_brief_btn and active_gemini_key:
        with st.spinner("正在抓最新美股／財經新聞並呼叫 Gemini AI 產出深度籌碼戰報..."):
            try:
                fresh_macro = fetch_live_macro_bundle() if enable_search_grounding else {}
                ai_res = generate_daily_ai_brief(
                    master_full,
                    safety_eval,
                    api_key=active_gemini_key,
                    model=selected_ai_model,
                    pyramid_risk=st.session_state.get("latest_pyramid_risk"),
                    enable_google_search=enable_search_grounding,
                    macro_bundle=fresh_macro,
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
                st.success(
                    f"AI 戰報已更新（{ai_res['model']}，引用 `{len(ai_res['sources'])}` 筆即時來源）。"
                )
            except Exception as exc:  # noqa: BLE001
                st.error(f"Gemini API 呼叫失敗：{exc}")

    # Load from session or SQLite cache (instant load on web/mobile!)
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
            f"<div style='display:flex;flex-wrap:wrap;gap:0.6rem;margin:0.4rem 0 0.8rem 0;'>"
            f"<span class='badge' style='background:rgba(0,212,170,0.14);color:#00D4AA;'>資料日：{cached_brief['trade_date']}</span>"
            f"<span class='badge' style='background:rgba(56,189,248,0.14);color:#38BDF8;'>模型：{cached_brief['model']}</span>"
            f"<span class='badge' style='background:rgba(148,163,184,0.14);color:#CBD5E1;'>產出時間：{cached_brief['created_at']}</span>"
            f"<span class='badge' style='background:rgba(245,158,11,0.14);color:#FBBF24;'>聯網引用來源：{len(brief_sources)} 筆</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            st.markdown(cached_brief["markdown"])

        if brief_queries or brief_sources:
            with st.expander(f"🔍 檢視 Google Search 即時檢索關鍵字與引用來源 ({len(brief_sources)} 筆)", expanded=False):
                if brief_queries:
                    st.markdown("**執行搜尋關鍵字：**")
                    st.markdown(" ｜ ".join([f"`{q}`" for q in brief_queries]))
                if brief_sources:
                    st.markdown("**引用來源連結：**")
                    for idx, src in enumerate(brief_sources, 1):
                        title = src.get("title") or src.get("url")
                        url = src.get("url") or ""
                        if url:
                            st.markdown(f"{idx}. [{title}]({url})")
    else:
        st.info("目前尚無快取的 AI 戰報，請點擊上方「✨ 生成／更新即時 AI 戰報」立即產出。")

    st.divider()
    st.markdown('<div class="section-title">💬 AI 量化幕僚即時追問（結合籌碼數據 + Google Search）</div>', unsafe_allow_html=True)

    if "ai_chat_history" not in st.session_state:
        st.session_state["ai_chat_history"] = []

    qp1, qp2, qp3 = st.columns(3)
    quick_question = None
    if qp1.button("🇺🇸 查最新費半／TSM ADR 與夜盤影響", width="stretch", disabled=not bool(active_gemini_key)):
        quick_question = "請立即搜尋最新美股費城半導體指數、那斯達克、台積電 ADR 與台指期夜盤表現，並評估對下一個台灣交易日開盤與外資空單的實質影響。"
    if qp2.button("🛡️ 診斷我 Tab 3 的金字塔模擬倉位", width="stretch", disabled=not bool(active_gemini_key)):
        quick_question = "請結合目前台指期籌碼、外資 VWAP 成本與我 Tab 3 設定的金字塔掛單倉位，評估目前槓桿、追繳點與砍倉點是否安全？若明天跳空下跌 1,200 點該如何應對？"
    if qp3.button("🔄 解析外資近 5 日轉倉與籌碼異常", width="stretch", disabled=not bool(active_gemini_key)):
        quick_question = "請分析近 5 個交易日外資大台淨空單增減、近次月轉倉結構、微台散戶多空比與融資餘額之間有沒有出現背離或反轉前兆？"

    custom_q = st.chat_input(
        "輸入想問 AI 幕僚的問題（例如：今晚美國有重要經濟數據或 Fed 談話嗎？對台指影響？）",
        disabled=not bool(active_gemini_key),
    )
    active_question = quick_question or custom_q

    if active_question and active_gemini_key:
        st.session_state["ai_chat_history"].append({"role": "user", "content": active_question, "sources": []})
        with st.spinner("AI 幕僚正在查證最新資訊與籌碼數據..."):
            try:
                prev_id = st.session_state.get("ai_chat_interaction_id")
                ans = ask_ai_followup(
                    question=active_question,
                    master_df=master_full,
                    safety_eval=safety_eval,
                    api_key=active_gemini_key,
                    model=selected_ai_model,
                    previous_interaction_id=prev_id,
                    pyramid_risk=st.session_state.get("latest_pyramid_risk"),
                    enable_google_search=enable_search_grounding,
                    macro_bundle=macro_bundle if enable_search_grounding else {},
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
