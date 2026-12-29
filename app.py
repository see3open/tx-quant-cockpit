"""TX Quant Cockpit — 台指期「全」× 外資買賣權多空決策戰情室 (Streamlit Production Dark Mode)."""

from __future__ import annotations

import hmac
import html
import json
import os
import re
import sys
import time
from datetime import datetime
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
    compute_historical_stance_backtest,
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
from core.fetcher import TZ_TAIPEI, fetch_taifex_live_tx_quote, sync_market_data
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
header[data-testid="stHeader"] { background: rgba(11, 15, 25, 0.72) !important; height: 2.4rem !important; }
.block-container { padding-top: 2.85rem !important; padding-bottom: 2rem !important; }

.cockpit-header {
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.6rem;
    padding: 0.1rem 0 0.65rem 0; border-bottom: 1px solid #1E293B; margin-bottom: 0.75rem;
}
.cockpit-title {
    font-size: 1.34rem; font-weight: 700; letter-spacing: -0.02em; color: #F8FAFC;
    line-height: 1.25; margin: 0;
}
.cockpit-sub { font-size: 0.82rem; color: #94A3B8; margin-top: 0.18rem; }
.live-pill {
    display: inline-flex; align-items: center; gap: 0.45rem; white-space: nowrap;
    background: rgba(0, 212, 170, 0.12); border: 1px solid rgba(0, 212, 170, 0.35);
    color: #00D4AA; font-family: 'JetBrains Mono', monospace; font-size: 0.78rem;
    font-weight: 600; padding: 0.34rem 0.75rem; border-radius: 999px;
}
.live-strip {
    background: linear-gradient(90deg, rgba(19, 27, 46, 0.96) 0%, rgba(16, 24, 42, 0.96) 100%);
    border: 1px solid #243554; border-radius: 12px; padding: 0.65rem 1rem;
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 0.75rem;
}
.live-strip-item { font-size: 0.83rem; color: #CBD5E1; font-variant-numeric: tabular-nums; }
.nowrap { white-space: nowrap; display: inline-block; }

.geo-badge {
    display: inline-flex; align-items: center; justify-content: center;
    font-family: 'JetBrains Mono', monospace; font-size: 0.68rem; font-weight: 700;
    letter-spacing: 0.03em; padding: 0.08rem 0.36rem; border-radius: 5px;
    background: rgba(56, 189, 248, 0.16); color: #7DD3FC; border: 1px solid rgba(56, 189, 248, 0.32);
    vertical-align: middle; margin-right: 0.25rem;
}
.geo-US { background: rgba(59, 130, 246, 0.18); color: #93C5FD; border-color: rgba(59, 130, 246, 0.4); }
.geo-TW { background: rgba(0, 212, 170, 0.16); color: #5EEAD4; border-color: rgba(0, 212, 170, 0.36); }
.geo-CN { background: rgba(255, 83, 112, 0.16); color: #FDA4AF; border-color: rgba(255, 83, 112, 0.36); }
.geo-JP { background: rgba(245, 158, 11, 0.16); color: #FCD34D; border-color: rgba(245, 158, 11, 0.36); }
.geo-EU { background: rgba(167, 139, 250, 0.16); color: #C4B5FD; border-color: rgba(167, 139, 250, 0.36); }

.verdict-hero {
    background: linear-gradient(135deg, #131D35 0%, #0E1628 100%);
    border-radius: 14px; padding: 1.05rem 1.3rem; margin-bottom: 0.85rem;
    border-left: 5px solid #00D4AA; border-top: 1px solid #243554;
    border-right: 1px solid #243554; border-bottom: 1px solid #243554;
}
.verdict-title { font-size: 1.32rem; font-weight: 700; margin: 0 0 0.35rem 0; line-height: 1.3; }
.verdict-desc { font-size: 0.89rem; color: #CBD5E1; line-height: 1.52; margin-bottom: 0.68rem; }

.gauge-track {
    position: relative; height: 11px; border-radius: 999px;
    background: linear-gradient(90deg, #00D4AA 0%, #334155 50%, #FF5370 100%);
    margin: 0.3rem 0 0.22rem 0;
}
.gauge-marker {
    position: absolute; top: -4px; width: 19px; height: 19px; border-radius: 50%;
    background: #F8FAFC; border: 3px solid #0B0F19; transform: translateX(-50%);
    box-shadow: 0 0 10px rgba(248, 250, 252, 0.75);
}
.gauge-labels {
    display: flex; justify-content: space-between; font-size: 0.73rem; color: #94A3B8;
    font-family: 'JetBrains Mono', monospace;
}
.guardrail-bar {
    margin: 0.44rem 0 0.6rem 0; padding: 0.56rem 0.84rem; border-radius: 9px;
    border: 1px solid rgba(148, 163, 184, 0.25); border-left-width: 4px;
    font-size: 0.84rem; line-height: 1.52; color: #F1F5F9;
}

div[data-testid="stHorizontalBlock"] { align-items: stretch; }
.kpi-card {
    background: linear-gradient(160deg, #131B2E 0%, #0F1626 100%);
    border: 1px solid #1F2D46; border-radius: 12px; padding: 0.88rem 1.02rem;
    min-height: 172px; height: 100%; display: flex; flex-direction: column; justify-content: space-between;
    transition: border-color 0.2s ease;
}
.kpi-card:hover { border-color: #334C75; }
.kpi-label { font-size: 0.77rem; font-weight: 600; color: #94A3B8; margin-bottom: 0.32rem; line-height: 1.35; }
.kpi-value {
    font-family: 'JetBrains Mono', monospace; font-size: clamp(1.04rem, 1.28vw, 1.42rem);
    font-weight: 700; line-height: 1.2; font-variant-numeric: tabular-nums;
    white-space: nowrap; margin-bottom: 0.32rem;
}
.kpi-sub { font-size: 0.78rem; color: #CBD5E1; line-height: 1.48; font-variant-numeric: tabular-nums; }
.kpi-plain {
    margin-top: 0.42rem; padding-top: 0.36rem; border-top: 1px dashed rgba(148, 163, 184, 0.22);
    font-size: 0.75rem; color: #93C5FD; line-height: 1.4;
}
.badge {
    display: inline-block; padding: 0.14rem 0.5rem; border-radius: 6px;
    font-size: 0.72rem; font-weight: 600; margin-top: 0.26rem; white-space: nowrap;
}
.section-title {
    font-size: 1.02rem; font-weight: 600; color: #F1F5F9;
    margin: 0.8rem 0 0.45rem 0; padding-left: 0.6rem; border-left: 3px solid #00D4AA;
}
.plain-hint { font-size: 0.79rem; color: #94A3B8; margin: -0.2rem 0 0.55rem 0.75rem; line-height: 1.48; }
.factor-box {
    background: #111829; border: 1px solid #1E2A42; border-radius: 10px;
    padding: 0.64rem 0.85rem; margin-bottom: 0.45rem;
}
.alert-panel {
    background: rgba(255, 83, 112, 0.09); border: 1px solid rgba(255, 83, 112, 0.35);
    border-radius: 11px; padding: 0.82rem 1.02rem; margin: 0.6rem 0;
}
.alert-panel-bull {
    background: rgba(0, 212, 170, 0.09); border: 1px solid rgba(0, 212, 170, 0.35);
    border-radius: 11px; padding: 0.82rem 1.02rem; margin: 0.6rem 0;
}
.premarket-strip {
    background: linear-gradient(135deg, #10192D 0%, #0C1323 100%);
    border: 1px solid #223252; border-radius: 12px; padding: 0.68rem 0.95rem; margin-bottom: 0.65rem;
}
.ticker-pill {
    display: inline-flex; align-items: center; gap: 0.32rem;
    padding: 0.2rem 0.54rem; border-radius: 8px; font-size: 0.77rem;
    font-family: 'JetBrains Mono', monospace; font-weight: 600;
    margin: 0.16rem 0.22rem 0.16rem 0; white-space: nowrap;
}
.sr-card {
    background: linear-gradient(160deg, #131B2E 0%, #0E1525 100%);
    border: 1px solid #1F2D46; border-top-width: 3px; border-radius: 12px;
    padding: 0.82rem 0.96rem; min-height: 196px; height: 100%;
    display: flex; flex-direction: column; justify-content: space-between;
}
.macro-strip {
    display: flex; flex-wrap: wrap; gap: 0.48rem; margin: 0.45rem 0 0.8rem 0;
}
.macro-chip {
    background: #111829; border: 1px solid #1E2A42; border-radius: 9px;
    padding: 0.4rem 0.7rem; font-size: 0.77rem; color: #CBD5E1;
    font-variant-numeric: tabular-nums; white-space: nowrap;
}
.cal-panel {
    background: linear-gradient(135deg, #11192D 0%, #0D1424 100%);
    border: 1px solid #243554; border-radius: 12px; padding: 0.72rem 0.95rem; margin-bottom: 0.6rem;
}
.cal-row {
    display: flex; justify-content: space-between; align-items: flex-start; gap: 0.6rem;
    padding: 0.42rem 0; border-bottom: 1px dashed rgba(148, 163, 184, 0.16);
    font-size: 0.79rem; line-height: 1.45;
}
.cal-row:last-child { border-bottom: none; padding-bottom: 0.08rem; }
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
AI_COOLDOWN_SEC = 10.0


def _e(val: Any) -> str:
    """HTML-escape external or API-provided strings before rendering inside raw HTML."""
    return html.escape("" if val is None else str(val), quote=True)


def _geo_badge(code: str) -> str:
    c = re.sub(r"[^A-Z]", "", str(code or "").upper())[:4] or "GLB"
    return f'<span class="geo-badge geo-{c}">{c}</span>'


def _strip_flag_emojis(text: str) -> str:
    """Replace regional-indicator flag emojis with clean CSS geo badges for Windows Chrome consistency."""
    replacements = {
        "🇺🇸": _geo_badge("US"),
        "🇹🇼": _geo_badge("TW"),
        "🇨🇳": _geo_badge("CN"),
        "🇯🇵": _geo_badge("JP"),
        "🇪🇺": _geo_badge("EU"),
    }
    escaped = _e(text)
    for emoji, badge in replacements.items():
        escaped = escaped.replace(emoji, badge)
    return escaped


def _nw(text: str) -> str:
    """Wrap number+unit strings so units never orphan onto a new line."""
    return f'<span class="nowrap">{text}</span>'


def _fmt_num(val: Any, fmt: str = ",.2f", suffix: str = "", fallback: str = "—") -> str:
    if val is None or pd.isna(val):
        return fallback
    return f"{float(val):{fmt}}{suffix}"


def _fmt_int(val: Any, signed: bool = False, fallback: str = "0") -> str:
    if val is None or pd.isna(val):
        return fallback
    return f"{int(round(float(val))):+,}" if signed else f"{int(round(float(val))):,}"


def _md_inline_to_html(s: str) -> str:
    escaped = _e(s)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)
    escaped = re.sub(
        r"`(.+?)`",
        r"<code style='color:#FBBF24;background:rgba(15,23,42,0.65);padding:0.05rem 0.28rem;border-radius:4px;'>\1</code>",
        escaped,
    )
    return escaped


def resolve_admin_pin() -> str:
    """Resolve optional ADMIN_PIN from environment variables or Streamlit Secrets."""
    env_pin = os.getenv("ADMIN_PIN")
    if env_pin and env_pin.strip():
        return env_pin.strip()
    try:
        if "ADMIN_PIN" in st.secrets:
            val = str(st.secrets["ADMIN_PIN"]).strip()
            if val:
                return val
    except Exception:  # noqa: BLE001
        pass
    return ""


def _ai_cooldown_remaining() -> float:
    last_ts = float(st.session_state.get("last_ai_call_ts") or 0.0)
    rem = AI_COOLDOWN_SEC - (time.time() - last_ts)
    return max(0.0, rem)


# ---------------------------------------------------------------------------
# Split Caching Layer (Phase 3-1: Read SQLite Once, Assemble In-Memory)
# ---------------------------------------------------------------------------

@st.cache_data(ttl=55, show_spinner=False)
def load_cached_live_tx() -> dict[str, Any]:
    return fetch_taifex_live_tx_quote()


@st.cache_data(ttl=120, show_spinner=False)
def load_cached_macro() -> dict[str, Any]:
    return fetch_live_macro_bundle()


@st.cache_data(ttl=300, show_spinner=False)
def load_cached_raw_dataset() -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    dataset = load_cockpit_dataset(DEFAULT_DB_PATH)
    summary = get_db_summary(DEFAULT_DB_PATH)
    return dataset, summary


@st.cache_data(ttl=300, show_spinner=False)
def build_cached_master(cost_start_date: str | None = None, cache_key: str = "") -> pd.DataFrame:
    _ = cache_key  # ties invalidation to DB sync timestamp
    dataset, _ = load_cached_raw_dataset()
    return build_master_cockpit_frame(dataset, cost_start_date=cost_start_date)


@st.cache_data(ttl=300, show_spinner=False)
def load_cached_backtest(cache_key: str = "") -> dict[str, Any]:
    master = build_cached_master(cost_start_date=None, cache_key=cache_key)
    return compute_historical_stance_backtest(master)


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
        f'<div><span class="badge" style="background:{badge_bg};color:{badge_fg};">{_e(badge_text)}</span></div>'
        if badge_text
        else ""
    )
    plain_html = f'<div class="kpi-plain">💡 {_e(plain_text)}</div>' if plain_text else ""
    html_block = (
        f'<div class="kpi-card">'
        f'<div><div class="kpi-label">{_e(label)}</div>'
        f'<div class="kpi-value" style="color:{value_color};">{_nw(_e(value))}</div>'
        f'<div class="kpi-sub">{sub_html}</div>'
        f"{badge_html}</div>"
        f"{plain_html}"
        f"</div>"
    )
    st.markdown(html_block, unsafe_allow_html=True)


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
        categoryorder="category ascending",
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


def _us_quote_plain_hint(sym: str, price: float, chg_pct: float, chg_bps: float | None = None) -> str:
    if sym == "SOXX":
        return "費半 ETF 最即時風向・跌幅>2% 易拖累台指跳空" if chg_pct < -1.5 else ("費半 ETF 偏強・利多台股電子" if chg_pct > 1.5 else "費半 ETF 震盪整理")
    if sym == "NVDA":
        return "AI 算力總龍頭・直接影響台灣 AI 伺服器與權值股"
    if sym == "AMD":
        return "AI GPU / CPU 二哥・觀察半導體族群是否共振轉強或轉弱"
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
        bps_tag = f"（單日 {chg_bps:+.1f} bps）" if chg_bps is not None else ""
        if price >= 5.0:
            return f"10Y 美債處於 5% 以上壓抑高壓區{bps_tag}・嚴防單日急彈壓殺科技股估值"
        if price >= 4.5:
            return f"10Y 美債處於 4.5%~5.0% 偏高區{bps_tag}・留意單日 >=8 bps 利率脈衝"
        return f"10Y 美債利率壓力可控{bps_tag}"
    if sym == "DX-Y.NYB":
        return "美元走強壓抑風險資產與外資買盤" if chg_pct > 0 else "美元轉弱有利資金回流新興市場與台股"
    if sym == "TWD=X":
        return "數字上升＝台幣貶值（外資較易賣超）" if chg_pct > 0 else "數字下降＝台幣升值（利於外資回流）"
    return ""


def _eff_pct(q: dict[str, Any]) -> float:
    v = q.get("effective_change_pct")
    if v is None:
        v = q.get("change_pct")
    return float(v) if v is not None else 0.0


# ---------------------------------------------------------------------------
# Load Cached SQLite Dataset Once & Render Sidebar Controls
# ---------------------------------------------------------------------------

raw_dataset, db_summary = load_cached_raw_dataset()
db_cache_key = f"{db_summary.get('last_sync') or ''}|{db_summary.get('last_sync_at') or ''}|{db_summary.get('db_size_kb') or 0}"
master_base = build_cached_master(cost_start_date=None, cache_key=db_cache_key)
all_dates = list(master_base["trade_date"]) if not master_base.empty else []

configured_admin_pin = resolve_admin_pin()

with st.sidebar:
    st.markdown("### 📡 TX Quant Cockpit")
    st.caption("台指期「全」× 外資買賣權多空決策")

    # Phase 1-1: Admin PIN gate protecting manual sync & Gemini API calls
    if configured_admin_pin:
        entered_pin = st.text_input(
            "🔐 管理者 PIN 解鎖（更新資料／AI 呼叫）",
            type="password",
            placeholder="輸入管理者 PIN 碼",
            key="admin_pin_input",
        )
        is_admin_unlocked = bool(entered_pin) and hmac.compare_digest(entered_pin.strip(), configured_admin_pin)
        if is_admin_unlocked:
            st.caption("✅ 管理者權限已解鎖")
        else:
            st.caption("🔒 訪客唯讀模式：可免費瀏覽全部圖表與快取戰報；輸入 PIN 解鎖手動同步與 AI 呼叫。")
    else:
        is_admin_unlocked = True
        st.caption("💡 本機開發模式已解鎖（部署公開雲端建議設定 `ADMIN_PIN` 防刷 API 額度）")

    if st.button(
        "🔄 一鍵增量更新官方最新數據",
        width="stretch",
        type="primary",
        disabled=not is_admin_unlocked,
        help="需解鎖管理者權限方可寫入資料庫" if not is_admin_unlocked else "向期交所 OpenAPI 與證交所同步最新官方籌碼",
    ):
        with st.status("正在連線期交所 / 證交所更新期貨、買賣權、十大交易人與融資...", expanded=True) as status:
            try:
                sync_stats = sync_market_data(
                    target_trading_days=60,
                    end_dt=datetime.now(tz=TZ_TAIPEI).date(),
                    db_path=DEFAULT_DB_PATH,
                    progress_cb=lambda msg: st.write(msg),
                )
                st.session_state["last_sync_pending_notice"] = str(sync_stats.get("pending_today_notice") or "")
                st.cache_data.clear()
                status.update(
                    label=f"同步完成！最新交易日：{sync_stats.get('latest_trade_date', '-')}",
                    state="complete",
                    expanded=False,
                )
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                status.update(label=f"同步失敗：{exc}", state="error")

    if st.session_state.get("last_sync_pending_notice"):
        st.info(st.session_state["last_sync_pending_notice"])

    st.divider()

    auto_refresh_live = st.checkbox(
        "盤中自動每 60 秒刷新即時報價",
        value=True,
        help="使用 Streamlit 局部刷新（@st.fragment），僅更新頂部台指即時條與 Tab 4 美股報價，不重繪整頁圖表。",
    )

    session_mode = st.radio(
        "台指期 K 線盤別（預設「全」）",
        options=["台指期 全（夜盤＋日盤完整走勢）", "僅一般日盤（08:45~13:45）"],
        index=0,
        help="「台指期 全」合併盤後夜盤（15:00~05:00）與一般日盤（08:45~13:45），完整呈現夜盤跳空與全盤振幅。",
    )

    cost_anchor_option = st.selectbox(
        "外資成本推算起算基準（不截斷全站歷史）",
        options=["近 60 交易日", "近 20 交易日（近月結算週期）", "全部已收錄區間", "自訂起算交易日"],
        index=0,
        help="僅改變外資累積成本線的起算點，60MA、20 日波段與所有籌碼歷史圖表均保持完整不截斷。",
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
        help="整合選擇權近月 CALL/PUT 最大 OI 大牆、外資 VWAP 成本、均線與波段高低點所推算的關鍵關卡。",
    )

    st.divider()
    st.markdown("#### 資料庫狀態 (`data/taifex.db`)")
    if db_summary.get("exists") and not master_base.empty:
        tx_info = db_summary.get("taifex_inst_fut", {})
        opt_info = db_summary.get("taifex_inst_opt", {})
        st.markdown(
            f"<div style='font-size:0.79rem;color:#94A3B8;line-height:1.7;'>"
            f"• 期貨涵蓋：<code>{_e(tx_info.get('min_date', '-'))}</code> ~ <code>{_e(tx_info.get('max_date', '-'))}</code><br>"
            f"• 買賣權收錄：<code>{int(opt_info.get('days', 0))}</code> 天<br>"
            f"• 總交易日：<code>{len(master_base)}</code> 天 ｜ 容量 <code>{db_summary.get('db_size_kb', 0)} KB</code><br>"
            f"• 上次同步：<code>{_e(db_summary.get('last_sync_at') or '-')}</code>"
            f"</div>",
            unsafe_allow_html=True,
        )
    else:
        st.warning("尚未偵測到歷史資料，請點擊上方按鈕執行同步。")

    st.divider()
    st.markdown("#### 🤖 AI 引擎設定")
    ai_mode_choice = st.radio(
        "AI 模型呼叫策略",
        options=["自動（Neon 優先）", "Hydrogen 快速備援"],
        index=1 if st.session_state.get("neon_free_tier_blocked") else 0,
        help="免費版 API Key 若偵測到 Neon 限額為 0，會於本次工作階段自動記住並改走快速備援，避免每次提問都重試失敗。",
    )
    skip_neon_flag = (ai_mode_choice == "Hydrogen 快速備援") or bool(st.session_state.get("neon_free_tier_blocked"))

    env_gemini_key = resolve_gemini_api_key()
    if env_gemini_key:
        st.caption(f"✅ 系統金鑰已就緒｜主推 `{DEFAULT_GEMINI_MODEL}`\n🌐 全球總經日曆＋美股 LIVE＋買賣權聯網")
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
    st.caption("官方來源：臺灣期貨交易所 (TAIFEX OpenAPI / MIS) & 臺灣證券交易所 (TWSE)。")

if master_base.empty:
    st.error("本地資料庫尚無資料，請於左側欄點擊「🔄 一鍵增量更新官方最新數據」。")
    st.stop()

master_full = build_cached_master(cost_start_date=selected_cost_start, cache_key=db_cache_key)
view_df = master_full.copy().reset_index(drop=True)
live_tx = load_cached_live_tx()
macro_bundle = load_cached_macro()

latest = master_full.iloc[-1]
prev_row = master_full.iloc[-2] if len(master_full) >= 2 else None
stance = evaluate_market_stance(master_full, live_tx_quote=live_tx, macro_bundle=macro_bundle)
opt_diag = stance["options_diag"]
sr_levels = estimate_key_support_resistance(
    master_full,
    opt_oi_walls_df=raw_dataset.get("opt_oi_walls"),
    live_tx_quote=live_tx,
    macro_bundle=macro_bundle,
    wall_mode="near",
)

live_active = live_tx.get("active") if live_tx.get("ok") else None
live_ref_price = float(live_active["last"]) if live_active else float(latest["front_close"])
mg_as_of = str(latest.get("margin_as_of_date") or "")

# ---------------------------------------------------------------------------
# Compact Header (Phase 2-1: uses div instead of heading tag so Streamlit never injects giant h1 or 🔗 icon!)
# ---------------------------------------------------------------------------

st.markdown(
    f'<div class="cockpit-header">'
    f'<div><div class="cockpit-title">TX Quant Cockpit｜台指期「全」× 外資買賣權多空決策戰情室</div>'
    f'<div class="cockpit-sub">直接告訴你現階段適合做多還是做空・整合期貨相對水位、外資 CALL/PUT 口數金額背離、十大交易人、全球重磅總經與美股 LIVE</div></div>'
    f'<div class="live-pill">● 官方籌碼日 {_e(latest["trade_date"])} ｜ 近月 TX {_e(latest["front_month"])}</div>'
    f"</div>",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Live TAIFEX Quote Strip Fragment (Phase 2-2 + Phase 2-3 auto-refresh 60s)
# ---------------------------------------------------------------------------

@st.fragment(run_every=60 if auto_refresh_live else None)
def render_live_tx_strip_fragment(front_month: str, latest_net_oi: int, latest_vwap_cost: float | None) -> None:
    q_data = load_cached_live_tx()
    act = q_data.get("active") if q_data.get("ok") else None
    if not act:
        return

    ref_px = float(act["last"])
    l_diff = float(act["diff"])
    l_color = UP_COLOR if l_diff > 0 else (DOWN_COLOR if l_diff < 0 else TEXT_COLOR)

    # Dynamic Foreign Buffer Semantics (Phase 2-2)
    buf_html = ""
    if latest_vwap_cost is not None and pd.notna(latest_vwap_cost) and latest_net_oi != 0:
        if latest_net_oi < 0:
            buf_pts = float(latest_vwap_cost) - ref_px
            if buf_pts < 0:
                buf_html = (
                    f'外資空單緩衝：<b style="color:{UP_COLOR};">{_nw(f"{buf_pts:+,.0f} 點")}</b> '
                    f'<span style="color:{UP_COLOR};font-weight:600;">（空單套牢／面臨軋空壓力｜成本 {latest_vwap_cost:,.0f}）</span>'
                )
            else:
                buf_html = (
                    f'外資空單緩衝：<b style="color:{AMBER};">{_nw(f"{buf_pts:+,.0f} 點")}</b> '
                    f'<span style="color:#94A3B8;">（成本 {latest_vwap_cost:,.0f}）</span>'
                )
        else:
            buf_pts = ref_px - float(latest_vwap_cost)
            if buf_pts < 0:
                buf_html = (
                    f'外資多單緩衝：<b style="color:{DOWN_COLOR};">{_nw(f"{buf_pts:+,.0f} 點")}</b> '
                    f'<span style="color:{DOWN_COLOR};font-weight:600;">（多單套牢／面臨停損賣壓｜成本 {latest_vwap_cost:,.0f}）</span>'
                )
            else:
                buf_html = (
                    f'外資多單緩衝：<b style="color:{AMBER};">{_nw(f"{buf_pts:+,.0f} 點")}</b> '
                    f'<span style="color:#94A3B8;">（成本 {latest_vwap_cost:,.0f}）</span>'
                )

    day_q = q_data.get("day")
    night_q = q_data.get("night")
    day_summary = (
        f"☀️ 日盤：<b>{_nw(format(day_q['last'], ',.0f'))}</b> ({_nw(format(day_q['diff'], '+,.0f'))})"
        if day_q
        else ""
    )
    night_summary = (
        f"🌙 夜盤：<b>{_nw(format(night_q['last'], ',.0f'))}</b> ({_nw(format(night_q['diff'], '+,.0f'))} / 量 {int(night_q['volume']):,})"
        if night_q
        else ""
    )
    sess_pair = " &nbsp; ".join(x for x in (day_summary, night_summary) if x)
    clean_contract_name = f"台指近月 (TX {_e(front_month)})"
    act_diff_pct = float(act["diff_pct"])
    diff_badge_str = f"({l_diff:+,.0f} 點 / {act_diff_pct:+.2f}%)"

    strip_col, btn_col = st.columns([5.9, 1.55], vertical_alignment="center")
    with strip_col:
        st.markdown(
            f'<div class="live-strip">'
            f'<div class="live-strip-item"><span style="color:#38BDF8;font-weight:700;">{_e(q_data["active_label"])}</span>'
            f'&nbsp;&nbsp;<b style="color:#F8FAFC;">{clean_contract_name}</b>&nbsp;&nbsp;'
            f'<span style="font-family:\'JetBrains Mono\',monospace;font-size:1.18rem;font-weight:700;color:{l_color};">{_nw(f"{ref_px:,.0f}")}</span>&nbsp;'
            f'<span style="font-family:\'JetBrains Mono\',monospace;font-weight:600;color:{l_color};">{_nw(diff_badge_str)}</span></div>'
            f'<div class="live-strip-item">開 <b>{_fmt_num(act.get("open"), ",.0f")}</b> ｜ 高 <b>{_fmt_num(act.get("high"), ",.0f")}</b> ｜ 低 <b>{_fmt_num(act.get("low"), ",.0f")}</b> ｜ 量 <b>{_fmt_int(act.get("volume"))}</b></div>'
            f'{f"<div class=\'live-strip-item\'>{sess_pair}</div>" if sess_pair else ""}'
            f'<div class="live-strip-item">{buf_html} <span style="color:#64748B;">（{_e(act.get("time"))}）</span></div>'
            f"</div>",
            unsafe_allow_html=True,
        )
    with btn_col:
        if st.button("⚡ 更新即時價", width="stretch", help="重新抓取最新夜盤／日盤報價", key="btn_refresh_tx_frag"):
            load_cached_live_tx.clear()
            st.rerun(scope="fragment")


latest_vwap_val = float(latest["avg_cost_vwap"]) if pd.notna(latest.get("avg_cost_vwap")) else None
render_live_tx_strip_fragment(str(latest["front_month"]), int(latest["net_oi"]), latest_vwap_val)
st.markdown("<div style='height:0.55rem;'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# 4 Focused Tabs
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
# TAB 1: 多空決策總覽（Phase 2-3 重構視覺層級）
# ===========================================================================
with tab1:
    # (1) HERO VERDICT BANNER (+ Phase 6 20MA Tactical Guardrail Bar)
    gauge_pct = max(2.0, min(98.0, (stance["score"] + 100.0) / 2.0))
    reg_ctx = stance.get("regime_context") or {}
    guardrail_html = ""
    if reg_ctx and reg_ctx.get("tactical_guardrail"):
        g_level = str(reg_ctx.get("guardrail_level") or "neutral")
        level_styles = {
            "positive": (
                "linear-gradient(90deg, rgba(255,83,112,0.14) 0%, rgba(56,189,248,0.10) 100%)",
                "rgba(56,189,248,0.42)",
                "#FF5370",
                "#FF8095",
                "順勢共振",
                "rgba(255,83,112,0.20)",
            ),
            "warning": (
                "rgba(245,158,11,0.14)",
                "rgba(245,158,11,0.48)",
                "#F59E0B",
                "#FBBF24",
                "高檔警戒",
                "rgba(245,158,11,0.22)",
            ),
            "danger": (
                "linear-gradient(90deg, rgba(255,83,112,0.19) 0%, rgba(245,158,11,0.12) 100%)",
                "rgba(255,83,112,0.58)",
                "#FF5370",
                "#FDA4AF",
                "高風險警示",
                "rgba(255,83,112,0.26)",
            ),
            "neutral": (
                "rgba(148,163,184,0.10)",
                "rgba(148,163,184,0.28)",
                "#94A3B8",
                "#CBD5E1",
                "觀望紀律",
                "rgba(148,163,184,0.18)",
            ),
        }
        g_bg, g_bd, g_accent, g_tag_c, g_pill_txt, g_pill_bg = level_styles.get(g_level, level_styles["neutral"])
        reg_lbl = _e(str(reg_ctx.get("regime_label") or ""))
        reg_ma20_s = f"{float(reg_ctx.get('tx_ma20') or 0):,.0f}"
        reg_bias_s = f"{float(reg_ctx.get('bias_20d_pct') or 0):+.2f}%"
        reg_guard = _e(str(reg_ctx.get("tactical_guardrail") or ""))
        guardrail_html = (
            f'<div class="guardrail-bar" style="background:{g_bg};border-color:{g_bd};border-left-color:{g_accent};">'
            f'<span style="font-weight:700;color:{g_tag_c};">🛡️ 實戰環境護欄</span> '
            f'<span class="nowrap" style="background:{g_pill_bg};color:{g_tag_c};padding:0.08rem 0.42rem;border-radius:6px;font-size:0.72rem;font-weight:700;">{g_pill_txt}</span> '
            f'<span style="font-weight:600;color:#E2E8F0;">{reg_lbl}</span> '
            f'<span class="nowrap" style="font-family:\'JetBrains Mono\',monospace;font-size:0.77rem;color:#CBD5E1;">'
            f'(20MA {reg_ma20_s}｜乖離 {reg_bias_s})</span>：'
            f'<span style="color:#F8FAFC;">{reg_guard}</span></div>'
        )
    st.markdown(
        f'<div class="verdict-hero" style="border-left-color:{stance["verdict_color"]};">'
        f'<div class="verdict-title" style="color:{stance["verdict_color"]};">{_e(stance["verdict_title"])}'
        f'&nbsp;<span class="nowrap" style="font-family:\'JetBrains Mono\',monospace;font-size:0.98rem;background:rgba(148,163,184,0.14);padding:0.16rem 0.58rem;border-radius:8px;">'
        f'多空綜合指數 {stance["score"]:+.1f} / ±100</span></div>'
        f'<div class="verdict-desc">💡 <b>白話結論：</b>{_e(stance["summary_plain"])}</div>'
        f'{guardrail_html}'
        f'<div class="gauge-track"><div class="gauge-marker" style="left:{gauge_pct:.1f}%;"></div></div>'
        f'<div class="gauge-labels"><span>◀ -100 強力適合做空</span><span>0 震盪觀望</span><span>+100 強力適合做多 ▶</span></div>'
        f"</div>",
        unsafe_allow_html=True,
    )

    # (2) LIVE US Tech Leaders Strip (Phase 1-2 effective_change_pct + Phase 2-2 US geo badge)
    tech_quotes_live = macro_bundle.get("tech_quotes") or []
    if tech_quotes_live:
        pills_parts = []
        any_post = any(q.get("session_label") == "🌃 盤後 LIVE" for q in tech_quotes_live if q.get("ok"))
        for q in tech_quotes_live:
            if not q.get("ok"):
                continue
            pct = _eff_pct(q)
            p_bg = "rgba(255,83,112,0.16)" if pct > 0 else ("rgba(0,212,170,0.16)" if pct < 0 else "rgba(148,163,184,0.14)")
            p_fg = "#FF6B86" if pct > 0 else ("#00D4AA" if pct < 0 else "#CBD5E1")
            p_bd = "rgba(255,83,112,0.35)" if pct > 0 else ("rgba(0,212,170,0.35)" if pct < 0 else "rgba(148,163,184,0.28)")
            sub_px = f"({q['price']:,.2f})"
            if q.get("session_label") == "🌃 盤後 LIVE":
                reg_c = float(q.get("reg_change_pct") or 0.0)
                ext_c = float(q.get("ext_change_pct") or 0.0)
                title_tip = _e(f"{q['symbol']} 累計 {pct:+.2f}%（正規盤 {reg_c:+.2f}%｜盤後 {ext_c:+.2f}%）")
            else:
                title_tip = _e(f"{q['symbol']} {pct:+.2f}%（{q['price']:,.2f}）")
            pills_parts.append(
                f'<span class="ticker-pill" title="{title_tip}" style="background:{p_bg};color:{p_fg};border:1px solid {p_bd};">'
                f'{_e(q["symbol"])} <b>{pct:+.2f}%</b> <span style="opacity:0.78;font-weight:500;">{sub_px}</span></span>'
            )
        pills_html = "".join(pills_parts)
        post_hint = ' <span style="color:#94A3B8;font-size:0.73rem;">（盤後已累計正規盤＋盤後總漲跌）</span>' if any_post else ""
        # Phase 7: Compact 10Y Treasury bps Rate Pulse × VIX capsule row
        rp = macro_bundle.get("rate_pulse") or {}
        rp_html = ""
        if rp.get("available"):
            rp_lv = str(rp.get("level") or "neutral")
            rp_styles = {
                "danger": ("rgba(255,83,112,0.14)", "rgba(255,83,112,0.42)", "#FF8095"),
                "warning": ("rgba(245,158,11,0.14)", "rgba(245,158,11,0.42)", "#FBBF24"),
                "bullish": ("rgba(0,212,170,0.13)", "rgba(0,212,170,0.38)", "#00D4AA"),
                "neutral": ("rgba(148,163,184,0.10)", "rgba(148,163,184,0.26)", "#CBD5E1"),
            }
            rp_bg, rp_bd, rp_fg = rp_styles.get(rp_lv, rp_styles["neutral"])
            tnx_s = f"{float(rp['tnx_price']):.2f}%"
            b1_s = f"{float(rp['chg_bps']):+.1f} bps"
            b5_s = f"{float(rp['chg_5d_bps']):+.1f} bps"
            rp_msg_e = _e(str(rp.get("message") or ""))
            rp_html = (
                f'<div style="margin-top:0.44rem;padding:0.32rem 0.62rem;border-radius:8px;background:{rp_bg};border:1px solid {rp_bd};'
                f'display:flex;align-items:center;flex-wrap:wrap;gap:0.45rem;font-size:0.76rem;line-height:1.45;">'
                f'<span class="nowrap" style="font-family:\'JetBrains Mono\',monospace;font-weight:700;color:{rp_fg};">'
                f'🏦 10Y 美債 {tnx_s}（日 {b1_s}｜5日 {b5_s}）</span>'
                f'<span style="color:#E2E8F0;">{rp_msg_e}</span></div>'
            )
        st.markdown(
            f'<div class="premarket-strip">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;margin-bottom:0.38rem;">'
            f'<span style="font-size:0.85rem;font-weight:700;color:#F1F5F9;">{_geo_badge("US")}美股即時 LIVE 科技龍頭速覽 '
            f'<span style="color:#38BDF8;font-weight:600;">[{_e(macro_bundle.get("tech_session_label", "LIVE"))}]</span>{post_hint}</span>'
            f'<span style="font-size:0.77rem;color:#FBBF24;font-weight:600;">{_e(macro_bundle.get("tech_sentiment", ""))}</span></div>'
            f'<div>{pills_html}</div>'
            f'{rp_html}'
            f"</div>",
            unsafe_allow_html=True,
        )

    # (3) 1-Line Global Macro Radar Summary + Collapsible Calendar Expander (auto-open ONLY if urgent S-tier!)
    macro_cal = macro_bundle.get("calendar") or {}
    if macro_cal.get("ok"):
        cal_sc = float(macro_cal.get("impact_score") or 0.0)
        cal_col = UP_COLOR if cal_sc > 1.0 else (DOWN_COLOR if cal_sc < -1.0 else AMBER)
        cal_bg = "rgba(255,83,112,0.14)" if cal_sc > 1.0 else ("rgba(0,212,170,0.14)" if cal_sc < -1.0 else "rgba(245,158,11,0.16)")
        st.markdown(
            f'<div class="cal-panel" style="border-left:4px solid {cal_col};">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;margin-bottom:0.18rem;">'
            f'<span style="font-size:0.86rem;font-weight:700;color:#F8FAFC;">📅 全球重磅總經數據雷達（PCE・CPI・非農・FOMC・GDP・央行）</span>'
            f'<span class="badge" style="margin:0;background:{cal_bg};color:{cal_col};">總經數據衝擊評分 {cal_sc:+.1f} / ±6</span></div>'
            f'<div style="font-size:0.8rem;color:#E2E8F0;line-height:1.48;">{_strip_flag_emojis(macro_cal.get("headline_alert", ""))}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )

        has_urgent_s_tier = any(
            ev.get("tier") == "S"
            for ev in (macro_cal.get("recent_released") or []) + (macro_cal.get("imminent_24h") or [])
        )
        with st.expander("📅 展開全球重磅總經日曆明細（過去 24H 已公布 vs 未來排程預警）", expanded=has_urgent_s_tier):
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
                        f'<div style="flex:1;"><span style="color:#94A3B8;font-family:\'JetBrains Mono\',monospace;">{_e(ev["dt_tw_short"])}</span> '
                        f'{_geo_badge(ev["country"])}<b style="color:#F8FAFC;">{_e(ev["zh_name"])}</b> '
                        f'<span style="background:{t_bg};color:{t_fg};padding:0.05rem 0.35rem;border-radius:5px;font-size:0.69rem;font-weight:700;">{_e(ev["tier"])}級</span><br>'
                        f'<span style="font-size:0.74rem;color:{imp_c};">💡 {_e(ev["plain_impact"])}</span></div>'
                        f'<div style="text-align:right;white-space:nowrap;font-family:\'JetBrains Mono\',monospace;">'
                        f'<span style="color:{imp_c};font-weight:700;font-size:0.85rem;">實 {_e(ev["actual_str"])}</span><br>'
                        f'<span style="color:#94A3B8;font-size:0.72rem;">預 {_e(ev["forecast_str"])}｜前 {_e(ev["previous_str"])}</span></div>'
                        f"</div>"
                    )
                body_l = "".join(rows_html) if rows_html else '<div style="font-size:0.8rem;color:#94A3B8;padding:0.4rem 0;">近 48 小時暫無 S/A 級總經數據公布。</div>'
                st.markdown(
                    f'<div class="cal-panel"><div style="font-weight:700;font-size:0.83rem;color:#F1F5F9;margin-bottom:0.32rem;">{rel_title}</div>{body_l}</div>',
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
                        f'<div style="flex:1;"><span style="color:#94A3B8;font-family:\'JetBrains Mono\',monospace;">{_e(ev["dt_tw_short"])}</span> '
                        f'{_geo_badge(ev["country"])}<b style="color:#F8FAFC;">{_e(ev["zh_name"])}</b> '
                        f'<span style="background:{t_bg};color:{t_fg};padding:0.05rem 0.35rem;border-radius:5px;font-size:0.69rem;font-weight:700;">{_e(badge_lbl)}</span></div>'
                        f'<div style="text-align:right;white-space:nowrap;font-family:\'JetBrains Mono\',monospace;font-size:0.74rem;color:#CBD5E1;">'
                        f'預 <b>{_e(ev["forecast_str"])}</b><br><span style="color:#94A3B8;">前 {_e(ev["previous_str"])}</span></div>'
                        f"</div>"
                    )
                body_r = "".join(rows_r) if rows_r else '<div style="font-size:0.8rem;color:#94A3B8;padding:0.4rem 0;">未來 3 週暫無排定事件。</div>'
                st.markdown(
                    f'<div class="cal-panel"><div style="font-weight:700;font-size:0.83rem;color:#F1F5F9;margin-bottom:0.32rem;">⏰ 未來重磅排程預警（台北時間・慎防雙巴）</div>{body_r}</div>',
                    unsafe_allow_html=True,
                )

    # (4) 🧱🛡️ R2 / R1 / S1 / S2 Support & Hard-to-Break Resistance Cards (Moved UP right above main K-line!)
    if sr_levels.get("available"):
        st.markdown('<div class="section-title">🧱🛡️ 全維度預估：強力壓力（難突破點位）與強力支撐點位</div>', unsafe_allow_html=True)
        imp_note = ""
        if sr_levels.get("premarket_implied_px") is not None and sr_levels.get("premarket_implied_pts") is not None:
            imp_pts = float(sr_levels["premarket_implied_pts"])
            imp_color = UP_COLOR if imp_pts > 0 else DOWN_COLOR
            imp_note = (
                f' ｜ {_geo_badge("US")}<b>美股連動隱含參考價：</b>'
                f'<span class="nowrap" style="color:{imp_color};font-weight:700;font-family:\'JetBrains Mono\',monospace;">'
                f'{sr_levels["premarket_implied_px"]:,.0f} ({imp_pts:+,.0f} 點)</span>'
            )
        wall_mode_lbl = "近兩週結算主戰場 Near OI" if sr_levels.get("wall_mode_used") == "near" else "全合約 OI"
        st.markdown(
            f'<div class="plain-hint">💡 融合期交所選擇權 CALL/PUT 最大大牆（{_e(sr_levels.get("wall_date") or latest["trade_date"])}・{wall_mode_lbl}）、外資 VWAP 成本、5/10/20/60MA 與波段高低點（基準 {sr_levels["ref_price"]:,.0f} ｜ 5MA {sr_levels["ma5"]:,.0f} / 20MA {sr_levels["ma20"]:,.0f} / 60MA {sr_levels["ma60"]:,.0f}）{imp_note}</div>',
            unsafe_allow_html=True,
        )
        sr_cols = st.columns(4)
        sr_specs = [
            ("R2", "🧱 強力壓力・難突破 (R2)", UP_COLOR, "rgba(255,83,112,0.16)", "#FF6B86"),
            ("R1", "🧱 短線反壓關卡 (R1)", ORANGE, "rgba(251,146,60,0.16)", "#FB923C"),
            ("S1", "🛡️ 短線防守關卡 (S1)", CYAN, "rgba(56,189,248,0.16)", "#38BDF8"),
            ("S2", "🛡️ 強力鐵板支撐 (S2)", DOWN_COLOR, "rgba(0,212,170,0.16)", "#00D4AA"),
        ]
        for col_slot, (key, title_txt, accent, b_bg, b_fg) in zip(sr_cols, sr_specs):
            lv = sr_levels[key]
            lv_px_s = f"{lv['price']:,.0f}"
            lv_dist_s = f"{lv['dist_pts']:+,.0f} 點"
            lv_pct_s = f"({lv['dist_pct']:+.2f}%)"
            with col_slot:
                card_html = (
                    f'<div class="sr-card" style="border-top-color:{accent};">'
                    f'<div><div class="kpi-label">{title_txt}</div>'
                    f'<div class="kpi-value" style="color:{accent};">{_nw(lv_px_s)}</div>'
                    f'<div class="kpi-sub">距現價：<b>{_nw(lv_dist_s)}</b> {_nw(lv_pct_s)}</div>'
                    f'<div><span class="badge" style="background:{b_bg};color:{b_fg};">{_e(lv["strength"])}</span></div></div>'
                    f'<div class="kpi-plain">💡 {_e(lv["plain_note"])}</div>'
                    f"</div>"
                )
                st.markdown(card_html, unsafe_allow_html=True)

    # (5) MAIN CHART: TX Full Candlestick vs Foreign Dual Cost Lines + S/R + Monthly Rollover Markers (Moved UP!)
    use_full_session = session_mode.startswith("台指期 全")
    o_col = "all_open" if use_full_session else "front_open"
    h_col = "all_high" if use_full_session else "front_high"
    l_col = "all_low" if use_full_session else "front_low"
    c_col = "all_close" if use_full_session else "front_close"
    k_label = "台指期「全」K 線（夜盤＋日盤合併）" if use_full_session else "台指期近月「日盤」K 線"

    st.markdown(f'<div class="section-title">{k_label} vs 外資持倉成本線、支撐壓力與換倉日</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="plain-hint">💡 看圖秘訣：K 線低於橘色外資 VWAP 成本線代表外資空單有獲利緩衝；紫色淡虛線標記每月「換倉」結算日，便於觀察換月跳空與成本變動。</div>',
        unsafe_allow_html=True,
    )

    # Explicitly sort full timeline ascending so every trace & annotation aligns oldest-left to newest-right
    full_dates = sorted(view_df["trade_date"].astype(str).unique().tolist())

    fig_main = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07,
        row_heights=[0.68, 0.32], specs=[[{"secondary_y": False}], [{"secondary_y": True}]],
    )
    use_vwap_band = cost_display_mode != "僅顯示版本 A（收盤加權）"
    band_cost_col = "avg_cost_vwap" if use_vwap_band else "avg_cost_close"

    # Only fill cost profit band on contiguous anchored rows (non-NaN when cost_start_date is set)
    band_df = view_df.dropna(subset=[band_cost_col]).sort_values("trade_date", ascending=True)
    if not band_df.empty:
        fig_main.add_trace(go.Scatter(x=band_df["trade_date"], y=band_df[band_cost_col], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"), row=1, col=1)
        fig_main.add_trace(go.Scatter(x=band_df["trade_date"], y=band_df[c_col], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(245,158,11,0.13)", name="外資獲利緩衝區", hoverinfo="skip"), row=1, col=1)

    fig_main.add_trace(
        go.Candlestick(
            x=view_df["trade_date"], open=view_df[o_col], high=view_df[h_col], low=view_df[l_col], close=view_df[c_col],
            name=k_label, increasing=dict(line=dict(color=UP_COLOR, width=1.2), fillcolor=UP_COLOR),
            decreasing=dict(line=dict(color=DOWN_COLOR, width=1.2), fillcolor=DOWN_COLOR),
        ),
        row=1, col=1,
    )
    if cost_display_mode in ("雙版本對照（收盤 + 真實 VWAP）", "僅顯示版本 A（收盤加權）"):
        fig_main.add_trace(go.Scatter(x=view_df["trade_date"], y=view_df["avg_cost_close"], mode="lines", connectgaps=False, name="外資成本 A（收盤）", line=dict(color=CYAN, width=2.2, dash="dash")), row=1, col=1)
    if cost_display_mode in ("雙版本對照（收盤 + 真實 VWAP）", "僅顯示版本 B（真實 VWAP）"):
        fig_main.add_trace(go.Scatter(x=view_df["trade_date"], y=view_df["avg_cost_vwap"], mode="lines", connectgaps=False, name="外資成本 B（真實 VWAP）", line=dict(color=AMBER, width=2.6)), row=1, col=1)
    if live_active:
        fig_main.add_hline(y=live_ref_price, line_color=PURPLE, line_width=1.6, line_dash="dot", row=1, col=1, annotation_text=f"{live_tx['active_label']} {live_ref_price:,.0f}", annotation_position="top right", annotation_font_color=PURPLE)
    if show_sr_lines and sr_levels.get("available"):
        for sr_key, sr_lbl, sr_col, sr_dash, sr_pos in [
            ("R2", "🧱 R2 難突破", UP_COLOR, "dash", "top left"),
            ("R1", "R1 短壓", ORANGE, "dot", "top left"),
            ("S1", "S1 短撐", CYAN, "dot", "bottom left"),
            ("S2", "🛡️ S2 鐵板支撐", DOWN_COLOR, "dash", "bottom left"),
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

    # Phase 4-3: Mark Monthly Settlement / Rollover Days on Main K-Line Chart
    if "is_rollover_day" in view_df.columns:
        roll_dates = view_df.loc[view_df["is_rollover_day"] == True, "trade_date"].tolist()  # noqa: E712
        for rd in roll_dates:
            fig_main.add_vline(
                x=rd,
                line_color="rgba(167, 139, 250, 0.35)",
                line_width=1.1,
                line_dash="dot",
                row=1,
                col=1,
            )
            fig_main.add_annotation(
                x=rd,
                y=1.0,
                yref="y domain",
                text="換倉",
                showarrow=False,
                font=dict(size=10, color="rgba(196, 181, 253, 0.78)"),
                yanchor="top",
                row=1,
                col=1,
            )

    fig_main.add_trace(go.Bar(x=view_df["trade_date"], y=view_df["net_oi"], name="外資大台淨未平倉(口)", marker_color=[DOWN_COLOR if v < 0 else UP_COLOR for v in view_df["net_oi"]], opacity=0.65), row=2, col=1, secondary_y=False)
    unreal_col = "unrealized_billion_vwap" if use_vwap_band else "unrealized_billion_close"
    fig_main.add_trace(go.Scatter(x=view_df["trade_date"], y=view_df[unreal_col], mode="lines", connectgaps=False, name="未實現損益(億元)", line=dict(color=AMBER, width=2.2)), row=2, col=1, secondary_y=True)

    apply_quant_layout(fig_main, height=580)
    fig_main.update_xaxes(type="category", categoryorder="array", categoryarray=full_dates)
    fig_main.update_yaxes(title_text="指數點位", tickformat=",", row=1, col=1)
    fig_main.update_yaxes(title_text="外資淨口數", tickformat=",", row=2, col=1, secondary_y=False)
    fig_main.update_yaxes(title_text="損益 (億元)", row=2, col=1, secondary_y=True, showgrid=False)
    st.plotly_chart(fig_main, width="stretch", theme=None)

    # (6) Bullish vs Bearish Evidence Split + 6-Pillar Scoreboard
    ev_l, ev_r = st.columns([1.05, 1.15])
    with ev_l:
        st.markdown('<div class="section-title">為什麼這樣判？多空關鍵證據對照</div>', unsafe_allow_html=True)
        bull_items = stance["bull_reasons"] or ["目前缺乏明確強多共振因子"]
        bear_items = stance["bear_reasons"] or ["目前無明顯重磅空方警訊"]
        bull_html = "".join([f"<li style='margin-bottom:0.25rem;'>{_e(x)}</li>" for x in bull_items])
        bear_html = "".join([f"<li style='margin-bottom:0.25rem;'>{_e(x)}</li>" for x in bear_items])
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
            half_w = min(50.0, abs(sc) / mx * 50.0) if mx > 0 else 0.0
            left_pos = 50.0 if sc >= 0 else (50.0 - half_w)
            st.markdown(
                f'<div class="factor-box">'
                f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.25rem;">'
                f'<span style="font-weight:600;color:#F1F5F9;font-size:0.83rem;">{_e(p["name"])}</span>'
                f'<span class="nowrap" style="font-family:\'JetBrains Mono\',monospace;font-weight:700;color:{p_color};font-size:0.83rem;">{sc:+.1f} / ±{int(mx)}</span></div>'
                f'<div style="position:relative;background:#1E293B;height:6px;border-radius:4px;overflow:hidden;margin-bottom:0.26rem;">'
                f'<div style="position:absolute;left:50%;top:0;bottom:0;width:1px;background:#64748B;"></div>'
                f'<div style="position:absolute;left:{left_pos:.1f}%;width:{half_w:.1f}%;height:100%;background:{p_color};"></div></div>'
                f'<div style="font-size:0.75rem;color:#CBD5E1;">{_e(p["note"])}</div></div>',
                unsafe_allow_html=True,
            )

    # (7) 4 Core Plain-Language KPI Cards (Phase 2-2 no-wrap units & <0 buffer copy + Phase 4-3 roll spread)
    st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
    k1, k2, k3, k4 = st.columns(4)
    net_oi = int(latest["net_oi"])
    oi_chg = int(latest["net_oi_change"])
    buf_vwap = float(latest["buffer_pts_vwap"]) if pd.notna(latest.get("buffer_pts_vwap")) else 0.0
    z60_val = float(latest["foreign_oi_z60"]) if pd.notna(latest.get("foreign_oi_z60")) else 0.0

    with k1:
        if net_oi < 0 and buf_vwap < 0:
            k1_plain = f"⚠️ 外資空單已反陷 {buf_vwap:+,.0f} 點套牢壓力，留意軋空回補！"
            k1_badge = "🚨 空單套牢・警戒軋空"
            k1_bbg, k1_bfg = "rgba(255,83,112,0.18)", "#FF6B86"
        elif net_oi < -50000:
            k1_plain = f"外資空單距 VWAP 成本有 {buf_vwap:+,.0f} 點緩衝（60日相對水位 Z={z60_val:+.2f}）"
            k1_badge = "📉 期貨偏空控盤"
            k1_bbg, k1_bfg = "rgba(0,212,170,0.16)", "#00D4AA"
        elif net_oi > 0 and buf_vwap < 0:
            k1_plain = f"⚠️ 外資多單面臨 {buf_vwap:+,.0f} 點套牢壓力，提防多殺多！"
            k1_badge = "⚠️ 多單套牢承壓"
            k1_bbg, k1_bfg = "rgba(245,158,11,0.18)", "#FBBF24"
        else:
            k1_plain = f"外資期貨相對水位 Z={z60_val:+.2f}，三大法人合計 {_fmt_int(latest.get('tx_inst_total_net_oi'), True)} 口"
            k1_badge = "🟡 偏空避險" if net_oi < 0 else "📈 偏多留倉"
            k1_bbg = "rgba(0,212,170,0.16)" if net_oi < 0 else "rgba(255,83,112,0.16)"
            k1_bfg = "#00D4AA" if net_oi < 0 else "#FF6B86"

        oi_3d_txt = _fmt_int(latest["foreign_oi_3d_chg"], True) + " 口"
        render_kpi_card(
            label="外資大台淨單（期貨主力）",
            value=f"{net_oi:+,} 口",
            value_color=DOWN_COLOR if net_oi < 0 else UP_COLOR,
            sub_html=(
                f"單日：<b>{_nw(f'{oi_chg:+,} 口')}</b> ｜ 3日：<b>{_nw(oi_3d_txt)}</b><br>"
                f"VWAP 成本：<b>{_fmt_num(latest.get('avg_cost_vwap'), ',.1f')}</b>（{_nw(f'{buf_vwap:+,.0f} 點')}）"
            ),
            plain_text=k1_plain,
            badge_text=k1_badge,
            badge_bg=k1_bbg,
            badge_fg=k1_bfg,
        )

    with k2:
        put_oi_v = latest.get("put_net_oi")
        put_val_v = latest.get("put_net_val_b")
        call_oi_v = latest.get("call_net_oi")
        call_val_v = latest.get("call_net_val_b")
        is_sp_trap = bool(latest.get("put_sp_val_flip")) if pd.notna(latest.get("put_sp_val_flip")) else False
        is_exp_wipe_k2 = bool(latest.get("put_expiry_wipeout")) if pd.notna(latest.get("put_expiry_wipeout")) else False
        k2_plain = (
            "⚠️ 賣 Put 口數為負但金額翻正，實為買價平 Put 避險、支撐鬆動！（註：買賣權雙邊同步大減為合約到期結算，非避險退潮）"
            if (is_sp_trap and is_exp_wipe_k2)
            else (
                "⚠️ 賣 Put 口數為負但金額翻正，實為買價平 Put 避險、支撐鬆動！"
                if is_sp_trap
                else (
                    "📌 買賣權未平倉雙邊同步大減屬週／月選到期自然結算，不視為避險退潮"
                    if is_exp_wipe_k2
                    else "詳見 Tab 2 追蹤外資與自營商買賣權是否對作"
                )
            )
        )
        render_kpi_card(
            label="外資 PUT 淨口數 × 金額",
            value=f"{_fmt_int(put_oi_v, True)} 口" if pd.notna(put_oi_v) else "—",
            value_color=AMBER if is_sp_trap else (DOWN_COLOR if (pd.notna(put_val_v) and put_val_v > 0) else UP_COLOR),
            sub_html=(
                f"PUT 金額：<b>{_nw(_fmt_num(put_val_v, '+.2f', ' 億'))}</b> ｜ 買 Put：<b>{_nw(_fmt_int(latest.get('put_buy_oi_chg'), True) + ' 口')}</b><br>"
                f"CALL：<b>{_nw(_fmt_int(call_oi_v, True) + ' 口')}</b> ｜ <b>{_nw(_fmt_num(call_val_v, '+.2f', ' 億'))}</b>"
            ),
            plain_text=k2_plain,
            badge_text="🚨 賣 Put 金額翻正警訊" if is_sp_trap else ("📌 合約結算歸零過濾" if is_exp_wipe_k2 else opt_diag.get("headline", "選擇權追蹤")[:16]),
            badge_bg="rgba(255,83,112,0.18)" if is_sp_trap else ("rgba(148,163,184,0.18)" if is_exp_wipe_k2 else "rgba(56,189,248,0.15)"),
            badge_fg="#FF6B86" if is_sp_trap else ("#CBD5E1" if is_exp_wipe_k2 else "#38BDF8"),
        )

    with k3:
        spec_n = latest.get("spec_near_net")
        spec_c = latest.get("spec_near_chg")
        tmf_r = float(latest["tmf_retail_ratio_pct"]) if pd.notna(latest["tmf_retail_ratio_pct"]) else 0.0
        render_kpi_card(
            label="十大特定法人 vs 微台散戶",
            value=f"{_fmt_int(spec_n, True)} 口" if pd.notna(spec_n) else "—",
            value_color=UP_COLOR if (pd.notna(spec_n) and spec_n > 0) else DOWN_COLOR,
            sub_html=(
                f"特法日變動：<b>{_nw(_fmt_int(spec_c, True) + ' 口')}</b> ｜ 前十大：<b>{_nw(_fmt_int(latest.get('top10_near_net'), True) + ' 口')}</b><br>"
                f"微台散戶：<b>{_nw(f'{tmf_r:+.2f}%')}</b> ｜ 小台：<b>{_nw(_fmt_num(latest.get('mtx_retail_ratio_pct'), '+.2f', '%'))}</b>"
            ),
            plain_text="特定法人看大戶方向、微台看散戶反指標（散戶 >+40% 反而不利多方）",
            badge_text="⚠️ 特定法人減碼多單" if (pd.notna(spec_c) and spec_c < -1000) else ("📈 特定法人偏多" if (pd.notna(spec_n) and spec_n > 0) else "📉 特定法人偏空"),
            badge_bg="rgba(245,158,11,0.16)" if (pd.notna(spec_c) and spec_c < -1000) else "rgba(56,189,248,0.16)",
            badge_fg="#FBBF24" if (pd.notna(spec_c) and spec_c < -1000) else "#38BDF8",
        )

    with k4:
        basis_pts = float(latest["basis_pts"]) if pd.notna(latest["basis_pts"]) else 0.0
        roll_sp = latest.get("roll_spread_pts")
        render_kpi_card(
            label="台指全振幅與期現／轉倉價差",
            value=_fmt_num(latest["basis_pts"], "+.2f", " 點"),
            value_color=UP_COLOR if basis_pts > 0 else DOWN_COLOR,
            sub_html=(
                f"全盤高/低：<b>{_fmt_num(latest.get('all_high'), ',.0f')}</b> / <b>{_fmt_num(latest.get('all_low'), ',.0f')}</b>（幅 {_nw(_fmt_num(latest.get('all_range_pts'), ',.0f'))}）<br>"
                f"近遠月價差：<b>{_nw(_fmt_num(roll_sp, '+.1f', ' 點'))}</b> ｜ 外資現貨：<b>{_nw(_fmt_num(latest.get('spot_foreign_net_b'), '+.1f', ' 億'))}</b>"
            ),
            plain_text="正價差代表期強於現；近遠月價差（次月－近月）可觀察轉倉成本與偏多/偏空貼水",
            badge_text="📈 正價差（期強於現）" if basis_pts > 0 else "📉 逆價差（空方貼水）",
            badge_bg="rgba(255,83,112,0.16)" if basis_pts > 0 else "rgba(0,212,170,0.16)",
            badge_fg="#FF6B86" if basis_pts > 0 else "#00D4AA",
        )

    st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)

    with st.expander("📖 30 秒白話指標速查表（看不懂術語點這裡）", expanded=False):
        glossary_df = pd.DataFrame(
            [
                {"指標名稱": "外資大台 Z-Score (Z60) 與三大合計", "一句白話解釋": "因投信 ETF 常態持有近 10 萬口大台多單對作外資，改看外資相對近 60 日水位 (Z-Score)＋三大法人合計淨單，更能反映真實籌碼轉折！"},
                {"指標名稱": "外資賣 Put 金額翻正（SP 背離）", "一句白話解釋": "外資賣權淨口數雖然是負的（看似賣 Put 守底），但賣權淨金額卻翻正（>0 億）！代表外資「賣便宜價外 Put＋買昂貴價平 Put 避險」，下方支撐正在鬆動。"},
                {"指標名稱": "選擇權 P/C Ratio 與 Max Pain", "一句白話解釋": "P/C Ratio > 120% 代表賣 Put 守底力量強（偏多），< 90% 代表賣 Call 壓盤重（偏空）；Max Pain 是讓選擇權莊家賠最少錢的結算引力點。"},
                {"指標名稱": "近遠月轉倉價差（次月－近月）", "一句白話解釋": "觀察結算換倉時法人是高價轉倉偏多（正值擴大）還是折價空頭轉倉（負值加深）。"},
                {"指標名稱": "台指期「全」", "一句白話解釋": "合併「盤後夜盤（15:00～05:00）」＋「一般日盤（08:45～13:45）」的完整走勢，不會漏掉美股引發的夜盤跳空。"},
                {"指標名稱": "微台／小台散戶多空比", "一句白話解釋": "反指標！散戶越愛逢低做多（> +40%）越容易再殺一段；散戶嚇到翻空（< 0%）反而常是底部。"},
            ]
        )
        st.dataframe(glossary_df, width="stretch", hide_index=True)

    # (8) Phase 4-2 & Phase 5: Deep Historical Stance Backtest (Expectancy, Payoff, PF, Regime Split & Equity Curve)
    with st.expander("📊 量化多空評分：過去歷史回測、期望值與多空段分層檢驗（純官方籌碼 P1~P5）", expanded=False):
        bt = load_cached_backtest(cache_key=db_cache_key)
        if not bt.get("available"):
            st.info("歷史交易日數尚不足以執行回測（需 >= 15 個交易日）。")
        else:
            ss = bt.get("strategy_summary") or {}
            st.caption(
                f"嚴格無未來函數（No Look-Ahead Bias）：逐日僅以當日收盤可得之官方籌碼（P1~P5 動態歸一化至 ±100）回測 "
                f"`{bt['start_date']}` ~ `{bt['end_date']}` 共 **{bt['total_days']}** 個交易日。"
                "以下理論策略未扣滑價、手續費與期交稅，僅供量化訊號有效性驗證。"
            )

            # Top 4 Strategy Edge Summary KPIs
            b1, b2, b3, b4 = st.columns(4)
            cum_s_pts = float(ss.get("cum_strategy_pts") or 0.0)
            cum_bh_pts = float(ss.get("cum_buy_hold_pts") or 0.0)
            exp_1d = ss.get("expectancy_1d")
            pf_1d = ss.get("profit_factor_1d")
            with b1:
                render_kpi_card(
                    label="理論策略累計點數 (1D 隔日進出)",
                    value=f"{cum_s_pts:+,.0f} 點",
                    value_color=UP_COLOR if cum_s_pts > 0 else DOWN_COLOR,
                    sub_html=f"買進持有對照：<b>{_nw(f'{cum_bh_pts:+,.0f} 點')}</b><br>最大回撤 (MDD)：<b>{_nw(_fmt_num(ss.get('max_drawdown_pts'), ',.0f', ' 點'))}</b>",
                    plain_text="偏多>=+12 做多、偏空<=-12 做空、觀望空手",
                )
            with b2:
                n_trades_str = f"{int(ss.get('total_trades') or 0)} 次"
                render_kpi_card(
                    label="單次訊號期望值 (Expectancy / 1D)",
                    value=_fmt_num(exp_1d, "+.1f", " 點"),
                    value_color=UP_COLOR if (exp_1d is not None and exp_1d > 0) else DOWN_COLOR,
                    sub_html=f"有效出手次數：<b>{_nw(n_trades_str)}</b><br>綜合 1D 勝率：<b>{_nw(_fmt_num(ss.get('win_rate_1d'), '.1f', '%'))}</b>",
                    plain_text="大於 0 代表平均每次出手具備正向點數優勢",
                )
            with b3:
                render_kpi_card(
                    label="獲利因子 (Profit Factor / 1D)",
                    value=_fmt_num(pf_1d, ".2f"),
                    value_color=UP_COLOR if (pf_1d is not None and pf_1d >= 1.2) else (AMBER if (pf_1d is not None and pf_1d >= 1.0) else DOWN_COLOR),
                    sub_html=f"總獲利點數 ÷ |總虧損點數|<br>盈虧比 (Payoff)：<b>{_nw(_fmt_num(ss.get('payoff_1d'), '.2f'))}</b>",
                    plain_text="> 1.2 具統計優勢，> 1.5 為強健系統",
                )
            with b4:
                render_kpi_card(
                    label="平均賺賠結構 (Avg Win / Loss)",
                    value=f"+{_fmt_num(ss.get('avg_win_1d'), ',.0f')} / {_fmt_num(ss.get('avg_loss_1d'), ',.0f')}",
                    value_color=CYAN,
                    sub_html=f"贏一次平均：<b>{_nw(_fmt_num(ss.get('avg_win_1d'), '+,.1f', ' 點'))}</b><br>輸一次平均：<b>{_nw(_fmt_num(ss.get('avg_loss_1d'), '+,.1f', ' 點'))}</b>",
                    plain_text="檢視是否「賺大賠小」而非只靠高勝率硬撐",
                )

            def _fmt_wr(stat: dict[str, Any], h: int) -> str:
                wr = stat.get(f"win_rate_{h}d")
                exp = stat.get(f"expectancy_{h}d")
                if wr is None or exp is None:
                    return "樣本不足"
                return f"{wr:.1f}% (期望 {exp:+.1f}點)"

            def _fmt_ratio(v: Any) -> str:
                if v is None:
                    return "—"
                return "∞" if float(v) >= 99.0 else f"{float(v):.2f}"

            st.markdown('<div class="section-title">1. 訊號勝率、期望值、盈虧比與獲利因子（1D / 3D / 5D）</div>', unsafe_allow_html=True)
            bt_display = pd.DataFrame(
                [
                    {
                        "訊號區間": "📈 偏多訊號 (分數 >= +12)",
                        "天數": bt["bullish"]["count"],
                        "1D 勝率 / 期望值": _fmt_wr(bt["bullish"], 1),
                        "1D 盈虧比 / PF": f"{_fmt_ratio(bt['bullish'].get('payoff_1d'))} / {_fmt_ratio(bt['bullish'].get('profit_factor_1d'))}",
                        "1D 均賺 / 均賠": f"{_fmt_num(bt['bullish'].get('avg_win_1d'), '+.0f')} / {_fmt_num(bt['bullish'].get('avg_loss_1d'), '+.0f')}",
                        "3D 勝率 / 期望值": _fmt_wr(bt["bullish"], 3),
                        "5D 勝率 / 期望值": _fmt_wr(bt["bullish"], 5),
                    },
                    {
                        "訊號區間": "📉 偏空訊號 (分數 <= -12)",
                        "天數": bt["bearish"]["count"],
                        "1D 勝率 / 期望值": _fmt_wr(bt["bearish"], 1),
                        "1D 盈虧比 / PF": f"{_fmt_ratio(bt['bearish'].get('payoff_1d'))} / {_fmt_ratio(bt['bearish'].get('profit_factor_1d'))}",
                        "1D 均賺 / 均賠": f"{_fmt_num(bt['bearish'].get('avg_win_1d'), '+.0f')} / {_fmt_num(bt['bearish'].get('avg_loss_1d'), '+.0f')}",
                        "3D 勝率 / 期望值": _fmt_wr(bt["bearish"], 3),
                        "5D 勝率 / 期望值": _fmt_wr(bt["bearish"], 5),
                    },
                    {
                        "訊號區間": "⏸️ 觀望區間 (-12 < 分數 < +12)",
                        "天數": bt["neutral"]["count"],
                        "1D 勝率 / 期望值": f"均絕對波動 {_fmt_num(bt['neutral'].get('avg_abs_1d_pts'), ',.0f', ' 點')}",
                        "1D 盈虧比 / PF": "空手觀望",
                        "1D 均賺 / 均賠": f"市場均 {_fmt_num(bt['neutral'].get('avg_pts_1d'), '+.1f')} 點",
                        "3D 勝率 / 期望值": f"市場均 {_fmt_num(bt['neutral'].get('avg_pts_3d'), '+.1f', ' 點')}",
                        "5D 勝率 / 期望值": f"市場均 {_fmt_num(bt['neutral'].get('avg_pts_5d'), '+.1f', ' 點')}",
                    },
                ]
            )
            st.dataframe(bt_display, width="stretch", hide_index=True)

            # Market Environment Regime Split Table (Above 20MA vs Below 20MA)
            reg = bt.get("regime_split") or {}
            if reg:
                st.markdown('<div class="section-title">2. 市場環境分層驗證（20MA 之上多頭段 vs 20MA 之下空頭段）</div>', unsafe_allow_html=True)
                reg_rows = []
                for r_key, r_label in [
                    ("above_ma20", "📈 多頭段（收盤 >= 20MA）"),
                    ("below_ma20", "📉 空頭段（收盤 < 20MA）"),
                ]:
                    r_blk = reg.get(r_key) or {}
                    for s_key, s_label in [("bullish", "偏多訊號 >= +12"), ("bearish", "偏空訊號 <= -12")]:
                        st_sub = r_blk.get(s_key) or {}
                        reg_rows.append(
                            {
                                "盤勢環境 (總天數)": f"{r_label} ({r_blk.get('total_days', 0)}天)",
                                "訊號方向": s_label,
                                "出手次數": st_sub.get("count", 0),
                                "1D 勝率 / 期望值": _fmt_wr(st_sub, 1),
                                "1D 盈虧比 / PF": f"{_fmt_ratio(st_sub.get('payoff_1d'))} / {_fmt_ratio(st_sub.get('profit_factor_1d'))}",
                                "3D 勝率 / 期望值": _fmt_wr(st_sub, 3),
                            }
                        )
                st.dataframe(pd.DataFrame(reg_rows), width="stretch", hide_index=True)

            # Phase 6 Step 4.1: Fine-Grained Score Buckets Table
            buckets = bt.get("score_buckets") or []
            if buckets:
                st.markdown('<div class="section-title">3. 精細分箱檢驗表（Score Buckets：極端訊號 vs 溫和訊號威力）</div>', unsafe_allow_html=True)
                bkt_rows = []
                for b in buckets:
                    is_neut = b.get("side") == "neutral"
                    bkt_rows.append(
                        {
                            "評分分箱": b["label"],
                            "天數 (佔比)": f"{b['count']} 天 ({b['pct_days']:.1f}%)",
                            "1D 勝率 / 期望值": (
                                f"市場均 {_fmt_num(b.get('avg_pts_1d'), '+.1f', ' 點')}"
                                if is_neut
                                else _fmt_wr(b, 1)
                            ),
                            "1D PF": "觀望" if is_neut else _fmt_ratio(b.get("profit_factor_1d")),
                            "3D 勝率 / 期望值": (
                                f"市場均 {_fmt_num(b.get('avg_pts_3d'), '+.1f', ' 點')}"
                                if is_neut
                                else _fmt_wr(b, 3)
                            ),
                            "3D PF": "觀望" if is_neut else _fmt_ratio(b.get("profit_factor_3d")),
                            "5D 勝率 / 期望值": (
                                f"市場均 {_fmt_num(b.get('avg_pts_5d'), '+.1f', ' 點')}"
                                if is_neut
                                else _fmt_wr(b, 5)
                            ),
                            "5D PF": "觀望" if is_neut else _fmt_ratio(b.get("profit_factor_5d")),
                        }
                    )
                st.dataframe(pd.DataFrame(bkt_rows), width="stretch", hide_index=True)

            # Phase 6 Step 4.2: Strict In-Sample (IS 60%) vs Out-of-Sample Blind Test (OOS 40%)
            is_oos = bt.get("is_oos_split") or {}
            if is_oos.get("is") and is_oos.get("oos"):
                st.markdown('<div class="section-title">4. 樣本內 (IS 前 60%) vs 樣本外盲測 (OOS 後 40%) 抗過擬合對照表</div>', unsafe_allow_html=True)
                is_blk = is_oos["is"]
                oos_blk = is_oos["oos"]
                is_s1 = is_blk.get("strategy_1d") or {}
                oos_s1 = oos_blk.get("strategy_1d") or {}
                st.caption(
                    f"**IS ({is_blk['start_date']} ~ {is_blk['end_date']}, {is_blk['total_days']}天)**："
                    f"分數均值 `{is_blk['score_mean']:+.1f}` / 中位數 `{is_blk['score_median']:+.1f}`｜"
                    f"1D 策略累計 `{float(is_s1.get('cum_strategy_pts') or 0):+,.0f}` 點（B&H `{float(is_s1.get('cum_buy_hold_pts') or 0):+,.0f}` 點，PF `{_fmt_ratio(is_s1.get('profit_factor'))}`）  \n"
                    f"**OOS 盲測 ({oos_blk['start_date']} ~ {oos_blk['end_date']}, {oos_blk['total_days']}天)**："
                    f"分數均值 `{oos_blk['score_mean']:+.1f}` / 中位數 `{oos_blk['score_median']:+.1f}`｜"
                    f"1D 策略累計 `{float(oos_s1.get('cum_strategy_pts') or 0):+,.0f}` 點（B&H `{float(oos_s1.get('cum_buy_hold_pts') or 0):+,.0f}` 點，PF `{_fmt_ratio(oos_s1.get('profit_factor'))}`）"
                )
                io_rows = []
                for p_key in ("is", "oos"):
                    p_blk = is_oos[p_key]
                    p_tag = f"{p_blk['label']} ({p_blk['start_date'][5:]}~{p_blk['end_date'][5:]})"
                    for s_key, s_lbl in [
                        ("bullish", "📈 偏多訊號 >= +12"),
                        ("bearish", "📉 偏空訊號 <= -12"),
                        ("extreme_bear", "🔻 強空極端 <= -25"),
                    ]:
                        st_sub = p_blk.get(s_key) or {}
                        pct_d = round(st_sub.get("count", 0) / max(1, p_blk["total_days"]) * 100.0, 1)
                        io_rows.append(
                            {
                                "檢驗期間": p_tag,
                                "訊號類型": s_lbl,
                                "天數 (佔比)": f"{st_sub.get('count', 0)} ({pct_d:.1f}%)",
                                "1D 勝率 / 期望值": _fmt_wr(st_sub, 1),
                                "1D PF": _fmt_ratio(st_sub.get("profit_factor_1d")),
                                "3D 勝率 / 期望值": _fmt_wr(st_sub, 3),
                                "3D PF": _fmt_ratio(st_sub.get("profit_factor_3d")),
                            }
                        )
                st.dataframe(pd.DataFrame(io_rows), width="stretch", hide_index=True)

            # Phase 6 Step 4.3: Five-Pillar Distribution Health Table
            p_health = bt.get("pillar_health") or []
            if p_health:
                st.markdown('<div class="section-title">5. 五大維度 250 日分佈健康表（去偏校準檢核：防單邊鎖死偏移）</div>', unsafe_allow_html=True)
                ph_rows = [
                    {
                        "籌碼維度": ph["name"],
                        "滿分": f"±{ph['max_abs']}",
                        "均值 (Mean)": f"{ph['mean']:+.2f}",
                        "中位數 (Median)": f"{ph['median']:+.2f}",
                        "標準差 (Std)": f"{ph['std']:.2f}",
                        "P10 ~ P90 區間": f"{ph['p10']:+.1f} ~ {ph['p90']:+.1f}",
                        "健康狀態": ph["status"],
                    }
                    for ph in p_health
                ]
                st.dataframe(pd.DataFrame(ph_rows), width="stretch", hide_index=True)

            hdf = bt["history_df"].sort_values("trade_date", ascending=True)
            bt_dates = hdf["trade_date"].astype(str).tolist()

            # Chart A: Theoretical Strategy Cumulative Points vs Buy & Hold Curve
            st.markdown('<div class="section-title">6. 理論策略累計點數 vs 台指期買進持有（Buy & Hold）對照曲線</div>', unsafe_allow_html=True)
            fig_eq = go.Figure()
            fig_eq.add_trace(
                go.Scatter(
                    x=bt_dates,
                    y=hdf["cum_strategy_pts"],
                    mode="lines",
                    name="量化訊號理論累計點數（>=+12多 / <=-12空）",
                    line=dict(color=UP_COLOR, width=2.6),
                    fill="tozeroy",
                    fillcolor="rgba(255, 83, 112, 0.10)",
                    hovertemplate="策略累計: %{y:+,.0f} 點<extra></extra>",
                )
            )
            fig_eq.add_trace(
                go.Scatter(
                    x=bt_dates,
                    y=hdf["cum_buy_hold_pts"],
                    mode="lines",
                    name="台指期買進持有 (Buy & Hold)",
                    line=dict(color=CYAN, width=2.0, dash="dash"),
                    hovertemplate="買進持有: %{y:+,.0f} 點<extra></extra>",
                )
            )
            fig_eq.add_hline(y=0, line_dash="dot", line_color="#64748B")
            apply_quant_layout(fig_eq, height=340)
            fig_eq.update_xaxes(type="category", categoryorder="array", categoryarray=bt_dates, nticks=7)
            fig_eq.update_yaxes(title_text="累計點數 (未扣成本)", tickformat=",")
            st.plotly_chart(fig_eq, width="stretch", theme=None)

            # Chart B: Daily Historical Score Bars vs TX Futures Close
            fig_bt = make_subplots(specs=[[{"secondary_y": True}]])
            fig_bt.add_trace(
                go.Bar(
                    x=bt_dates,
                    y=hdf["hist_score"],
                    name="歷史多空評分 (P1~P5)",
                    marker_color=[UP_COLOR if s >= 12 else (DOWN_COLOR if s <= -12 else "#64748B") for s in hdf["hist_score"]],
                    opacity=0.68,
                    hovertemplate="歷史分數: %{y:+.1f}<extra></extra>",
                ),
                secondary_y=True,
            )
            fig_bt.add_trace(
                go.Scatter(
                    x=bt_dates,
                    y=hdf["front_close"],
                    mode="lines",
                    name="台指期收盤價",
                    line=dict(color="#F8FAFC", width=2.4),
                    hovertemplate="收盤: %{y:,.0f}<extra></extra>",
                ),
                secondary_y=False,
            )
            fig_bt.add_hline(y=12, line_dash="dash", line_color=UP_COLOR, secondary_y=True, annotation_text="+12 偏多線", annotation_position="top left")
            fig_bt.add_hline(y=-12, line_dash="dash", line_color=DOWN_COLOR, secondary_y=True, annotation_text="-12 偏空線", annotation_position="bottom left")
            apply_quant_layout(fig_bt, height=350)
            fig_bt.update_xaxes(type="category", categoryorder="array", categoryarray=bt_dates, nticks=7)
            fig_bt.update_yaxes(title_text="台指期收盤價", tickformat=",", secondary_y=False)
            fig_bt.update_yaxes(title_text="歷史多空分數 (±100)", range=[-100, 100], secondary_y=True, showgrid=False)
            st.plotly_chart(fig_bt, width="stretch", theme=None)


# ===========================================================================
# TAB 2: 外資選擇權買賣權（CALL / PUT 口數×金額背離 + TXO 大牆 + 自營商對照）
# ===========================================================================
with tab2:
    st.markdown('<div class="section-title">外資選擇權買賣權（CALL / PUT 口數 × 金額背離追蹤）</div>', unsafe_allow_html=True)

    if not opt_diag["available"]:
        st.warning("尚未同步期交所選擇權買賣權資料，請點擊左側「🔄 一鍵增量更新官方最新數據」。")
    else:
        panel_cls = "alert-panel-bull" if opt_diag["severity"] == "bullish" else "alert-panel"
        bullets_html = "".join([f"<li style='margin-bottom:0.3rem;'>{_md_inline_to_html(b)}</li>" for b in opt_diag["bullets"]])
        st.markdown(
            f'<div class="{panel_cls}">'
            f'<div style="font-size:1.03rem;font-weight:700;color:#F8FAFC;margin-bottom:0.42rem;">{_e(opt_diag["headline"])}</div>'
            f'<ul style="margin:0;padding-left:1.2rem;font-size:0.85rem;color:#E2E8F0;line-height:1.55;">{bullets_html}</ul>'
            f"</div>",
            unsafe_allow_html=True,
        )

        # 4 Options + Top-10 KPI Cards (clean concise titles, nowrap units, alert in badge)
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
        is_sp_flip_tab2 = bool(latest.get("put_sp_val_flip")) if pd.notna(latest.get("put_sp_val_flip")) else False
        is_hedge_surge_tab2 = bool(latest.get("put_hedge_surge")) if pd.notna(latest.get("put_hedge_surge")) else False
        is_exp_wipe_tab2 = bool(latest.get("put_expiry_wipeout")) if pd.notna(latest.get("put_expiry_wipeout")) else False

        with o1:
            p_buy_txt = f"{int(latest['put_buy_oi']):,} 口"
            p_sell_txt = f"{int(latest['put_sell_oi']):,} 口"
            render_kpi_card(
                label=f"外資賣權 PUT 淨未平倉 ({latest['trade_date'][5:]})",
                value=f"{put_oi:+,} 口",
                value_color=UP_COLOR if (put_oi < 0 and put_val < 0) else AMBER,
                sub_html=f"單日增減：<b>{_nw(f'{put_oi_chg:+,} 口')}</b> ｜ 連賣 Put：<b>{_nw(f'{sp_streak} 天')}</b><br>買方 {_nw(p_buy_txt)} vs 賣方 {_nw(p_sell_txt)}",
                plain_text="口數負＝淨賣 Put (SP)；但若金額同時翻正代表下檔支撐在鬆動！",
            )
        with o2:
            o2_badge = (
                "🚨 翻正承壓警訊"
                if is_sp_flip_tab2
                else ("🚨 避險急買" if is_hedge_surge_tab2 else ("📌 合約結算歸零" if is_exp_wipe_tab2 else None))
            )
            o2_bbg = "rgba(255,83,112,0.18)" if (is_sp_flip_tab2 or is_hedge_surge_tab2) else "rgba(148,163,184,0.18)"
            o2_bfg = "#FF6B86" if (is_sp_flip_tab2 or is_hedge_surge_tab2) else "#CBD5E1"
            o2_plain = (
                "賣 Put 金額翻正承壓；買賣權同步大減屬合約到期結算，非避險退潮！"
                if (is_sp_flip_tab2 and is_exp_wipe_tab2)
                else (
                    "單日急買賣權避險 + 金額翻正＝防急殺警訊！"
                    if (put_val > 0 or is_hedge_surge_tab2)
                    else (
                        "買賣權未平倉雙邊大減屬到期自然結算，非避險退潮"
                        if is_exp_wipe_tab2
                        else "負值越大代表外資賣 Put 守底越穩"
                    )
                )
            )
            render_kpi_card(
                label="賣權 PUT 淨金額（億元）",
                value=f"{put_val:+.2f} 億",
                value_color=UP_COLOR if put_val > 0 else DOWN_COLOR,
                sub_html=f"前日淨金額：<b>{_nw(_fmt_num(put_val_prev, '+.2f', ' 億'))}</b><br>買進賣權日增：<b>{_nw(f'{put_buy_chg:+,} 口')}</b>",
                badge_text=o2_badge,
                badge_bg=o2_bbg,
                badge_fg=o2_bfg,
                plain_text=o2_plain,
            )
        with o3:
            render_kpi_card(
                label="外資買權 CALL 淨未平倉",
                value=f"{call_oi:+,} 口",
                value_color=UP_COLOR if (call_oi > 0 and call_val > 0) else DOWN_COLOR,
                sub_html=f"單日增減：<b>{_nw(f'{call_oi_chg:+,} 口')}</b><br>CALL 金額：<b>{_nw(f'{call_val:+.2f} 億')}</b>（日 {_nw(f'{call_val_chg:+.2f} 億')}）",
                plain_text="正口數＋正金額＝押漲；若金額單日急縮代表多方追價退潮",
            )
        with o4:
            spec_n = latest.get("spec_near_net")
            spec_c = latest.get("spec_near_chg")
            render_kpi_card(
                label="台指期十大特定法人（近月）",
                value=f"{_fmt_int(spec_n, True)} 口" if pd.notna(spec_n) else "—",
                value_color=UP_COLOR if (pd.notna(spec_n) and spec_n > 0) else DOWN_COLOR,
                sub_html=f"單日增減：<b>{_nw(_fmt_int(spec_c, True) + ' 口')}</b><br>前十大：<b>{_nw(_fmt_int(latest.get('top10_near_net'), True) + ' 口')}</b> ｜ 非特法：<b>{_nw(_fmt_int(latest.get('nonspec_near_net'), True) + ' 口')}</b>",
                plain_text="特定法人＝外資/自營/大機構主力，看他們近月多單增減最準",
            )

        # Chart 1: Foreign PUT Net OI vs Net Value
        st.markdown('<div class="section-title">外資賣權 (PUT) 淨口數 vs 淨金額（億元）— SP 金額翻正背離圖</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="plain-hint">💡 必看背離訊號：下方紅柱（賣 Put 淨口數為負）期間，如果白色折線（賣權淨金額）往上衝破 0 億紅虛線翻正，代表外資其實在買價平貴 Put 避險、下方支撐開始鬆動！</div>',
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
        apply_quant_layout(fig_put, height=390)
        fig_put.update_yaxes(title_text="賣權淨口數 (口)", tickformat=",", secondary_y=False)
        fig_put.update_yaxes(title_text="賣權淨金額 (億元)", secondary_y=True, showgrid=False)
        st.plotly_chart(fig_put, width="stretch", theme=None)

        # Chart 2: Foreign CALL Net OI vs Net Value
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
        apply_quant_layout(fig_call, height=360)
        fig_call.update_yaxes(title_text="買權淨口數 (口)", tickformat=",", secondary_y=False)
        fig_call.update_yaxes(title_text="買權淨金額 (億元)", secondary_y=True, showgrid=False)
        st.plotly_chart(fig_call, width="stretch", theme=None)

        # Chart 3: TXO Strike-by-Strike OI Walls (Phase 3-2 Near/Total Toggle + Phase 4-3 P/C Ratio & Max Pain!)
        wall_df = sr_levels.get("wall_chart_df") if sr_levels.get("available") else pd.DataFrame()
        if wall_df is not None and not wall_df.empty:
            st.markdown(
                f'<div class="section-title">期交所臺指選擇權 (TXO) 各履約價未平倉大牆（{_e(sr_levels.get("wall_date", ""))} 莊家天花板 vs 地板）</div>',
                unsafe_allow_html=True,
            )
            wall_view_mode = st.radio(
                "選擇權未平倉口數口徑",
                options=["近兩週結算主戰場 (Near OI)", "全合約總未平倉 (Total OI)"],
                index=0,
                horizontal=True,
            )
            wall_y_col = "near_oi" if (wall_view_mode.startswith("近兩週") and wall_df["near_oi"].sum() > 0) else "oi"

            pc_near = sr_levels.get("pc_oi_ratio_near_pct")
            pc_all = sr_levels.get("pc_oi_ratio_all_pct")
            max_pain = sr_levels.get("max_pain_strike")
            pc_sent = sr_levels.get("pc_sentiment", "")

            c_sorted = wall_df[(wall_df["option_type"] == "CALL") & (wall_df["strike"] > live_ref_price)].sort_values(wall_y_col, ascending=False).head(3)
            p_sorted = wall_df[(wall_df["option_type"] == "PUT") & (wall_df["strike"] < live_ref_price)].sort_values(wall_y_col, ascending=False).head(3)
            c_top_str = " / ".join([f"{int(r.strike):,}({int(getattr(r, wall_y_col)):,}口)" for r in c_sorted.itertuples()]) or "無"
            p_top_str = " / ".join([f"{int(r.strike):,}({int(getattr(r, wall_y_col)):,}口)" for r in p_sorted.itertuples()]) or "無"

            st.markdown(
                f'<div class="plain-hint">💡 <b>P/C Ratio（未平倉比）</b>：近兩週 <b>{_nw(_fmt_num(pc_near, ".1f", "%"))}</b> ｜ 全合約 <b>{_nw(_fmt_num(pc_all, ".1f", "%"))}</b>（{_e(pc_sent)}）'
                f' ｜ 🎯 <b>近兩週 Max Pain 最大痛點</b>：<b style="color:{PURPLE};">{_fmt_int(max_pain)}</b><br>'
                f'上檔 CALL 最大壓力牆：<b>{_e(c_top_str)}</b> ｜ 下檔 PUT 最大支撐地板：<b>{_e(p_top_str)}</b></div>',
                unsafe_allow_html=True,
            )
            c_bars = wall_df[wall_df["option_type"] == "CALL"].sort_values("strike")
            p_bars = wall_df[wall_df["option_type"] == "PUT"].sort_values("strike")
            fig_walls = go.Figure()
            fig_walls.add_trace(
                go.Bar(
                    x=c_bars["strike"], y=c_bars[wall_y_col], name="CALL 買權未平倉（上檔壓力牆）",
                    marker_color=UP_COLOR, opacity=0.82,
                    hovertemplate="履約價 %{x:,.0f}｜CALL OI: %{y:,} 口<extra></extra>",
                )
            )
            fig_walls.add_trace(
                go.Bar(
                    x=p_bars["strike"], y=p_bars[wall_y_col], name="PUT 賣權未平倉（下檔支撐地板）",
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
            if max_pain is not None:
                fig_walls.add_vline(
                    x=max_pain,
                    line_color=PURPLE,
                    line_width=2.0,
                    line_dash="dot",
                    annotation_text=f"Max Pain {max_pain:,}",
                    annotation_position="top left",
                    annotation_yshift=10,
                    annotation_font_color=PURPLE,
                )
            apply_quant_layout(fig_walls, height=370)
            fig_walls.update_layout(barmode="group")
            fig_walls.update_xaxes(type="linear", tickformat=",d", dtick=500, title_text="選擇權履約價 (Strike)")
            fig_walls.update_yaxes(title_text="近兩週未平倉量 (口)" if wall_y_col == "near_oi" else "全合約未平倉量 (口)", tickformat=",")
            st.plotly_chart(fig_walls, width="stretch", theme=None)

        # Tables: Foreign + Total Inst + Top-10 Large Traders (Phase 4-1 upgraded!)
        t_left, t_right = st.columns(2)
        with t_left:
            st.markdown(f'<div class="section-title">外資與三大法人期權淨未平倉總覽 ({_e(latest["trade_date"])})</div>', unsafe_allow_html=True)
            foreign_summary_df = pd.DataFrame(
                [
                    {"商品項目": "外資大台 (TX) 淨未平倉", "合計口數": _fmt_int(latest["net_oi"], True), "單日增減": _fmt_int(latest["net_oi_change"], True), "白話解讀": f"60日相對水位 Z={_fmt_num(latest.get('foreign_oi_z60'), '+.2f')}"},
                    {"商品項目": "外資小台 (MTX) 淨未平倉", "合計口數": _fmt_int(latest.get("mtx_foreign_net_oi"), True), "單日增減": _fmt_int(latest.get("mtx_foreign_net_chg"), True), "白話解讀": "短線靈活調節（4口＝1大台）"},
                    {"商品項目": "外資微台 (TMF) 淨未平倉", "合計口數": _fmt_int(latest.get("tmf_foreign_net_oi"), True), "單日增減": _fmt_int(latest.get("tmf_foreign_net_chg"), True), "白話解讀": "與散戶對作籌碼（20口＝1大台）"},
                    {"商品項目": "★ 外資期貨總大台當量", "合計口數": _fmt_int(latest.get("foreign_tx_equiv_oi"), True), "單日增減": "—", "白話解讀": "大台 + 小台/4 + 微台/20 合併口數"},
                    {"商品項目": "★ 三大法人大台合計", "合計口數": _fmt_int(latest.get("tx_inst_total_net_oi"), True), "單日增減": _fmt_int(latest.get("tx_inst_total_net_chg"), True), "白話解讀": f"投信 {_fmt_int(latest.get('tx_trust_net_oi'), True)} ｜ 自營 {_fmt_int(latest.get('tx_dealer_net_oi'), True)}"},
                    {"商品項目": "外資 CALL 買權淨未平倉", "合計口數": _fmt_int(latest["call_net_oi"], True), "單日增減": _fmt_int(latest["call_net_oi_chg"], True), "白話解讀": f"淨金額 {call_val:+.2f} 億（日 {call_val_chg:+.2f} 億）"},
                    {"商品項目": "外資 PUT 賣權淨未平倉", "合計口數": _fmt_int(latest["put_net_oi"], True), "單日增減": _fmt_int(latest["put_net_oi_chg"], True), "白話解讀": f"淨金額 {put_val:+.2f} 億（買Put增 {put_buy_chg:+,} 口）"},
                ]
            )
            st.dataframe(foreign_summary_df, width="stretch", hide_index=True)

        with t_right:
            st.markdown(f'<div class="section-title">台指期十大交易人未平倉 ({_e(latest["trade_date"])})</div>', unsafe_allow_html=True)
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

        # Phase 4-3: Foreign vs Dealer (選擇權莊家) Options Positioning Contrast
        if pd.notna(latest.get("dealer_call_net_oi")):
            st.markdown('<div class="section-title">🏦 外資 vs 自營商（選擇權莊家）買賣權金額動向對照</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="plain-hint">💡 自營商通常是市場造市與賣方莊家；當外資與自營商在 CALL / PUT 淨金額呈現「同向押注」時趨勢較明確，若「大幅對作」則容易區間震盪洗盤。</div>',
                unsafe_allow_html=True,
            )
            dl_l, dl_r = st.columns([1.15, 1.0])
            d_call_oi = int(latest["dealer_call_net_oi"])
            d_call_val = float(latest["dealer_call_net_val_b"])
            d_put_oi = int(latest["dealer_put_net_oi"])
            d_put_val = float(latest["dealer_put_net_val_b"])
            f_bull_val = float(latest.get("opt_net_bull_val_b") or 0.0)
            d_bull_val = float(latest.get("dealer_net_bull_val_b") or 0.0)

            with dl_l:
                contrast_df = pd.DataFrame(
                    [
                        {
                            "法人角色": "外資及陸資",
                            "CALL 淨口數": _fmt_int(call_oi, True),
                            "CALL 淨金額": f"{call_val:+.2f} 億",
                            "PUT 淨口數": _fmt_int(put_oi, True),
                            "PUT 淨金額": f"{put_val:+.2f} 億",
                            "淨偏多金額 (CALL-PUT)": f"{f_bull_val:+.2f} 億",
                        },
                        {
                            "法人角色": "自營商（莊家）",
                            "CALL 淨口數": _fmt_int(d_call_oi, True),
                            "CALL 淨金額": f"{d_call_val:+.2f} 億",
                            "PUT 淨口數": _fmt_int(d_put_oi, True),
                            "PUT 淨金額": f"{d_put_val:+.2f} 億",
                            "淨偏多金額 (CALL-PUT)": f"{d_bull_val:+.2f} 億",
                        },
                    ]
                )
                st.dataframe(contrast_df, width="stretch", hide_index=True)

            with dl_r:
                fig_fd = go.Figure()
                cats = ["CALL 淨金額", "PUT 淨金額", "淨偏多金額 (C-P)"]
                fig_fd.add_trace(
                    go.Bar(name="外資 (億元)", x=cats, y=[call_val, put_val, f_bull_val], marker_color=CYAN, opacity=0.85)
                )
                fig_fd.add_trace(
                    go.Bar(name="自營商莊家 (億元)", x=cats, y=[d_call_val, d_put_val, d_bull_val], marker_color=AMBER, opacity=0.85)
                )
                fig_fd.add_hline(y=0, line_color="#64748B", line_dash="dot")
                apply_quant_layout(fig_fd, height=230)
                fig_fd.update_layout(barmode="group", margin=dict(l=45, r=20, t=36, b=36))
                fig_fd.update_xaxes(type="category", categoryorder="trace")
                fig_fd.update_yaxes(title_text="億元")
                st.plotly_chart(fig_fd, width="stretch", theme=None)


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
            sub_html=f"散戶淨單：<b>{_nw(_fmt_int(latest['tmf_retail_net_oi'], True) + ' 口')}</b><br>全市場總 OI：<b>{_nw(_fmt_int(latest['tmf_total_oi']) + ' 口')}</b>",
            plain_text="> +40% 過熱接刀（偏空）；< 0% 散戶翻空（偏多買訊）",
        )
    with r2:
        mtx_r = float(latest["mtx_retail_ratio_pct"]) if pd.notna(latest["mtx_retail_ratio_pct"]) else 0.0
        render_kpi_card(
            label="小台 (MTX) 散戶多空比",
            value=_fmt_num(latest["mtx_retail_ratio_pct"], "+.2f", "%"),
            value_color=UP_COLOR if mtx_r > 25 else CYAN,
            sub_html=f"散戶淨單：<b>{_nw(_fmt_int(latest['mtx_retail_net_oi'], True) + ' 口')}</b><br>全市場總 OI：<b>{_nw(_fmt_int(latest['mtx_total_oi']) + ' 口')}</b>",
            plain_text="中實戶與散戶指標，與微台同步飆高時須提防回殺",
        )
    with r3:
        m5_pct = float(latest["margin_5d_chg_pct"]) if pd.notna(latest["margin_5d_chg_pct"]) else 0.0
        m5_b = float(latest["margin_5d_chg_billion"]) if pd.notna(latest["margin_5d_chg_billion"]) else 0.0
        mg_lbl = f"（{mg_as_of[5:]} 暫沿用）" if latest.get("margin_is_pending") and len(mg_as_of) >= 10 else ""
        render_kpi_card(
            label=f"大盤融資餘額{mg_lbl}",
            value=_fmt_num(latest.get("margin_balance_billion"), ",.2f", " 億"),
            value_color=DOWN_COLOR if m5_pct < 0 else UP_COLOR,
            sub_html=f"單日增減：<b>{_nw(_fmt_num(latest.get('margin_change_billion'), '+.2f', ' 億'))}</b><br>近 5 日清洗：<b>{_nw(f'{m5_b:+.2f} 億')} {_nw(f'({m5_pct:+.2f}%)')}</b>",
            plain_text="近 5 日大減 5% 以上才算徹底斷頭洗盤" if m5_pct < 0 else "融資仍在增加，散戶槓桿偏重",
        )
    with r4:
        spot_t = float(latest["spot_total_net_b"]) if pd.notna(latest.get("spot_total_net_b")) else 0.0
        render_kpi_card(
            label="三大法人現貨買賣超",
            value=_fmt_num(latest.get("spot_total_net_b"), "+.2f", " 億"),
            value_color=UP_COLOR if spot_t > 0 else DOWN_COLOR,
            sub_html=f"外資現貨：<b>{_nw(_fmt_num(latest.get('spot_foreign_net_b'), '+.2f', ' 億'))}</b><br>投信：<b>{_nw(_fmt_num(latest.get('spot_trust_net_b'), '+.2f', ' 億'))}</b> ｜ 自營：<b>{_nw(_fmt_num(latest.get('spot_dealer_net_b'), '+.2f', ' 億'))}</b>",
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
    fig_retail.update_yaxes(title_text="台指期點位", tickformat=",", secondary_y=False)
    fig_retail.update_yaxes(title_text="散戶多空比 (%)", ticksuffix="%", secondary_y=True, showgrid=False)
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
    fig_margin.update_yaxes(title_text="加權指數", tickformat=",", row=1, col=1, secondary_y=False)
    fig_margin.update_yaxes(title_text="融資餘額 (億)", tickformat=",", row=1, col=1, secondary_y=True, showgrid=False)
    fig_margin.update_yaxes(title_text="融資日增減 (億)", row=2, col=1, secondary_y=False)
    fig_margin.update_yaxes(title_text="外資現貨 (億)", row=2, col=1, secondary_y=True, showgrid=False)
    st.plotly_chart(fig_margin, width="stretch", theme=None)


# ===========================================================================
# TAB 4: AI 多空戰報（Phase 1-1 無自動付費觸發＋PIN門禁＋10秒冷卻；Phase 2-3 美股局部刷新）
# ===========================================================================

@st.fragment(run_every=60 if auto_refresh_live else None)
def render_us_live_monitor_fragment() -> None:
    mb = load_cached_macro()
    th_l, th_r = st.columns([6.0, 1.4], vertical_alignment="center")
    with th_l:
        st.markdown(
            f'<div class="section-title">{_geo_badge("US")}美股盤前／盤中／盤後 LIVE 關鍵科技股監控（SOXX・NVDA・AMD・TSM・MU・ANT・AVGO・NQ=F）</div>',
            unsafe_allow_html=True,
        )
    with th_r:
        if st.button("⚡ 刷新美股 LIVE", width="stretch", help="重新抓取 Yahoo Finance 最新 5 分 K 延伸時段報價", key="btn_refresh_us_frag"):
            load_cached_macro.clear()
            st.rerun(scope="fragment")

    st.markdown(
        f'<div class="plain-hint">💡 <b>{_e(mb.get("tech_sentiment", ""))}</b> ｜ 抓取時間：{_e(mb.get("fetched_at", ""))}（盤後時段自動顯示「正規盤＋盤後累計總漲跌」，盤前時段顯示「盤前即時變動」）</div>',
        unsafe_allow_html=True,
    )

    tech_list = mb.get("tech_quotes", [])
    if tech_list:
        t_row1 = st.columns(4)
        t_row2 = st.columns(4)
        for idx, q in enumerate(tech_list[:8]):
            col_slot = t_row1[idx] if idx < 4 else t_row2[idx - 4]
            with col_slot:
                if q.get("ok"):
                    eff_pct = _eff_pct(q)
                    q_color = UP_COLOR if eff_pct > 0 else (DOWN_COLOR if eff_pct < 0 else TEXT_COLOR)
                    sess_badge = str(q.get("session_label") or "LIVE")
                    if sess_badge == "🌃 盤後 LIVE":
                        reg_c = float(q.get("reg_change_pct") or 0.0)
                        ext_c = float(q.get("ext_change_pct") or 0.0)
                        sub_line = (
                            f"累計總漲跌：<b>{_nw(f'{eff_pct:+.2f}%')}</b><br>"
                            f"正規盤 <b>{_nw(f'{reg_c:+.2f}%')}</b> ｜ 盤後 <b>{_nw(f'{ext_c:+.2f}%')}</b><br>"
                            f"<span style='color:#94A3B8;'>更新：{_e(q['as_of'])}</span>"
                        )
                    elif q.get("is_extended") and q.get("reg_price") is not None:
                        sub_line = (
                            f"盤前漲跌：<b>{_nw(f'{eff_pct:+.2f}%')}</b><br>"
                            f"正規收盤：<b>{q['reg_price']:,.2f}</b> ｜ 更新：{_e(q['as_of'])}"
                        )
                    else:
                        sub_line = f"即時漲跌：<b>{_nw(f'{eff_pct:+.2f}%')}</b><br>更新：{_e(q['as_of'])}"

                    b_bg = "rgba(56,189,248,0.18)" if q.get("is_extended") or q.get("kind") == "future" else "rgba(148,163,184,0.16)"
                    b_fg = "#38BDF8" if q.get("is_extended") or q.get("kind") == "future" else "#CBD5E1"
                    render_kpi_card(
                        label=q["label"],
                        value=f"{q['price']:,.2f}",
                        value_color=q_color,
                        sub_html=sub_line,
                        plain_text=_us_quote_plain_hint(q["symbol"], float(q["price"]), eff_pct),
                        badge_text=sess_badge,
                        badge_bg=b_bg,
                        badge_fg=b_fg,
                    )
                else:
                    render_kpi_card(label=q["label"], value="暫無報價", value_color=MUTED_TEXT, sub_html="稍後自動重試")

    macro_list = mb.get("macro_quotes", [])
    if macro_list:
        chips = []
        for q in macro_list:
            if not q.get("ok"):
                continue
            if q["kind"] == "rate" and q.get("chg_bps") is not None:
                b1 = float(q["chg_bps"])
                b5 = float(q.get("chg_5d_bps") or 0.0)
                c_col = UP_COLOR if b1 > 0 else (DOWN_COLOR if b1 < 0 else TEXT_COLOR)
                tip_txt = _e(f"{q['label']} {q['price']:.2f}%｜單日 {b1:+.1f} bps / 近 5 日 {b5:+.1f} bps｜{_us_quote_plain_hint(q['symbol'], float(q['price']), float(q.get('change_pct') or 0.0), chg_bps=b1)}")
                chips.append(
                    f'<div class="macro-chip" title="{tip_txt}"><span style="color:#94A3B8;">{_e(q["label"])}</span> '
                    f'<b style="color:#F8FAFC;font-family:\'JetBrains Mono\',monospace;">{q["price"]:.2f}%</b> '
                    f'<span style="color:{c_col};font-weight:700;font-family:\'JetBrains Mono\',monospace;">({b1:+.1f} bps)</span></div>'
                )
            else:
                chg_pct = float(q["change_pct"]) if q.get("change_pct") is not None else 0.0
                unit = "%" if q["kind"] == "rate" else ""
                c_col = UP_COLOR if chg_pct > 0 else (DOWN_COLOR if chg_pct < 0 else TEXT_COLOR)
                tip_txt = _e(_us_quote_plain_hint(q["symbol"], float(q["price"]), chg_pct))
                chips.append(
                    f'<div class="macro-chip" title="{tip_txt}"><span style="color:#94A3B8;">{_e(q["label"])}</span> '
                    f'<b style="color:#F8FAFC;font-family:\'JetBrains Mono\',monospace;">{q["price"]:,.2f}{unit}</b> '
                    f'<span style="color:{c_col};font-weight:700;font-family:\'JetBrains Mono\',monospace;">({chg_pct:+.2f}%)</span></div>'
                )
        st.markdown(f'<div class="macro-strip">{"".join(chips)}</div>', unsafe_allow_html=True)

    rp_tab4 = mb.get("rate_pulse") or {}
    if rp_tab4.get("available"):
        rp_lv = str(rp_tab4.get("level") or "neutral")
        rp_col = "#FF8095" if rp_lv == "danger" else ("#FBBF24" if rp_lv == "warning" else ("#00D4AA" if rp_lv == "bullish" else "#94A3B8"))
        st.markdown(
            f'<div class="plain-hint" style="margin-top:-0.35rem;color:{rp_col};">{_e(str(rp_tab4.get("message") or ""))}</div>',
            unsafe_allow_html=True,
        )


with tab4:
    render_us_live_monitor_fragment()

    st.markdown('<div class="section-title">🤖 Gemini 4 Neon 多空決策白話戰報（全球重磅總經日曆＋美股 LIVE＋買賣權背離＋支撐壓力）</div>', unsafe_allow_html=True)

    ai_controls_enabled = bool(active_gemini_key) and is_admin_unlocked
    ai_bar1, ai_bar2 = st.columns([1.85, 1.15], vertical_alignment="center")
    with ai_bar1:
        mode_tag = "Hydrogen 快速備援" if skip_neon_flag else f"{DEFAULT_GEMINI_MODEL} 優先"
        st.markdown(
            f'<div style="background:#111829;border:1px solid #1E2A42;border-radius:10px;padding:0.65rem 0.9rem;font-size:0.84rem;">'
            f'🎯 <b>系統量化初步判定：</b><span style="color:{stance["verdict_color"]};font-weight:700;">{_e(stance["action"])}（{stance["score"]:+.1f}）</span>'
            f' &nbsp;｜&nbsp; <b>AI 策略：</b><code>{_e(mode_tag)}</code><br>'
            f'<span style="font-size:0.76rem;color:#94A3B8;">💡 僅於手動點擊或排程執行時呼叫 Gemini（絕不在背景自動燒額度）；完整納入 PCE/CPI/非農、美股 LIVE、外資與自營商買賣權、Max Pain 與選擇權大牆。</span></div>',
            unsafe_allow_html=True,
        )
    with ai_bar2:
        run_brief_btn = st.button(
            "✨ 手動生成最新 AI 戰報",
            type="primary",
            width="stretch",
            disabled=not ai_controls_enabled,
            help="請先設定 GEMINI_API_KEY 並解鎖管理者 PIN" if not ai_controls_enabled else "立即抓取最新總經、美股與籌碼並生成 AI 戰報",
        )

    if not active_gemini_key:
        st.info("尚未偵測到 `GEMINI_API_KEY`。請於左側欄或 Streamlit Cloud Secrets 填入您的 Google AI Studio Key。")
    elif not is_admin_unlocked:
        st.info("🔒 訪客唯讀模式：您可直接閱讀下方已快取的最新 AI 戰報；若需手動重新生成或互動追問，請於左側欄輸入管理者 PIN 解鎖。")

    # Phase 1-1: ONLY warn when a newer S/A macro event released after cached brief — NEVER auto-call paid Gemini API!
    pre_cached_brief = st.session_state.get("ai_brief_live") or get_latest_ai_brief(db_path=DEFAULT_DB_PATH)
    latest_macro_ts = str((macro_bundle.get("calendar") or {}).get("latest_release_ts") or "")
    brief_created_at = str((pre_cached_brief or {}).get("created_at") or "")
    is_brief_stale_after_macro = bool(latest_macro_ts and brief_created_at and latest_macro_ts > brief_created_at)

    if is_brief_stale_after_macro:
        st.warning(
            f"🚨 偵測到最新 S/A 級重磅總經數據已於 `{latest_macro_ts}` 公布，但目前快取戰報產出於 `{brief_created_at}` 尚未納入！"
            "請手動點擊上方「✨ 手動生成最新 AI 戰報」或等待排程更新（系統已關閉背景自動呼叫以保護 API 帳單）。"
        )

    if run_brief_btn and ai_controls_enabled:
        rem_sec = _ai_cooldown_remaining()
        if rem_sec > 0:
            st.warning(f"⏳ 請稍候 {rem_sec:.0f} 秒後再送出下一次 AI 請求（10 秒防連點節流保護）。")
        else:
            st.session_state["last_ai_call_ts"] = time.time()
            with st.spinner("正在抓最新全球總經日曆、美股 LIVE、台指報價與選擇權大牆，並呼叫 Gemini 產出戰報..."):
                try:
                    fresh_macro = fetch_live_macro_bundle()
                    fresh_live_tx = fetch_taifex_live_tx_quote()
                    fresh_stance = evaluate_market_stance(master_full, live_tx_quote=fresh_live_tx, macro_bundle=fresh_macro)
                    fresh_sr = estimate_key_support_resistance(
                        master_full,
                        opt_oi_walls_df=raw_dataset.get("opt_oi_walls"),
                        live_tx_quote=fresh_live_tx,
                        macro_bundle=fresh_macro,
                        wall_mode="near",
                    )
                    ai_res = generate_daily_ai_brief(
                        master_full,
                        fresh_stance,
                        api_key=active_gemini_key,
                        macro_bundle=fresh_macro,
                        live_tx_quote=fresh_live_tx,
                        sr_levels=fresh_sr,
                        skip_neon=skip_neon_flag,
                    )
                    if ai_res.get("neon_free_tier_blocked"):
                        st.session_state["neon_free_tier_blocked"] = True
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
            f'<span class="badge" style="background:rgba(0,212,170,0.14);color:#00D4AA;">資料日：{_e(cached_brief["trade_date"])}</span>'
            f'<span class="badge" style="background:rgba(56,189,248,0.14);color:#38BDF8;">引擎：{_e(cached_brief["model"])}</span>'
            f'<span class="badge" style="background:rgba(148,163,184,0.14);color:#CBD5E1;">產出時間：{_e(cached_brief["created_at"])}</span>'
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
        st.info("目前尚無快取的 AI 戰報，請由管理者解鎖後點擊上方按鈕生成，或透過 GitHub Actions 排程自動更新。")

    st.divider()
    st.markdown('<div class="section-title">💬 AI 多空幕僚即時追問（直接問現在做多還是做空）</div>', unsafe_allow_html=True)

    if "ai_chat_history" not in st.session_state:
        st.session_state["ai_chat_history"] = []

    qp1, qp2, qp3 = st.columns(3)
    quick_question = None
    if qp1.button("⚖️ 白話解讀今天外資賣 Put 金額翻正代表什麼？", width="stretch", disabled=not ai_controls_enabled):
        quick_question = "請用最淺顯的白話解釋今天外資與自營商選擇權 CALL 與 PUT 的口數和金額變化（特別是賣 Put 金額與買進賣權避險），告訴我這是真支撐還是假撐盤？"
    if qp2.button("📅 白話解讀剛公布的重磅總經與未來事件影響", width="stretch", disabled=not ai_controls_enabled):
        quick_question = "請根據過去 24 小時最新公布的全球重磅總經數據（實際值 vs 預期值）以及未來兩週即將公布的重磅事件，白話解讀對 Fed 利率、美股科技股與台指期的多空衝擊！"
    if qp3.button("🧱 檢核今日強力支撐與難突破壓力點位＋美股連動", width="stretch", disabled=not ai_controls_enabled):
        quick_question = "請結合目前美股 LIVE 個股（SOXX/NVDA/AMD/TSM/MU/ANT）、台指報價、選擇權近月大牆、P/C Ratio、Max Pain 與外資成本，評估今天哪個支撐最穩、哪個壓力最難突破？"

    custom_q = st.chat_input(
        "請先於左側欄輸入管理者 PIN 解鎖以啟用 AI 追問" if not is_admin_unlocked else "直接用白話提問（例如：目前三大法人合計與 Max Pain 下，明天適合做多還是做空？）",
        disabled=not ai_controls_enabled,
    )
    active_question = quick_question or custom_q

    if active_question and ai_controls_enabled:
        rem_sec = _ai_cooldown_remaining()
        if rem_sec > 0:
            st.warning(f"⏳ 請稍候 {rem_sec:.0f} 秒後再送出下一次提問（10 秒防連點節流保護）。")
        else:
            st.session_state["last_ai_call_ts"] = time.time()
            st.session_state["ai_chat_history"].append({"role": "user", "content": active_question, "sources": []})
            with st.spinner("AI 幕僚正在綜合全球總經日曆、美股 LIVE、選擇權近月大牆、自營商動向與關鍵支撐壓力..."):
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
                        skip_neon=skip_neon_flag,
                    )
                    if ans.get("neon_free_tier_blocked"):
                        st.session_state["neon_free_tier_blocked"] = True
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
