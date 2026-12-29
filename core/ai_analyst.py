"""Google Gemini AI Quantitative Strategist — Unified Gemini 4 Neon + Options & Long/Short Verdict.

Synthesizes:
  1. Official TAIFEX Futures (TX Full night+day, Foreign VWAP cost, MTX/TMF retail)
  2. Official TAIFEX Foreign Options CALL & PUT (Contracts vs Value divergence + SP Value Flip + Put Hedge Surge)
  3. Official TAIFEX Top-10 Large Traders (Specific vs Non-Specific Institutional)
  4. Real-time TAIFEX MIS live night/day quote + TWSE Spot & Margin 5d flush
  5. Always-on live US equities (SOX, NASDAQ, S&P 500, TSM ADR, NVDA, VIX, 10Y Treasury, USD/TWD) + Google News RSS
Directly answers ONE clear question: 「現在這階段到底適合做多還是做空？」
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from typing import Any, Mapping

import pandas as pd

from core.fetcher import fetch_taifex_live_tx_quote
from core.us_market import TZ_TAIPEI, fetch_live_macro_bundle, format_macro_bundle_text

DEFAULT_GEMINI_MODEL = "gemini-4-neon"

SYSTEM_INSTRUCTION = """你是一位專精台灣期貨與選擇權籌碼（臺股期貨「全」＝夜盤＋日盤、外資買賣權 CALL/PUT 口數與金額背離、台指期十大交易人、微台／小台散戶反指標）與全球總體經濟的資深量化策略師。

你的核心任務只有一個：用最淺顯易懂的繁體中文白話，綜合所有官方真資料與即時美股／夜盤／新聞，直接明確回答使用者：
**「現在這個階段，適合做多、適合做空，還是觀望等待？」**

核心判讀邏輯（必須納入分析）：
1. **外資選擇權「口數 vs 金額」背離邏輯**：
   - 當外資賣權（PUT）淨口數為負（看似賣 Put 守底 / SP），但「賣權淨金額」卻由負轉正（> 0 億）或同步單日大買賣權避險時，代表外資其實是「賣價外便宜 Put 收租＋買價平貴 Put 避險」，SP 部位已開始承壓、下方支撐鬆動，不可誤判為強多！
   - 同理，看買權（CALL）不能只看淨口數，還要看淨金額是否縮水或翻負（避免「口數正但金額負」的假多真壓天花板）。
2. **全球重磅總經數據與 10Y 美債利率脈衝（絕不可遺漏）**：
   - 凡是過去 24 小時剛公布或未來 24 小時內將公布的 S/A 級總經事件（如 **美國核心/整體 PCE、CPI、非農就業 NFP、聯準會 FOMC 利率決議與談話、GDP、ISM PMI、PPI、初領失業金、零售銷售、耐久財訂單、日本央行 BOJ、台灣外銷訂單**），都必須逐項比對「實際值 vs 預期值 vs 前值」，並用白話說明它對聯準會升息／降息預期、美債殖利率（10Y）、美元指數（DXY）、美股科技股與台指期的直接衝擊！
   - 判讀 **10Y 美債殖利率（`^TNX`）** 時一律使用 **bps 基點脈衝（單日／近 5 日）＋ VIX 交叉檢視**：若 10Y 急跌但 VIX 同步走高，代表避險資金逃難而非降息利多，務必明確點出！
3. **20MA 月線實戰三條紀律（必須嚴格遵守，與系統護欄完全一致）**：
   - 嚴格依據系統提供的「20MA 實戰環境護欄（`regime_context`，含 `guardrail_level`）」定調操作節奏：
     1. **站上 20MA ＋ 偏多**：順勢主升共振，可偏多操作並以關鍵支撐（S1／月線）為防守。
     2. **偏空訊號（站上或跌破 20MA）**：以短線避險或 1 日節奏為主；跌破 20MA 後嚴禁急跌追空，也不宜無停損死抱多日長空（慎防空頭暴力反彈軋臉），僅待反彈逼近 R1／月線再伺機偏空。
     3. **跌破 20MA ＋ 偏多**：必須明確提醒使用者「歷史回測顯示月線下方偏多易為逃命波接刀陷阱（1D 期望為負）」，建議優先視為空單獲利了結／減碼或觀望訊號，切勿重倉抄底，等價格重新站穩 20MA 再進場偏多。
4. **多維度交叉驗證**：結合外資大台月週期水位 (Z20) 與 VWAP 成本緩衝、台指期十大特定法人近月動向、微台／小台散戶反指標（Z60＋極端護欄）、外資現貨買賣超、融資近 5 日清洗幅度，以及即時台指夜盤＋美股盤前 LIVE 科技龍頭（SOXX/NVDA/AMD/TSM/MU/ANT/AVGO/NQ=F）。
5. **極度白話與乾淨排版**：絕不堆砌生硬術語，也不需要討論保證金追繳或金字塔下單口數；粗體標記 `**文字**` 不要緊貼中文引號 `「` 或 `（` 內側（應寫成「**文字**」而非 **「文字」**），以免 Markdown 解析異常。
6. 所有數字必須嚴格引用提供的真實數據，絕不可捏造；文末附一行簡短風險揭露（僅供量化研究參考，非投資建議）。"""


def _fix_cjk_markdown_bold(md: str) -> str:
    """Fix CommonMark emphasis edge-cases around CJK brackets and signed numbers (`**-1.2% **`, `（**-2.27%**）`)."""
    if not md:
        return md
    # Move outer CJK brackets outside bold markers: **「foo」** -> 「**foo**」
    md = re.sub(r"\*\*([「『（【《])([^*\n]+?)([」』）】》])\*\*", r"\1**\2**\3", md)
    # Trim accidental inner whitespace inside bold spans: ** -1.26% ** -> **-1.26%**
    md = re.sub(r"\*\*[ \t]+([^*\n]+?)\*\*", r"**\1**", md)
    md = re.sub(r"\*\*([^*\n]+?)[ \t]+\*\*", r"**\1**", md)
    # Ensure CommonMark left/right flanking succeeds when ** wraps punctuation-starting/ending tokens (+/-, %)
    md = re.sub(r"([^\s*「『（【《])\*\*([+\-%])", r"\1 **\2", md)
    md = re.sub(r"([%])\*\*([^\s*」』）】》,，。；：、])", r"\1** \2", md)
    return md


def resolve_gemini_api_key(explicit_key: str | None = None) -> str:
    """Resolve API key from explicit parameter, Streamlit secrets, or environment variables."""
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    env_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if env_key and env_key.strip():
        return env_key.strip()
    try:
        import streamlit as st

        if "GEMINI_API_KEY" in st.secrets:
            val = str(st.secrets["GEMINI_API_KEY"]).strip()
            if val and "YOUR_" not in val:
                return val
    except Exception:  # noqa: BLE001
        pass
    return ""


def _build_client(api_key: str):
    from google import genai

    if not api_key:
        raise ValueError("尚未設定 GEMINI_API_KEY。請於側邊欄或 Streamlit Secrets 填入您的 Google Gemini API Key。")
    return genai.Client(
        api_key=api_key,
        http_options={
            "timeout": 45_000,
            "retry_options": {"attempts": 1},
        },
    )


def _extract_grounding_metadata(interaction: Any) -> tuple[list[str], list[dict[str, str]]]:
    queries: list[str] = []
    sources: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    steps = getattr(interaction, "steps", None) or []
    for step in steps:
        step_type = getattr(step, "type", None) or (step.get("type") if isinstance(step, dict) else None)

        if step_type == "google_search_call":
            args = getattr(step, "arguments", None) or (step.get("arguments") if isinstance(step, dict) else None)
            if args is not None:
                q_list = getattr(args, "queries", None) or (args.get("queries") if isinstance(args, dict) else None)
                if q_list:
                    for q in q_list:
                        q_str = str(q).strip()
                        if q_str and q_str not in queries:
                            queries.append(q_str)

        elif step_type == "model_output":
            contents = getattr(step, "content", None) or (step.get("content") if isinstance(step, dict) else None) or []
            for item in contents:
                annotations = (
                    getattr(item, "annotations", None)
                    or (item.get("annotations") if isinstance(item, dict) else None)
                    or []
                )
                for ann in annotations:
                    ann_type = getattr(ann, "type", None) or (ann.get("type") if isinstance(ann, dict) else None)
                    if ann_type == "url_citation":
                        url = getattr(ann, "url", None) or (ann.get("url") if isinstance(ann, dict) else "")
                        title = getattr(ann, "title", None) or (ann.get("title") if isinstance(ann, dict) else "")
                        url_str = str(url or "").strip()
                        if url_str and url_str not in seen_urls:
                            seen_urls.add(url_str)
                            sources.append({"title": str(title or url_str).strip(), "url": url_str})

    return queries, sources


def _call_neon_with_fallback(
    client: Any,
    prompt: str,
    previous_interaction_id: str | None = None,
    skip_neon: bool = False,
) -> tuple[Any, str, str, str, bool]:
    """
    Try `gemini-4-neon` first unless `skip_neon=True` (e.g., user chose Hydrogen fast mode
    or session already detected Free Tier `limit: 0` on Neon).
    Fallback chain lets `gemini-4-hydrogen` try Google Search first before degrading.
    Returns: (interaction, model_name, grounding_mode, notice, neon_free_tier_blocked)
    """
    attempts: list[tuple[str, bool]] = []
    if not skip_neon:
        attempts.extend([("gemini-4-neon", True), ("gemini-4-neon", False)])
    attempts.extend(
        [
            ("gemini-4-hydrogen", True),
            ("gemini-4-hydrogen", False),
            ("gemini-3.5-flash-lite", False),
            ("gemini-3.1-flash-lite", False),
        ]
    )
    last_error: Exception | None = None
    neon_free_tier_blocked = False

    for model_name, use_search_tool in attempts:
        kwargs: dict[str, Any] = {
            "model": model_name,
            "system_instruction": SYSTEM_INSTRUCTION,
            "input": prompt,
        }
        if previous_interaction_id:
            kwargs["previous_interaction_id"] = previous_interaction_id
        if use_search_tool:
            kwargs["tools"] = [{"type": "google_search"}]

        try:
            interaction = client.interactions.create(**kwargs)
            mode = "原生 Google Search + 即時美股/夜盤" if use_search_tool else "即時美股/新聞/台指夜盤聯網檢索"
            notice = ""
            if model_name != "gemini-4-neon":
                if skip_neon:
                    notice = f"目前採快速備援模式（略過 Neon 嘗試），直接使用 `{model_name}` 完成分析。"
                elif neon_free_tier_blocked:
                    notice = (
                        f"已預設優先呼叫 `gemini-4-neon`，但偵測目前 API Key 屬免費方案（Free Tier 對 Neon 限額為 0），"
                        f"已自動備援 `{model_name}` 完成分析；於 Google AI Studio 開啟計費 (Paid Tier) 即自動直跑 `gemini-4-neon`。"
                    )
                else:
                    notice = f"`gemini-4-neon` 暫時尖峰滿載，已自動備援 `{model_name}` 完成本次分析。"
            return interaction, model_name, mode, notice, neon_free_tier_blocked
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            err_msg = str(exc).lower()
            if "api_key_invalid" in err_msg or "invalid api key" in err_msg or "unauthenticated" in err_msg:
                raise
            if model_name == "gemini-4-neon" and ("free tier" in err_msg or "limit: 0" in err_msg or "429" in err_msg):
                neon_free_tier_blocked = True
            if previous_interaction_id and ("previous_interaction" in err_msg or "not found" in err_msg or "model" in err_msg):
                kwargs.pop("previous_interaction_id", None)
                try:
                    interaction = client.interactions.create(**kwargs)
                    mode = "原生 Google Search + 即時美股/夜盤" if use_search_tool else "即時美股/新聞/台指夜盤聯網檢索"
                    notice = ""
                    if model_name != "gemini-4-neon" and neon_free_tier_blocked:
                        notice = (
                            f"目前 API Key 屬免費方案（Free Tier 對 Neon 限額為 0），已自動備援 `{model_name}`；"
                            "於 AI Studio 開啟計費即自動直跑 `gemini-4-neon`。"
                        )
                    return interaction, model_name, mode, notice, neon_free_tier_blocked
                except Exception as exc2:  # noqa: BLE001
                    last_error = exc2
            continue

    raise RuntimeError(f"所有可用 Gemini 模型暫時無法回應：{last_error}")


def build_market_context_snapshot(
    master_df: pd.DataFrame,
    stance: Mapping[str, Any],
    live_tx_quote: Mapping[str, Any] | None = None,
    sr_levels: Mapping[str, Any] | None = None,
) -> str:
    """Serialize TAIFEX Futures (TX Full), Foreign Options CALL/PUT, Top-10 Traders, Retail, Margin & Live MIS."""
    if master_df.empty:
        return "目前無市場資料。"

    latest = master_df.iloc[-1]
    recent5 = master_df.tail(5)

    def _f(v: Any, fmt: str = ",.2f", fallback: str = "—") -> str:
        if v is None or pd.isna(v):
            return fallback
        return f"{float(v):{fmt}}"

    def _i(v: Any, signed: bool = False, fallback: str = "N/A") -> str:
        if v is None or pd.isna(v):
            return fallback
        return f"{int(round(float(v))):+,}" if signed else f"{int(round(float(v))):,}"

    mg_date_tag = str(latest.get("margin_as_of_date") or latest["trade_date"])
    mg_pending_note = "（今日約 21:00 後更新，暫沿用最新已公布日）" if latest.get("margin_is_pending") else ""

    reg_ctx = stance.get("regime_context") or {}
    reg_line = ""
    if reg_ctx:
        reg_lvl = str(reg_ctx.get("guardrail_level") or "neutral").upper()
        reg_line = (
            f"【★ 20MA 市場環境與實戰風控護欄 ({reg_lvl})】：{reg_ctx.get('regime_label', '')}"
            f"（基準價 {_f(reg_ctx.get('ref_price'), ',.0f')} vs 20MA月線 {_f(reg_ctx.get('tx_ma20'), ',.0f')}，月線乖離 {_f(reg_ctx.get('bias_20d_pct'), '+.2f')}%）"
            f"｜操作護欄：{reg_ctx.get('tactical_guardrail', '')}"
        )

    lines = [
        f"【最新完整交易日】：{latest['trade_date']}",
        f"【量化多空方向總評分】：{stance.get('score', 0):+.1f} / ±100（系統初步判定：{stance.get('action', '觀望')}）",
    ]
    if reg_line:
        lines.append(reg_line)
    lines.append(
        f"【台指期「全」（夜盤＋日盤合併）】：近月 ({latest['front_month']}) 全日 開 {_f(latest.get('all_open'), ',.0f')} / 高 {_f(latest.get('all_high'), ',.0f')} / 低 {_f(latest.get('all_low'), ',.0f')} / 收 {_f(latest.get('all_close'), ',.0f')}（全盤量 {_i(latest.get('all_volume'))}、夜盤量 {_i(latest.get('night_volume'))}）"
    )

    if live_tx_quote and live_tx_quote.get("ok") and live_tx_quote.get("active"):
        act = live_tx_quote["active"]
        lines.append(
            f"【期交所即時最新盤況 ({live_tx_quote.get('active_label', '即時')})】："
            f"{act.get('name')} 最新價 {_f(act.get('last'), ',.0f')}（漲跌 {_f(act.get('diff'), '+,.0f')} 點 / {_f(act.get('diff_pct'), '+.2f')}%），"
            f"開 {_f(act.get('open'), ',.0f')} / 高 {_f(act.get('high'), ',.0f')} / 低 {_f(act.get('low'), ',.0f')} / 量 {_i(act.get('volume'))}（時間 {act.get('time')}）"
        )

    lines.extend(
        [
            f"【外資與三大法人期貨結構】：外資大台淨未平倉 {_i(latest['net_oi'], signed=True)} 口（日 {_i(latest['net_oi_change'], signed=True)} / 3日 {_i(latest.get('foreign_oi_3d_chg'), signed=True)} / 5日 {_i(latest.get('foreign_oi_5d_chg'), signed=True)} / 近60日相對水位 Z={_f(latest.get('foreign_oi_z60'), '+.2f')}）；外資期貨總大台當量 {_i(latest.get('foreign_tx_equiv_oi'), signed=True)} 口（含小台 {_i(latest.get('mtx_foreign_net_oi'), signed=True)}、微台 {_i(latest.get('tmf_foreign_net_oi'), signed=True)}）；投信大台 {_i(latest.get('tx_trust_net_oi'), signed=True)} 口、自營商大台 {_i(latest.get('tx_dealer_net_oi'), signed=True)} 口 → 三大法人大台合計 {_i(latest.get('tx_inst_total_net_oi'), signed=True)} 口；近遠月轉倉價差 {_f(latest.get('roll_spread_pts'), '+.1f')} 點",
            f"【外資大台持倉成本線】：收盤加權 {_f(latest['avg_cost_close'])} ｜ 真實 VWAP {_f(latest['avg_cost_vwap'])}（緩衝 {_f(latest['buffer_pts_vwap'], '+,.0f')} 點、未實現 {_f(latest['unrealized_billion_vwap'], '+,.2f')} 億）",
            "【★ 外資選擇權買賣權（CALL / PUT 口數 × 金額背離）vs 自營商莊家動向】：",
            f"  - 外資買權 CALL：淨未平倉 {_i(latest.get('call_net_oi'), signed=True)} 口（日增減 {_i(latest.get('call_net_oi_chg'), signed=True)}），淨金額 {_f(latest.get('call_net_val_b'), '+.2f')} 億元（日變動 {_f(latest.get('call_net_val_chg_b'), '+.2f')} 億）",
            f"  - 外資賣權 PUT：淨未平倉 {_i(latest.get('put_net_oi'), signed=True)} 口（日增減 {_i(latest.get('put_net_oi_chg'), signed=True)}、連賣 Put 天數 {int(latest.get('put_sp_streak') or 0)} 天），淨金額 {_f(latest.get('put_net_val_b'), '+.2f')} 億元（日變動 {_f(latest.get('put_net_val_chg_b'), '+.2f')} 億）",
            f"  - 外資賣權避險買盤變動：買方未平倉單日增減 {_i(latest.get('put_buy_oi_chg'), signed=True)} 口（現存買方未平倉 {_i(latest.get('put_buy_oi'))} 口 vs 賣方 {_i(latest.get('put_sell_oi'))} 口）",
            f"  - 自營商（莊家）選擇權：CALL {_i(latest.get('dealer_call_net_oi'), signed=True)} 口（淨金額 {_f(latest.get('dealer_call_net_val_b'), '+.2f')} 億）｜ PUT {_i(latest.get('dealer_put_net_oi'), signed=True)} 口（淨金額 {_f(latest.get('dealer_put_net_val_b'), '+.2f')} 億）",
            f"  - 選擇權系統診斷：{stance.get('options_diag', {}).get('headline', '')}",
            f"【台指期十大交易人未平倉】：前十大近月 {_i(latest.get('top10_near_net'), signed=True)}（日 {_i(latest.get('top10_near_chg'), signed=True)}）、特定法人近月 {_i(latest.get('spec_near_net'), signed=True)}（日 {_i(latest.get('spec_near_chg'), signed=True)}）、非特法近月 {_i(latest.get('nonspec_near_net'), signed=True)}（日 {_i(latest.get('nonspec_near_chg'), signed=True)}）；前十大全月 {_i(latest.get('top10_all_net'), signed=True)}",
            f"【散戶反指標】：微台散戶多空比 {_f(latest.get('tmf_retail_ratio_pct'), '+.2f')}%（淨單 {_i(latest.get('tmf_retail_net_oi'), signed=True)}）；小台散戶多空比 {_f(latest.get('mtx_retail_ratio_pct'), '+.2f')}%（淨單 {_i(latest.get('mtx_retail_net_oi'), signed=True)}）",
            f"【現貨法人、大盤與融資】：加權收 {_f(latest['taiex_close'])}（漲跌 {_f(latest.get('taiex_change_pts'), '+,.2f')}、月線乖離 {_f(latest.get('taiex_bias_20d_pct'), '+.2f')}%、價差 {_f(latest.get('basis_pts'), '+.2f')}）；外資現貨 {_f(latest.get('spot_foreign_net_b'), '+.2f')} 億、三大法人合計 {_f(latest.get('spot_total_net_b'), '+.2f')} 億；融資餘額 (基準 {mg_date_tag}{mg_pending_note}) {_f(latest.get('margin_balance_billion'))} 億（近5日清洗 {_f(latest.get('margin_5d_chg_pct'), '+.2f')}%）",
        ]
    )

    lines.append("\n【近 5 個交易日「台指全 × 外資期權 × 十大法人」變化】：")
    for _, r in recent5.iterrows():
        lines.append(
            f"  - {r['trade_date']} | TX全收 {_f(r['front_close'], ',.0f')} | 大台外資 {_i(r['net_oi'], signed=True)} "
            f"| CALL {_i(r.get('call_net_oi'), signed=True)}({_f(r.get('call_net_val_b'), '+.2f')}億) "
            f"| PUT {_i(r.get('put_net_oi'), signed=True)}({_f(r.get('put_net_val_b'), '+.2f')}億, 買Put增{_i(r.get('put_buy_oi_chg'), signed=True)}) "
            f"| 特法近月 {_i(r.get('spec_near_net'), signed=True)} | 微台散戶 {_f(r.get('tmf_retail_ratio_pct'), '+.1f')}%"
        )

    if sr_levels and sr_levels.get("available"):
        r2, r1, s1, s2 = sr_levels["R2"], sr_levels["R1"], sr_levels["S1"], sr_levels["S2"]
        lines.extend(
            [
                f"\n【★ 全維度量化預估：強力壓力（難突破）與強力支撐點位（基準參考價 {sr_levels['ref_price']:,.0f}）】",
                f"  - 🧱 強力壓力・極難突破天花板 (R2)：{r2['price']:,.0f}（距現價 {r2['dist_pts']:+,.0f} 點 / {r2['strength']}）｜依據：{r2['plain_note']}",
                f"  - 🧱 第一壓力區・短線反壓 (R1)：{r1['price']:,.0f}（距現價 {r1['dist_pts']:+,.0f} 點 / {r1['strength']}）｜依據：{r1['plain_note']}",
                f"  - 🛡️ 第一支撐區・短線防守 (S1)：{s1['price']:,.0f}（距現價 {s1['dist_pts']:+,.0f} 點 / {s1['strength']}）｜依據：{s1['plain_note']}",
                f"  - 🛡️ 強力支撐・關鍵鐵板地板 (S2)：{s2['price']:,.0f}（距現價 {s2['dist_pts']:+,.0f} 點 / {s2['strength']}）｜依據：{s2['plain_note']}",
                f"  - 均線參考：5MA {sr_levels['ma5']:,.0f} ｜ 20MA月線 {sr_levels['ma20']:,.0f} ｜ 60MA季線 {sr_levels['ma60']:,.0f}",
            ]
        )
        if sr_levels.get("pc_oi_ratio_near_pct") is not None or sr_levels.get("max_pain_strike") is not None:
            lines.append(
                f"  - TXO 選擇權籌碼結構：近兩週 P/C Ratio {_f(sr_levels.get('pc_oi_ratio_near_pct'), '.1f')}%（全合約 {_f(sr_levels.get('pc_oi_ratio_all_pct'), '.1f')}%｜{sr_levels.get('pc_sentiment', '')}）｜ 近兩週 Max Pain 最大痛點：{_i(sr_levels.get('max_pain_strike'))}"
            )
        if sr_levels.get("premarket_implied_px"):
            lines.append(
                f"  - 美股最新連動隱含跳空推估價：{sr_levels['premarket_implied_px']:,.0f}（隱含衝擊 {sr_levels['premarket_implied_pts']:+,.0f} 點）"
            )

    return "\n".join(lines)


def generate_daily_ai_brief(
    master_df: pd.DataFrame,
    stance: Mapping[str, Any],
    api_key: str | None = None,
    macro_bundle: dict[str, Any] | None = None,
    live_tx_quote: dict[str, Any] | None = None,
    sr_levels: Mapping[str, Any] | None = None,
    skip_neon: bool = False,
) -> dict[str, Any]:
    """Generate a plain-language Long vs Short verdict brief using unified Gemini 4 Neon + live grounding."""
    resolved_key = resolve_gemini_api_key(api_key)
    client = _build_client(resolved_key)

    bundle = macro_bundle if macro_bundle is not None else fetch_live_macro_bundle()
    live_tx = live_tx_quote if live_tx_quote is not None else fetch_taifex_live_tx_quote()
    macro_text = format_macro_bundle_text(bundle) if bundle else ""
    context_text = build_market_context_snapshot(master_df, stance, live_tx_quote=live_tx, sr_levels=sr_levels)
    latest_date = str(master_df["trade_date"].iloc[-1])
    now_tw = datetime.now(tz=TZ_TAIPEI).strftime("%Y-%m-%d %H:%M")

    prompt = f"""目前時間：{now_tw}（台北時間）。

=== 一、期交所與證交所官方真實籌碼＋支撐壓力共振推估（最新日 {latest_date}） ===
{context_text}

=== 二、★ 全球重磅總經數據日曆（剛公布實際值 vs 預期值＋未來重磅預告）＋LIVE 美股個股與即時快訊 ===
{macro_text}

請不要討論保證金或口數風控，直接聚焦回答「現在這階段適合做多還是做空？」、「重磅總經數據衝擊」以及「關鍵支撐與難突破壓力點位」，用超白話產出以下 6 段結構化戰報（Markdown）：
1. **一、一句話直接結論：現在適合【做多 / 做空 / 觀望】？**（直接表態並給出信心強度與白話理由）
2. **二、★ 全球重磅總經數據衝擊解讀與未來事件預警（PCE／CPI／非農／FOMC／GDP／央行）**（必須先完整拆解「過去 24 小時剛公布的實際值 vs 市場預期 vs 前值」，白話說明對聯準會升息／降息、10 年期美債、美元指數 DXY 與台指的直接衝擊；再點出「未來 24 小時～3 週」要避開雙巴震盪的重磅事件排程）
3. **三、美股盤前／盤中 LIVE 個股（SOXX／NVDA／AMD／TSM／MU／ANT／AVGO／NQ=F）與夜盤連動**（逐一點評在重磅數據與新聞衝擊下，美股半導體與 AI 領頭羊的即時強弱，說明對台指下一個盤面的直接拉抬或跳空殺傷力）
4. **四、外資選擇權買賣權（CALL / PUT 口數 vs 金額背離）× 期貨十大法人揭秘**（重點剖析外資賣權 PUT 口數與金額是否背離、單日急買 Put 避險、CALL 資金動向、大台空單與十大特定法人）
5. **五、★ 強力支撐點位（地板）與強力壓力・難突破點位（天花板）精準預估**（整合選擇權最大未平倉牆、外資 VWAP 成本、均線波段與美股盤前跳空，明確列出：**強力難突破壓力 R2、短線反壓 R1、短線防守 S1、強力鐵板支撐 S2**，並白話講清楚「為什麼這裡難突破／為什麼這裡有撐或容易跌破」）
6. **六、操作節奏與多空翻轉觀察條件**（白話指出：站穩哪個壓力才算轉多、跌破哪個支撐會加速下殺，以及重大數據公布前後的避險節奏）
"""

    interaction, used_model, grounding_mode, fallback_notice, neon_blocked = _call_neon_with_fallback(
        client=client,
        prompt=prompt,
        skip_neon=skip_neon,
    )
    output_text = _fix_cjk_markdown_bold((getattr(interaction, "output_text", None) or "").strip())
    queries, sources = _extract_grounding_metadata(interaction)

    seen_urls = {s["url"] for s in sources}
    if not queries:
        queries = [
            "TradingView + ForexFactory 全球重磅經濟日曆（PCE/CPI/非農/FOMC/GDP/PMI/央行）",
            "TAIFEX MIS 即時台指期夜盤／日盤報價 + TXO 選擇權大牆",
            "TAIFEX 三大法人選擇權 CALL/PUT 口數×金額 + 十大交易人",
            "Yahoo Finance LIVE 盤前盤中 (SOXX/NVDA/AMD/TSM/MU/ANT/AVGO/NQ=F/DXY/^TNX/^VIX)",
            "Google News 雙軌即時快訊（總經數據專線 + 美台股專線）",
        ]
    for n in bundle.get("news", []):
        if n.get("url") and n["url"] not in seen_urls:
            seen_urls.add(n["url"])
            sources.append({"title": n["title"], "url": n["url"]})

    model_label = f"{used_model} ({grounding_mode})"
    if fallback_notice:
        output_text = f"> 💡 **模型狀態提醒**：{fallback_notice}\n\n" + output_text

    return {
        "trade_date": latest_date,
        "model": model_label,
        "raw_model": used_model,
        "fallback_notice": fallback_notice,
        "neon_free_tier_blocked": neon_blocked,
        "markdown": output_text,
        "queries": queries,
        "sources": sources,
        "queries_json": json.dumps(queries, ensure_ascii=False),
        "sources_json": json.dumps(sources, ensure_ascii=False),
        "interaction_id": getattr(interaction, "id", None),
        "created_at": datetime.now(tz=TZ_TAIPEI).strftime("%Y-%m-%d %H:%M:%S"),
    }


def ask_ai_followup(
    question: str,
    master_df: pd.DataFrame,
    stance: Mapping[str, Any],
    api_key: str | None = None,
    previous_interaction_id: str | None = None,
    macro_bundle: dict[str, Any] | None = None,
    live_tx_quote: dict[str, Any] | None = None,
    sr_levels: Mapping[str, Any] | None = None,
    skip_neon: bool = False,
) -> dict[str, Any]:
    """Answer an interactive Long/Short trader question grounded in TAIFEX Futures+Options + Live US Pre-Market."""
    resolved_key = resolve_gemini_api_key(api_key)
    client = _build_client(resolved_key)

    bundle = macro_bundle if macro_bundle is not None else fetch_live_macro_bundle()
    live_tx = live_tx_quote if live_tx_quote is not None else fetch_taifex_live_tx_quote()
    macro_text = format_macro_bundle_text(bundle) if bundle else ""
    context_text = build_market_context_snapshot(master_df, stance, live_tx_quote=live_tx, sr_levels=sr_levels)
    now_tw = datetime.now(tz=TZ_TAIPEI).strftime("%Y-%m-%d %H:%M")

    user_input = (
        f"[目前台北時間 {now_tw}]\n"
        f"最新台指期「全」、外資買賣權與十大交易人籌碼：\n{context_text}\n\n"
        f"{macro_text}\n\n"
        f"使用者提問：{question}\n"
        "請用最淺顯白話、直指「做多或做空方向」的方式回答，並引用具體數據。"
    )

    interaction, used_model, grounding_mode, fallback_notice, neon_blocked = _call_neon_with_fallback(
        client=client,
        prompt=user_input,
        previous_interaction_id=previous_interaction_id,
        skip_neon=skip_neon,
    )
    output_text = _fix_cjk_markdown_bold((getattr(interaction, "output_text", None) or "").strip())
    queries, sources = _extract_grounding_metadata(interaction)

    seen_urls = {s["url"] for s in sources}
    for n in bundle.get("news", [])[:5]:
        if n.get("url") and n["url"] not in seen_urls:
            seen_urls.add(n["url"])
            sources.append({"title": n["title"], "url": n["url"]})

    return {
        "markdown": output_text,
        "queries": queries,
        "sources": sources,
        "interaction_id": getattr(interaction, "id", None),
        "model": f"{used_model} ({grounding_mode})",
        "fallback_notice": fallback_notice,
        "neon_free_tier_blocked": neon_blocked,
    }
