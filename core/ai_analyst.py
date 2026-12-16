"""Google Gemini AI Quantitative Strategist with dual-engine live market grounding.

Uses the current `google-genai` SDK (>= 3.8.0) and Interactions API (`client.interactions.create`).
Combines:
  1. Official TAIFEX & TWSE verified chips data from SQLite.
  2. Live US equities (SOX, NASDAQ, S&P 500, TSM ADR, NVDA, VIX, 10Y Treasury, USD/TWD)
     and Google News RSS headlines (100% free, always available).
  3. Optional Gemini native `google_search` grounding (auto-used on Paid tier keys, with instant
     seamless fallback to live Yahoo+RSS grounding on Free tier keys or 429/503 spikes).
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any, Mapping

import pandas as pd

from core.us_market import fetch_live_macro_bundle, format_macro_bundle_text

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
SUPPORTED_GEMINI_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
    "gemini-3.1-flash-lite",
    "gemini-4-neon",
)
FALLBACK_ORDER = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-4-hydrogen",
)

SYSTEM_INSTRUCTION = """你是一位專精台灣期貨市場（臺股期貨 TX、小台 MTX、微台 TMF）與全球總體經濟的資深量化交易策略師。
你的任務是結合：
1. 使用者提供的「期交所（TAIFEX）與證交所（TWSE）官方真實籌碼與量化模型數據」
2. 「即時美股行情（費城半導體 SOX、那斯達克 NASDAQ、S&P 500、台積電 ADR、輝達 NVDA、VIX、美債殖利率、台幣匯率）與最新財經新聞」

寫出客觀、精準、可直接輔助風控決策的繁體中文盤後戰情分析。

嚴格規範：
- 所有台指期籌碼與美股數字必須精確引用提供的真實數據，絕不可自行捏造點位、口數或漲跌幅。
- 若發現「籌碼面超跌但美股／費半／TSM ADR 或總經新聞存在重大利空（如通膨超預期、升息信號、重挫）」，務必明確提出「防接刀警示」。
- 回答簡潔有力、條理分明、具備可執行的觀察點位與風控紀律，避免空泛套話；最後附上一行簡短風險揭露（僅供量化研究與風控參考，非投資建議）。"""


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
    # Disable slow multi-minute internal retries so our smart fallback switches in <1s on 429/503
    return genai.Client(
        api_key=api_key,
        http_options={
            "timeout": 40_000,
            "retry_options": {"attempts": 1},
        },
    )


def _extract_grounding_metadata(interaction: Any) -> tuple[list[str], list[dict[str, str]]]:
    """Extract executed Google Search queries and deduplicated URL citations from interaction.steps."""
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


def _call_with_smart_fallback(
    client: Any,
    preferred_model: str,
    prompt: str,
    try_native_search: bool,
    previous_interaction_id: str | None = None,
) -> tuple[Any, str, str]:
    """
    Call client.interactions.create with fast failover across search modes and models.
    Returns (interaction, used_model, grounding_mode).
    """
    candidate_models = [preferred_model] + [m for m in FALLBACK_ORDER if m != preferred_model]
    last_error: Exception | None = None

    # Attempt plan: if native search enabled, try preferred model with native google_search first,
    # then fall back seamlessly to direct model inference (which already embeds live US quotes + RSS news).
    attempts: list[tuple[str, bool]] = []
    if try_native_search:
        attempts.append((preferred_model, True))
    for m in candidate_models:
        attempts.append((m, False))

    for model_name, use_search_tool in attempts:
        kwargs: dict[str, Any] = {
            "model": model_name,
            "system_instruction": SYSTEM_INSTRUCTION,
            "input": prompt,
        }
        if previous_interaction_id and not use_search_tool:
            kwargs["previous_interaction_id"] = previous_interaction_id
        elif previous_interaction_id and use_search_tool:
            kwargs["previous_interaction_id"] = previous_interaction_id
        if use_search_tool:
            kwargs["tools"] = [{"type": "google_search"}]

        try:
            interaction = client.interactions.create(**kwargs)
            mode = "Gemini 原生 Google Search + 即時美股/新聞" if use_search_tool else "即時美股/Google News 檢索 + Gemini"
            return interaction, model_name, mode
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            err_msg = str(exc).lower()
            # If key itself is invalid/unauthorized (401/403 api key invalid), stop immediately
            if "api_key_invalid" in err_msg or "invalid api key" in err_msg or "unauthenticated" in err_msg:
                raise
            # If previous_interaction_id caused a model-mismatch error on fallback, retry cleanly without it
            if previous_interaction_id and ("previous_interaction" in err_msg or "not found" in err_msg or "model" in err_msg):
                kwargs.pop("previous_interaction_id", None)
                try:
                    interaction = client.interactions.create(**kwargs)
                    mode = "Gemini 原生 Google Search + 即時美股/新聞" if use_search_tool else "即時美股/Google News 檢索 + Gemini"
                    return interaction, model_name, mode
                except Exception as exc2:  # noqa: BLE001
                    last_error = exc2
            continue

    raise RuntimeError(f"所有可用 Gemini 模型暫時無法回應：{last_error}")


def build_market_context_snapshot(
    master_df: pd.DataFrame,
    safety_eval: Mapping[str, Any],
    pyramid_risk: Mapping[str, Any] | None = None,
) -> str:
    """Serialize verified TAIFEX/TWSE latest metrics and 5-day trend into structured context."""
    if master_df.empty:
        return "目前無市場資料。"

    latest = master_df.iloc[-1]
    recent5 = master_df.tail(5)

    def _f(v: Any, fmt: str = ",.2f", fallback: str = "待公布") -> str:
        if v is None or pd.isna(v):
            return fallback
        return f"{float(v):{fmt}}"

    def _i(v: Any, signed: bool = False, fallback: str = "N/A") -> str:
        if v is None or pd.isna(v):
            return fallback
        return f"{int(round(float(v))):+,}" if signed else f"{int(round(float(v))):,}"

    valid_mg = master_df.dropna(subset=["margin_balance_billion"])
    mg_row = valid_mg.iloc[-1] if not valid_mg.empty else latest
    mg_date_tag = (
        f"({mg_row['trade_date']} 最新已公布)"
        if pd.isna(latest.get("margin_balance_billion"))
        else f"({latest['trade_date']})"
    )

    lines = [
        f"【最新交易日】：{latest['trade_date']}",
        f"【台指期行情】：近月 ({latest['front_month']}) 開 {_f(latest['front_open'], ',.0f')} / 高 {_f(latest['front_high'], ',.0f')} / 低 {_f(latest['front_low'], ',.0f')} / 收 {_f(latest['front_close'], ',.0f')}，量 {_i(latest['front_volume'])}、OI {_i(latest['front_oi'])}",
        f"【次月轉倉】：次月 ({latest['next_month']}) 收 {_f(latest['next_close'], ',.0f')}，量 {_i(latest['next_volume'])}、OI {_i(latest['next_oi'])} / 全市場總 OI {_i(latest['total_oi'])}",
        f"【現貨與價差】：加權指數收 {_f(latest['taiex_close'])}（漲跌 {_f(latest.get('taiex_change_pts'), '+,.2f')}）、成交值 {_f(latest.get('trade_value_billion'), ',.1f')} 億、20MA 乖離 {_f(latest.get('taiex_bias_20d_pct'), '+.2f')}%、期現貨正逆價差 {_f(latest.get('basis_pts'), '+.2f')} 點",
        f"【外資大台籌碼】：未平倉淨口數 {_i(latest['net_oi'], signed=True)} 口（單日 {_i(latest['net_oi_change'], signed=True)} 口 / 近 3 日 {_i(latest.get('foreign_oi_3d_chg'), signed=True)} 口）",
        f"【外資持倉成本線】：",
        f"  - 版本 A（收盤價加權）：成本 {_f(latest['avg_cost_close'])}、緩衝 {_f(latest['buffer_pts_close'], '+,.1f')} 點、未實現 {_f(latest['unrealized_billion_close'], '+,.2f')} 億、累計已實現 {_f(latest['realized_billion_close'], '+,.2f')} 億",
        f"  - 版本 B（期交所真實 VWAP）：成本 {_f(latest['avg_cost_vwap'])}、緩衝 {_f(latest['buffer_pts_vwap'], '+,.1f')} 點、未實現 {_f(latest['unrealized_billion_vwap'], '+,.2f')} 億、累計已實現 {_f(latest['realized_billion_vwap'], '+,.2f')} 億",
        f"  - 當日外資真實成交均價：多方 VWAP {_f(latest['long_vwap'])} / 空方 VWAP {_f(latest['short_vwap'])}",
        f"【散戶反指標】：微台 (TMF) 散戶多空比 {_f(latest.get('tmf_retail_ratio_pct'), '+.2f')}%（淨單 {_i(latest.get('tmf_retail_net_oi'), signed=True)} / 總OI {_i(latest.get('tmf_total_oi'))}）；小台 (MTX) 散戶多空比 {_f(latest.get('mtx_retail_ratio_pct'), '+.2f')}%（淨單 {_i(latest.get('mtx_retail_net_oi'), signed=True)} / 總OI {_i(latest.get('mtx_total_oi'))}）",
        f"【現貨法人與融資】：外資現貨 {_f(latest.get('spot_foreign_net_b'), '+.2f')} 億、三大法人合計 {_f(latest.get('spot_total_net_b'), '+.2f')} 億；融資餘額 {mg_date_tag} {_f(mg_row.get('margin_balance_billion'))} 億（日增減 {_f(mg_row.get('margin_change_billion'), '+.2f')} 億 / 近5日 {_f(mg_row.get('margin_5d_chg_pct'), '+.2f')}%）",
        f"【左側抄底安全評分】：{safety_eval.get('score_total', 0):.1f} / 100（{safety_eval.get('signal_label', '')}）",
    ]
    for b in safety_eval.get("breakdown", []):
        lines.append(f"  - {b['factor']}：{b['raw_value']} -> {b['score']}/{b['max_score']} 分（{b['note']}）")

    lines.append("\n【近 5 個交易日籌碼走勢】：")
    for _, r in recent5.iterrows():
        lines.append(
            f"  - {r['trade_date']} | TX收 {_f(r['front_close'], ',.0f')} | 外資淨OI {_i(r['net_oi'], signed=True)} "
            f"| 微台散戶比 {_f(r.get('tmf_retail_ratio_pct'), '+.1f')}% | 小台散戶比 {_f(r.get('mtx_retail_ratio_pct'), '+.1f')}% "
            f"| 融資 {_f(r.get('margin_balance_billion'), ',.1f')}億 | 評分 {_f(r.get('dip_safety_score'), '.1f')}"
        )

    if pyramid_risk and pyramid_risk.get("valid"):
        lines.append("\n【使用者模擬金字塔倉位（Tab 3 風控設定）】：")
        lines.append(
            f"  - 方向：{pyramid_risk['net_direction']}、總口數 {pyramid_risk['total_qty']} 口、綜合均價 {pyramid_risk['avg_entry_price']:,.1f}、實際槓桿 {pyramid_risk['actual_leverage']:.2f}x"
        )
        lines.append(
            f"  - 盤後追繳點位：{pyramid_risk.get('margin_call_price')}（緩衝 {pyramid_risk.get('pts_to_margin_call')} 點）、"
            f"盤中 25% 砍倉點位：{pyramid_risk.get('liquidation_price')}（緩衝 {pyramid_risk.get('pts_to_liquidation')} 點）"
        )

    return "\n".join(lines)


def generate_daily_ai_brief(
    master_df: pd.DataFrame,
    safety_eval: Mapping[str, Any],
    api_key: str | None = None,
    model: str = DEFAULT_GEMINI_MODEL,
    pyramid_risk: Mapping[str, Any] | None = None,
    enable_google_search: bool = True,
    macro_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate a live grounded daily futures & macro brief using Gemini Interactions API."""
    resolved_key = resolve_gemini_api_key(api_key)
    client = _build_client(resolved_key)

    bundle = macro_bundle if macro_bundle is not None else (fetch_live_macro_bundle() if enable_google_search else {})
    macro_text = format_macro_bundle_text(bundle) if bundle else ""
    context_text = build_market_context_snapshot(master_df, safety_eval, pyramid_risk=pyramid_risk)
    latest_date = str(master_df["trade_date"].iloc[-1])
    now_tw = datetime.now().strftime("%Y-%m-%d %H:%M")

    prompt = f"""目前時間：{now_tw}（台北時間）。

=== 一、期交所與證交所官方真實籌碼（最新資料日 {latest_date}） ===
{context_text}

=== 二、即時國際盤勢與財經新聞檢索 ===
{macro_text if macro_text else "（使用者已關閉即時聯網檢索，僅依上方籌碼分析）"}

請綜合上述所有真實數據與國際財經頭條，產出以下 5 個結構化段落（使用 Markdown 標題與精簡條列）：
1. **一、核心多空定調與黑天鵝檢核**（一句話結論 + 結合美股／費半／總經事件評估是否為「假超跌・防接刀」陷阱）
2. **二、美股連動與重大總經快訊**（引用具體費半 SOX、那指、TSM ADR、VIX、美債與頭條新聞，評估對下一個台指交易日開盤的實質影響）
3. **三、外資成本防線與轉倉解讀**（解析外資大台淨空單變化、VWAP 成本緩衝區間與近次月轉倉結構）
4. **四、散戶反指標與融資清洗狀態**（解讀微台／小台散戶多空比與融資餘額是否已達安全清洗標準）
5. **五、明日關鍵觀察位與保證金風控建議**（列出觀察支撐／壓力區、加碼或減碼觸發條件，並針對模擬倉位提出紀律提醒）
"""

    interaction, used_model, grounding_mode = _call_with_smart_fallback(
        client=client,
        preferred_model=model,
        prompt=prompt,
        try_native_search=enable_google_search,
    )
    output_text = (getattr(interaction, "output_text", None) or "").strip()
    queries, sources = _extract_grounding_metadata(interaction)

    # Merge live Yahoo Finance + Google News RSS sources so citations are always rich & verifiable
    seen_urls = {s["url"] for s in sources}
    if bundle:
        if not queries and enable_google_search:
            queries = ["Yahoo Finance (^SOX / ^IXIC / TSM / NVDA / ^VIX / ^TNX / TWD=X)", "Google News RSS (美股/費半/台積電ADR/台指期/聯準會)"]
        for n in bundle.get("news", []):
            if n.get("url") and n["url"] not in seen_urls:
                seen_urls.add(n["url"])
                sources.append({"title": n["title"], "url": n["url"]})

    return {
        "trade_date": latest_date,
        "model": f"{used_model} ({grounding_mode})",
        "raw_model": used_model,
        "markdown": output_text,
        "queries": queries,
        "sources": sources,
        "queries_json": json.dumps(queries, ensure_ascii=False),
        "sources_json": json.dumps(sources, ensure_ascii=False),
        "interaction_id": getattr(interaction, "id", None),
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def ask_ai_followup(
    question: str,
    master_df: pd.DataFrame,
    safety_eval: Mapping[str, Any],
    api_key: str | None = None,
    model: str = DEFAULT_GEMINI_MODEL,
    previous_interaction_id: str | None = None,
    pyramid_risk: Mapping[str, Any] | None = None,
    enable_google_search: bool = True,
    macro_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Answer an interactive trader question grounded in local TAIFEX data + live global quotes/news."""
    resolved_key = resolve_gemini_api_key(api_key)
    client = _build_client(resolved_key)

    bundle = macro_bundle if macro_bundle is not None else (fetch_live_macro_bundle() if enable_google_search else {})
    macro_text = format_macro_bundle_text(bundle) if bundle else ""
    context_text = build_market_context_snapshot(master_df, safety_eval, pyramid_risk=pyramid_risk)
    now_tw = datetime.now().strftime("%Y-%m-%d %H:%M")

    user_input = (
        f"[目前台北時間 {now_tw}]\n"
        f"最新台指期真實數據：\n{context_text}\n\n"
        f"{macro_text}\n\n"
        f"使用者提問：{question}\n"
        "請結合上述台指期籌碼數據與最新美股／財經新聞，給出具體、有數據支撐的繁體中文回覆。"
    )

    interaction, used_model, grounding_mode = _call_with_smart_fallback(
        client=client,
        preferred_model=model,
        prompt=user_input,
        try_native_search=enable_google_search,
        previous_interaction_id=previous_interaction_id,
    )
    output_text = (getattr(interaction, "output_text", None) or "").strip()
    queries, sources = _extract_grounding_metadata(interaction)

    seen_urls = {s["url"] for s in sources}
    if bundle:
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
    }
