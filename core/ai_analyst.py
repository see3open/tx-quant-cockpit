"""Google Gemini AI Quantitative Strategist — Unified Gemini 4 Neon + Always-On Live Grounding.

Uses the current `google-genai` SDK (>= 3.8.0) and Interactions API (`client.interactions.create`).
Always combines:
  1. Official TAIFEX & TWSE verified chips data + 台指期「全」（夜盤＋日盤合併）from SQLite.
  2. Real-time TAIFEX MIS live TX night/day quote (盤後夜盤即時走勢).
  3. Live US equities (SOX, NASDAQ, S&P 500, TSM ADR, NVDA, VIX, 10Y Treasury, USD/TWD)
     and Google News RSS headlines (always enabled).
  4. User's explicit Long / Short strategy stance from Tab 3 (多單 / 空單風控連動).

Primary model is unified as `gemini-4-neon` (with automatic seamless fallback to Free-Tier
available Gemini models only when the API key has 0 Paid-Tier quota on `gemini-4-neon`).
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any, Mapping

import pandas as pd

from core.fetcher import fetch_taifex_live_tx_quote
from core.us_market import fetch_live_macro_bundle, format_macro_bundle_text

DEFAULT_GEMINI_MODEL = "gemini-4-neon"
FALLBACK_ORDER = (
    "gemini-4-neon",
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
)

SYSTEM_INSTRUCTION = """你是一位專精台灣期貨市場（臺股期貨「全」＝夜盤＋日盤、大台 TX、小台 MTX、微台 TMF）與全球總體經濟的資深量化交易策略師。
你的任務是結合：
1. 「期交所（TAIFEX）與證交所（TWSE）官方真實籌碼、台指期全（夜盤＋日盤合併走勢）與最新即時夜盤／日盤報價」
2. 「即時美股行情（費半 SOX、那指 NASDAQ、S&P 500、台積電 ADR、輝達 NVDA、VIX、美債殖利率、台幣匯率）與最新財經頭條」
3. 「使用者目前打算操作的方向（多單策略 或 空單策略）」

寫出**淺顯易懂、專業術語皆附白話解釋、可直接輔助風控決策**的繁體中文盤後戰情分析。

嚴格規範：
- 所有台指期籌碼、台指全／夜盤點位與美股數字必須精確引用提供的真實數據，絕不可自行捏造數字。
- 請用一般投資人 30 秒就能看懂的白話風格解讀（例如提到「負乖離」、「散戶多空比」、「VWAP 成本」、「逆價差」時，務必順手說清楚對多單或空單意味著什麼）。
- 針對使用者選擇的「做多（多單）」或「做空（空單）」方向，給出具體的勝率評估、風險警示與關鍵防守點位。
- 若發現「籌碼面看似超跌，但美股／費半／夜盤或總經新聞存在重大利空」，務必明確給出「防接刀警示」；反之若使用者選空單而夜盤／美股強噴，務必給出「防軋空警示」。
- 最後附上一行簡短風險揭露（僅供量化研究與風控參考，非投資建議）。"""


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


def _call_neon_with_fallback(
    client: Any,
    prompt: str,
    previous_interaction_id: str | None = None,
) -> tuple[Any, str, str, str]:
    """
    Always try `gemini-4-neon` first (with native google_search, then with embedded live macro/news).
    If the key is on Free Tier (429 limit:0) or experiences temporary 503, seamlessly fall back
    so the cockpit never breaks, and return a transparent fallback note.
    Returns: (interaction, used_model, grounding_mode, fallback_notice)
    """
    attempts: list[tuple[str, bool]] = [
        ("gemini-4-neon", True),
        ("gemini-4-neon", False),
        ("gemini-4-hydrogen", False),
        ("gemini-3.5-flash-lite", False),
        ("gemini-3.1-flash-lite", False),
    ]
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
                if neon_free_tier_blocked:
                    notice = (
                        f"已預設優先呼叫 `gemini-4-neon`，但偵測目前 API Key 屬免費方案（Free Tier 對 Neon 限額為 0），"
                        f"已自動備援 `{model_name}` 完成分析；若於 Google AI Studio 開啟計費 (Paid Tier) 將自動直跑 `gemini-4-neon`。"
                    )
                else:
                    notice = f"`gemini-4-neon` 暫時尖峰滿載，已自動備援 `{model_name}` 完成本次分析。"
            return interaction, model_name, mode, notice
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
                    return interaction, model_name, mode, notice
                except Exception as exc2:  # noqa: BLE001
                    last_error = exc2
            continue

    raise RuntimeError(f"所有可用 Gemini 模型暫時無法回應：{last_error}")


def build_market_context_snapshot(
    master_df: pd.DataFrame,
    safety_eval: Mapping[str, Any],
    strategy_direction: str = "多單",
    pyramid_risk: Mapping[str, Any] | None = None,
    live_tx_quote: Mapping[str, Any] | None = None,
) -> str:
    """Serialize verified TAIFEX/TWSE chips, TX Full (night+day), live MIS quote, and Long/Short stance."""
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

    mg_date_tag = str(latest.get("margin_as_of_date") or latest["trade_date"])
    mg_pending_note = "（今日融資約 21:00 後公布，先沿用最新已公布日）" if latest.get("margin_is_pending") else ""

    lines = [
        f"【最新完整交易日】：{latest['trade_date']}",
        f"【台指期「全」（夜盤＋日盤合併完整走勢）】：",
        f"  - 近月契約 ({latest['front_month']}) 全日：開 {_f(latest.get('all_open'), ',.0f')} / 高 {_f(latest.get('all_high'), ',.0f')} / 低 {_f(latest.get('all_low'), ',.0f')} / 收 {_f(latest.get('all_close'), ',.0f')}（全盤振幅 {_f(latest.get('all_range_pts'), ',.0f')} 點、全盤總量 {_i(latest.get('all_volume'))} 口）",
        f"  - 當日盤後夜盤：開 {_f(latest.get('night_open'), ',.0f')} / 高 {_f(latest.get('night_high'), ',.0f')} / 低 {_f(latest.get('night_low'), ',.0f')} / 收 {_f(latest.get('night_close'), ',.0f')}（夜盤量 {_i(latest.get('night_volume'))} 口）",
        f"  - 當日一般日盤：開 {_f(latest['front_open'], ',.0f')} / 高 {_f(latest['front_high'], ',.0f')} / 低 {_f(latest['front_low'], ',.0f')} / 收 {_f(latest['front_close'], ',.0f')}（日盤量 {_i(latest['front_volume'])} 口、OI {_i(latest['front_oi'])} 口）",
        f"【次月轉倉】：次月 ({latest['next_month']}) 收 {_f(latest['next_close'], ',.0f')}、OI {_i(latest['next_oi'])} / 全市場總 OI {_i(latest['total_oi'])}",
    ]

    if live_tx_quote and live_tx_quote.get("ok") and live_tx_quote.get("active"):
        act = live_tx_quote["active"]
        lines.append(
            f"【期交所即時最新盤況 ({live_tx_quote.get('active_label', '即時')})】："
            f"{act.get('name')} 最新價 {_f(act.get('last'), ',.0f')}（漲跌 {_f(act.get('diff'), '+,.0f')} 點 / {_f(act.get('diff_pct'), '+.2f')}%），"
            f"開 {_f(act.get('open'), ',.0f')} / 高 {_f(act.get('high'), ',.0f')} / 低 {_f(act.get('low'), ',.0f')} / 量 {_i(act.get('volume'))} 口（報價時間 {act.get('time')}）"
        )
        if live_tx_quote.get("day") and live_tx_quote.get("night"):
            dq = live_tx_quote["day"]
            nq = live_tx_quote["night"]
            lines.append(
                f"  - 即時日盤：{dq.get('last'):,.0f} ({dq.get('diff'):+,.0f}) ｜ 即時夜盤：{nq.get('last'):,.0f} ({nq.get('diff'):+,.0f}，量 {nq.get('volume'):,})"
            )

    lines.extend(
        [
            f"【現貨與價差】：加權指數收 {_f(latest['taiex_close'])}（漲跌 {_f(latest.get('taiex_change_pts'), '+,.2f')}）、成交值 {_f(latest.get('trade_value_billion'), ',.1f')} 億、20MA 乖離 {_f(latest.get('taiex_bias_20d_pct'), '+.2f')}%、期現貨正逆價差 {_f(latest.get('basis_pts'), '+.2f')} 點",
            f"【外資大台籌碼】：未平倉淨口數 {_i(latest['net_oi'], signed=True)} 口（單日 {_i(latest['net_oi_change'], signed=True)} 口 / 近 3 日 {_i(latest.get('foreign_oi_3d_chg'), signed=True)} 口）",
            f"【外資持倉成本線】：",
            f"  - 版本 A（收盤價加權）：成本 {_f(latest['avg_cost_close'])}、緩衝 {_f(latest['buffer_pts_close'], '+,.1f')} 點、未實現 {_f(latest['unrealized_billion_close'], '+,.2f')} 億",
            f"  - 版本 B（期交所真實 VWAP）：成本 {_f(latest['avg_cost_vwap'])}、緩衝 {_f(latest['buffer_pts_vwap'], '+,.1f')} 點、未實現 {_f(latest['unrealized_billion_vwap'], '+,.2f')} 億",
            f"【散戶反指標】：微台 (TMF) 散戶多空比 {_f(latest.get('tmf_retail_ratio_pct'), '+.2f')}%（淨單 {_i(latest.get('tmf_retail_net_oi'), signed=True)} / 總OI {_i(latest.get('tmf_total_oi'))}）；小台 (MTX) 散戶多空比 {_f(latest.get('mtx_retail_ratio_pct'), '+.2f')}%（淨單 {_i(latest.get('mtx_retail_net_oi'), signed=True)} / 總OI {_i(latest.get('mtx_total_oi'))}）",
            f"【現貨法人與融資】：外資現貨 {_f(latest.get('spot_foreign_net_b'), '+.2f')} 億、三大法人合計 {_f(latest.get('spot_total_net_b'), '+.2f')} 億；融資餘額 (基準日 {mg_date_tag}{mg_pending_note}) {_f(latest.get('margin_balance_billion'))} 億（日增減 {_f(latest.get('margin_change_billion'), '+.2f')} 億 / 近5日清洗 {_f(latest.get('margin_5d_chg_pct'), '+.2f')}%）",
            f"【左側抄底安全評分】：{safety_eval.get('score_total', 0):.1f} / 100（{safety_eval.get('signal_label', '')}）",
        ]
    )
    for b in safety_eval.get("breakdown", []):
        lines.append(f"  - {b['factor']}：{b['raw_value']} -> {b['score']}/{b['max_score']} 分（{b['note']}）")

    lines.append("\n【近 5 個交易日籌碼與「台指期全」走勢】：")
    for _, r in recent5.iterrows():
        lines.append(
            f"  - {r['trade_date']} | 台指全(高{_f(r.get('all_high'), ',.0f')}/低{_f(r.get('all_low'), ',.0f')}/收{_f(r['front_close'], ',.0f')}) "
            f"| 外資淨OI {_i(r['net_oi'], signed=True)} | 微台散戶比 {_f(r.get('tmf_retail_ratio_pct'), '+.1f')}% "
            f"| 融資5日 {_f(r.get('margin_5d_chg_pct'), '+.2f')}% | 評分 {_f(r.get('dip_safety_score'), '.1f')}"
        )

    lines.append(f"\n【使用者目前操作意向（來自 Tab 3 金字塔風控方向）】：**{strategy_direction}**")
    if pyramid_risk and pyramid_risk.get("valid"):
        lines.append(
            f"  - 試算倉位參考：{pyramid_risk['net_direction']} {pyramid_risk['total_qty']} 口、綜合均價 {pyramid_risk['avg_entry_price']:,.1f}、實際槓桿 {pyramid_risk['actual_leverage']:.2f}x、"
            f"盤後追繳 {pyramid_risk.get('margin_call_price')}、盤中 25% 砍倉 {pyramid_risk.get('liquidation_price')}"
        )

    return "\n".join(lines)


def generate_daily_ai_brief(
    master_df: pd.DataFrame,
    safety_eval: Mapping[str, Any],
    api_key: str | None = None,
    strategy_direction: str = "多單",
    pyramid_risk: Mapping[str, Any] | None = None,
    macro_bundle: dict[str, Any] | None = None,
    live_tx_quote: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate a live grounded daily brief using unified Gemini 4 Neon + always-on global & TX Full grounding."""
    resolved_key = resolve_gemini_api_key(api_key)
    client = _build_client(resolved_key)

    bundle = macro_bundle if macro_bundle is not None else fetch_live_macro_bundle()
    live_tx = live_tx_quote if live_tx_quote is not None else fetch_taifex_live_tx_quote()
    macro_text = format_macro_bundle_text(bundle) if bundle else ""
    context_text = build_market_context_snapshot(
        master_df,
        safety_eval,
        strategy_direction=strategy_direction,
        pyramid_risk=pyramid_risk,
        live_tx_quote=live_tx,
    )
    latest_date = str(master_df["trade_date"].iloc[-1])
    now_tw = datetime.now().strftime("%Y-%m-%d %H:%M")

    prompt = f"""目前時間：{now_tw}（台北時間）。

=== 一、台指期「全」（夜盤＋日盤）即時盤況與官方籌碼（最新交易日 {latest_date}） ===
{context_text}

=== 二、即時國際美股行情與財經新聞頭條（永遠啟用聯網檢索） ===
{macro_text}

請以「白話好懂、抓重點、可直接執行」的風格，產出以下 5 個結構化段落（Markdown）：
1. **一、30 秒白話總結與【{strategy_direction}】方向評估**（先給一句白話結論：現在適不適合做「{strategy_direction}」？有沒有黑天鵝／防接刀或防軋空警示？）
2. **二、台指期「全」夜盤即時動態 × 美股連動**（結合即時夜盤最新價、費半 SOX、那指、台積電 ADR、VIX、美債與頭條新聞，解讀夜盤領先訊號與明日開盤跳空風險）
3. **三、外資成本防線與籌碼白話解讀**（外資淨空單、VWAP 成本緩衝與換月轉倉，白話說明外資現在是穩賺壓盤還是有被軋空壓力）
4. **四、散戶反指標與融資清洗進度**（微台／小台散戶多空比與融資近 5 日清洗幅度，白話判斷散戶有沒有洗乾淨）
5. **五、針對您的【{strategy_direction}】關鍵觀察價位與風控紀律**（明確列出觀察支撐／壓力、加碼與停損觸發點，並針對目前模擬槓桿／追繳／砍倉水位給予白話提醒）
"""

    interaction, used_model, grounding_mode, fallback_notice = _call_neon_with_fallback(
        client=client,
        prompt=prompt,
    )
    output_text = (getattr(interaction, "output_text", None) or "").strip()
    queries, sources = _extract_grounding_metadata(interaction)

    seen_urls = {s["url"] for s in sources}
    if not queries:
        queries = [
            "TAIFEX MIS 即時台指期夜盤／日盤報價",
            "Yahoo Finance (^SOX / ^IXIC / ^GSPC / TSM / NVDA / ^VIX / ^TNX / TWD=X)",
            "Google News RSS (美股/費半/台積電ADR/台指期/聯準會)",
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
        "strategy_direction": strategy_direction,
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
    previous_interaction_id: str | None = None,
    strategy_direction: str = "多單",
    pyramid_risk: Mapping[str, Any] | None = None,
    macro_bundle: dict[str, Any] | None = None,
    live_tx_quote: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Answer an interactive trader question using unified Gemini 4 Neon + always-on live grounding."""
    resolved_key = resolve_gemini_api_key(api_key)
    client = _build_client(resolved_key)

    bundle = macro_bundle if macro_bundle is not None else fetch_live_macro_bundle()
    live_tx = live_tx_quote if live_tx_quote is not None else fetch_taifex_live_tx_quote()
    macro_text = format_macro_bundle_text(bundle) if bundle else ""
    context_text = build_market_context_snapshot(
        master_df,
        safety_eval,
        strategy_direction=strategy_direction,
        pyramid_risk=pyramid_risk,
        live_tx_quote=live_tx,
    )
    now_tw = datetime.now().strftime("%Y-%m-%d %H:%M")

    user_input = (
        f"[目前台北時間 {now_tw}｜使用者方向：{strategy_direction}]\n"
        f"最新台指期「全」與籌碼數據：\n{context_text}\n\n"
        f"{macro_text}\n\n"
        f"使用者提問：{question}\n"
        "請用淺顯白話搭配具體數據給出直接可執行的回覆。"
    )

    interaction, used_model, grounding_mode, fallback_notice = _call_neon_with_fallback(
        client=client,
        prompt=user_input,
        previous_interaction_id=previous_interaction_id,
    )
    output_text = (getattr(interaction, "output_text", None) or "").strip()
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
    }
