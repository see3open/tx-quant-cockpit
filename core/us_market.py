"""Real-time US Pre/Post-Market & Live Tech Stocks (SOXX, NVDA, AMD, TSM, MU, ANT, AVGO, NQ=F)
+ Global Macro Indicators + Taiwan/US Finance Headlines (Google News RSS).

100% free, zero API key required. Uses Yahoo Finance v8 `includePrePost=true` to capture
real-time US Pre-Market (17:00~22:30 CST), Regular Market, and After-Hours movements.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote_plus

import requests

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
}

TZ_TAIPEI = timezone(timedelta(hours=8))

# Priority LIVE Pre-Market / Intraday / After-Hours US Tech & Semi Leaders requested by user
LIVE_US_TECH_SYMBOLS: list[tuple[str, str, str]] = [
    ("SOXX", "費半 ETF (SOXX)", "etf"),
    ("NVDA", "輝達 (NVDA)", "stock"),
    ("AMD", "超微 (AMD)", "stock"),
    ("TSM", "台積電 ADR (TSM)", "stock"),
    ("MU", "美光 (MU)", "stock"),
    ("ANT", "Anthropic (ANT)", "stock"),
    ("AVGO", "博通 (AVGO)", "stock"),
    ("NQ=F", "那指 100 期貨 (NQ=F)", "future"),
]

# Global Macro & Risk Sentiment Indicators
GLOBAL_MACRO_SYMBOLS: list[tuple[str, str, str]] = [
    ("^SOX", "費城半導體指數 (^SOX)", "index"),
    ("^IXIC", "那斯達克 (^IXIC)", "index"),
    ("^GSPC", "標普 500 (^GSPC)", "index"),
    ("ES=F", "標普 500 期貨 (ES=F)", "future"),
    ("^VIX", "恐慌指數 (VIX)", "vol"),
    ("^TNX", "10Y 美債殖利率", "rate"),
    ("TWD=X", "美元/台幣 (USD/TWD)", "fx"),
]


def _fmt_tw_time(epoch_sec: int | float | None) -> str:
    if not epoch_sec:
        return ""
    return datetime.fromtimestamp(float(epoch_sec), tz=TZ_TAIPEI).strftime("%m/%d %H:%M")


def _fetch_live_extended_quote(sym: str, label: str, kind: str) -> dict[str, Any]:
    """
    Fetch real-time Yahoo Finance v8 quote WITH pre-market & after-hours bars (`includePrePost=true`).
    Detects session state (`盤前 LIVE` / `盤中 LIVE` / `盤後 LIVE` / `24H 期指 LIVE` / `收盤`)
    and calculates exact % change vs regular market close (or previous close during regular hours).
    """
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{quote_plus(sym)}?range=1d&interval=5m&includePrePost=true"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
        resp.raise_for_status()
        res = (resp.json().get("chart", {}).get("result") or [None])[0]
        if not res:
            raise ValueError("Empty Yahoo result")

        meta = res.get("meta", {})
        timestamps = res.get("timestamp") or []
        closes = (res.get("indicators", {}).get("quote") or [{}])[0].get("close") or []
        valid_bars = [(t, float(c)) for t, c in zip(timestamps, closes) if c is not None]

        reg_price = meta.get("regularMarketPrice")
        reg_price_f = float(reg_price) if reg_price is not None else None
        prev_close = meta.get("chartPreviousClose") or meta.get("previousClose")
        prev_close_f = float(prev_close) if prev_close is not None else None
        reg_time = meta.get("regularMarketTime")

        last_ts, last_px = valid_bars[-1] if valid_bars else (reg_time or 0, reg_price_f or 0.0)
        ctp = meta.get("currentTradingPeriod") or {}
        pre_p = ctp.get("pre") or {}
        reg_p = ctp.get("regular") or {}
        post_p = ctp.get("post") or {}

        # Determine exact live session and reference price
        session_label = "📌 收盤"
        is_extended = False
        ref_px = prev_close_f

        if kind == "future":
            session_label = "⚡ 24H 期指 LIVE"
            live_px = last_px if valid_bars else (reg_price_f or 0.0)
            ref_px = prev_close_f or reg_price_f
            chg_pct = ((live_px - ref_px) / ref_px * 100.0) if (live_px and ref_px) else 0.0
            reg_chg_pct = chg_pct
        else:
            pre_s, pre_e = pre_p.get("start", 0), pre_p.get("end", 0)
            reg_s, reg_e = reg_p.get("start", 0), reg_p.get("end", 0)
            post_s, post_e = post_p.get("start", 0), post_p.get("end", 0)

            # Regular session % change vs previous day close
            reg_chg_pct = (
                ((reg_price_f - prev_close_f) / prev_close_f * 100.0)
                if (reg_price_f is not None and prev_close_f)
                else 0.0
            )

            if pre_s and pre_e and pre_s <= last_ts < pre_e and (reg_time is None or last_ts > reg_time):
                session_label = "🌅 盤前 LIVE"
                is_extended = True
                live_px = last_px
                ref_px = reg_price_f or prev_close_f
            elif post_s and post_e and post_s <= last_ts <= post_e and (reg_time is None or last_ts >= reg_e):
                session_label = "🌃 盤後 LIVE"
                is_extended = True
                live_px = last_px
                ref_px = reg_price_f or prev_close_f
            elif reg_s and reg_e and reg_s <= last_ts <= reg_e:
                session_label = "🔥 盤中 LIVE"
                live_px = reg_price_f if reg_price_f is not None else last_px
                ref_px = prev_close_f or live_px
            else:
                # Fallback: if last bar timestamp is newer than regularMarketTime, treat as extended quote
                if reg_time and last_ts > reg_time + 60 and reg_price_f is not None:
                    session_label = "🌅 盤前/盤後 LIVE"
                    is_extended = True
                    live_px = last_px
                    ref_px = reg_price_f
                else:
                    session_label = "📌 收盤"
                    live_px = reg_price_f if reg_price_f is not None else last_px
                    ref_px = prev_close_f or live_px

            chg_pct = ((live_px - ref_px) / ref_px * 100.0) if (live_px and ref_px) else 0.0

        chg_val = (live_px - ref_px) if (live_px is not None and ref_px is not None) else 0.0

        return {
            "symbol": sym,
            "label": label,
            "name": str(meta.get("shortName") or label),
            "kind": kind,
            "session_label": session_label,
            "is_extended": is_extended,
            "price": round(float(live_px), 2),
            "reg_price": round(float(reg_price_f), 2) if reg_price_f is not None else None,
            "ref_price": round(float(ref_px), 2) if ref_px is not None else None,
            "change": round(float(chg_val), 2),
            "change_pct": round(float(chg_pct), 2),
            "reg_change_pct": round(float(reg_chg_pct), 2),
            "as_of": _fmt_tw_time(last_ts or reg_time),
            "ok": live_px is not None and live_px > 0,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "symbol": sym,
            "label": label,
            "name": label,
            "kind": kind,
            "session_label": "—",
            "is_extended": False,
            "price": None,
            "reg_price": None,
            "ref_price": None,
            "change": None,
            "change_pct": None,
            "reg_change_pct": None,
            "as_of": "",
            "ok": False,
            "error": str(exc),
        }


def _fetch_macro_daily_quote(sym: str, label: str, kind: str) -> dict[str, Any]:
    """Fetch 5-day daily quote for indices, VIX, 10Y Treasury, and USD/TWD."""
    if kind == "future":
        return _fetch_live_extended_quote(sym, label, kind)
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{quote_plus(sym)}?range=5d&interval=1d"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
        resp.raise_for_status()
        result = resp.json()["chart"]["result"][0]
        meta = result.get("meta", {})
        closes_raw = result.get("indicators", {}).get("quote", [{}])[0].get("close", [])
        timestamps = result.get("timestamp") or []
        valid_pairs = [(ts, c) for ts, c in zip(timestamps, closes_raw) if c is not None]

        price = meta.get("regularMarketPrice")
        prev_close = meta.get("chartPreviousClose") or meta.get("previousClose")
        if len(valid_pairs) >= 2:
            if price is None:
                price = valid_pairs[-1][1]
            prev_close = valid_pairs[-2][1] if abs(float(price) - float(valid_pairs[-1][1])) / max(1.0, abs(float(price))) < 0.0005 else valid_pairs[-1][1]
        elif len(valid_pairs) == 1 and price is None:
            price = valid_pairs[0][1]

        price_f = float(price) if price is not None else None
        prev_f = float(prev_close) if prev_close is not None else None
        chg = (price_f - prev_f) if (price_f is not None and prev_f is not None) else None
        chg_pct = ((chg / prev_f) * 100.0) if (chg is not None and prev_f) else None
        market_ts = meta.get("regularMarketTime")

        return {
            "symbol": sym,
            "label": label,
            "kind": kind,
            "session_label": "📌 最新",
            "is_extended": False,
            "price": round(price_f, 2) if price_f is not None else None,
            "reg_price": round(price_f, 2) if price_f is not None else None,
            "change": round(chg, 2) if chg is not None else None,
            "change_pct": round(chg_pct, 2) if chg_pct is not None else None,
            "as_of": _fmt_tw_time(market_ts),
            "ok": price_f is not None,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "symbol": sym,
            "label": label,
            "kind": kind,
            "session_label": "—",
            "is_extended": False,
            "price": None,
            "reg_price": None,
            "change": None,
            "change_pct": None,
            "as_of": "",
            "ok": False,
            "error": str(exc),
        }


def fetch_finance_news_rss(
    query: str = "美股 OR 台積電ADR OR 費半 OR NVDA OR 台指期 OR 聯準會",
    limit: int = 8,
) -> list[dict[str, str]]:
    """Fetch recent Traditional Chinese market news via Google News RSS."""
    url = (
        f"https://news.google.com/rss/search?"
        f"q={quote_plus(query)}&hl=zh-TW&gl=TW&ceid=TW:zh-Hant"
    )
    items: list[dict[str, str]] = []
    try:
        resp = requests.get(url, headers=HEADERS, timeout=12)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
        for node in root.findall(".//item")[:limit]:
            title = (node.findtext("title") or "").strip()
            link = (node.findtext("link") or "").strip()
            pub_date = (node.findtext("pubDate") or "").strip()
            source = (node.findtext("source") or "").strip()
            if title and link:
                items.append({"title": title, "url": link, "pub_date": pub_date, "source": source})
    except Exception:  # noqa: BLE001
        pass
    return items


def fetch_live_macro_bundle(news_query: str | None = None) -> dict[str, Any]:
    """Fetch LIVE US pre/post-market tech stocks, global macro indices, and Google News RSS in parallel."""
    q = news_query or "美股 OR 台積電ADR OR 費半 OR NVDA OR 台指期 OR 聯準會"
    with ThreadPoolExecutor(max_workers=12) as pool:
        f_tech = [pool.submit(_fetch_live_extended_quote, sym, lbl, k) for sym, lbl, k in LIVE_US_TECH_SYMBOLS]
        f_macro = [pool.submit(_fetch_macro_daily_quote, sym, lbl, k) for sym, lbl, k in GLOBAL_MACRO_SYMBOLS]
        f_news = pool.submit(fetch_finance_news_rss, q, 8)

        tech_quotes = [f.result() for f in f_tech]
        macro_quotes = [f.result() for f in f_macro]
        news = f_news.result()

    # Compute live US tech/semi pre-market sentiment summary across SOXX/NVDA/AMD/TSM/MU/ANT/AVGO
    core_stocks = [t for t in tech_quotes if t.get("ok") and t["kind"] in ("etf", "stock") and t.get("change_pct") is not None]
    avg_tech_pct = round(sum(float(t["change_pct"]) for t in core_stocks) / len(core_stocks), 2) if core_stocks else 0.0
    any_ext = any(t.get("is_extended") for t in core_stocks)
    active_sessions = [t["session_label"] for t in core_stocks if t.get("session_label")]
    dominant_session = active_sessions[0] if active_sessions else "📌 收盤"

    if avg_tech_pct <= -2.5:
        sentiment = f"🚨 美股半導體／AI 盤前重挫（7 檔均值 {avg_tech_pct:+.2f}%），嚴防台指大幅向下跳空！"
    elif avg_tech_pct <= -1.0:
        sentiment = f"📉 美股科技股偏弱（7 檔均值 {avg_tech_pct:+.2f}%），不利台指多方表現"
    elif avg_tech_pct >= 2.5:
        sentiment = f"🚀 美股半導體／AI 強勢大漲（7 檔均值 {avg_tech_pct:+.2f}%），強力助攻台指偏多！"
    elif avg_tech_pct >= 1.0:
        sentiment = f"📈 美股科技股偏強（7 檔均值 {avg_tech_pct:+.2f}%），有利台指反彈或開高"
    else:
        sentiment = f"🟡 美股半導體／AI 溫和震盪（7 檔均值 {avg_tech_pct:+.2f}%）"

    return {
        "fetched_at": datetime.now(tz=TZ_TAIPEI).strftime("%Y-%m-%d %H:%M:%S"),
        "tech_quotes": tech_quotes,
        "macro_quotes": macro_quotes,
        # Keep `quotes` alias for backward compatibility (combining macro + key tech)
        "quotes": tech_quotes + macro_quotes,
        "tech_avg_pct": avg_tech_pct,
        "tech_is_extended": any_ext,
        "tech_session_label": dominant_session,
        "tech_sentiment": sentiment,
        "news": news,
    }


def format_macro_bundle_text(bundle: dict[str, Any]) -> str:
    """Format LIVE US pre/post-market stocks, global macro, and news into a prompt block for Gemini."""
    lines = [
        f"【LIVE 美股盤前／即時關鍵科技股（抓取時間 {bundle.get('fetched_at', '')}｜{bundle.get('tech_sentiment', '')}）】"
    ]
    for q in bundle.get("tech_quotes", []):
        if q.get("ok"):
            reg_note = (
                f"（對照正規收盤 {q['reg_price']:,.2f}）"
                if q.get("is_extended") and q.get("reg_price") is not None
                else ""
            )
            lines.append(
                f"  - [{q['session_label']}] {q['label']}：{q['price']:,.2f}（即時 {q['change_pct']:+.2f}%）{reg_note}｜更新 {q['as_of']}"
            )

    lines.append("\n【全球總經大盤與避險指標】")
    for q in bundle.get("macro_quotes", []):
        if q.get("ok"):
            unit = "%" if q["kind"] == "rate" else ""
            lines.append(f"  - {q['label']}：{q['price']:,.2f}{unit}（{q['change_pct']:+.2f}%，更新 {q['as_of']}）")

    news = bundle.get("news", [])
    if news:
        lines.append("\n【最新國際與台股財經新聞頭條（Google News 即時檢索）】")
        for idx, n in enumerate(news, 1):
            lines.append(f"  {idx}. [{n['pub_date']}] {n['title']}")
    return "\n".join(lines)
