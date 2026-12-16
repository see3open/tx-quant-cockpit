"""Real-time global market quotes (Yahoo Finance v8) & Taiwan/US finance headlines (Google News RSS).

100% free, zero API key required — provides real-time US equity & macro context
to ground Gemini AI briefs even on Gemini API Free Tier.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any
from urllib.parse import quote_plus

import requests

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
}

GLOBAL_SYMBOLS: list[tuple[str, str, str]] = [
    ("^SOX", "費城半導體 (SOX)", "index"),
    ("^IXIC", "那斯達克 (NASDAQ)", "index"),
    ("^GSPC", "標普 500 (S&P 500)", "index"),
    ("TSM", "台積電 ADR (TSM)", "stock"),
    ("NVDA", "輝達 (NVDA)", "stock"),
    ("^VIX", "恐慌指數 (VIX)", "vol"),
    ("^TNX", "10Y 美債殖利率", "rate"),
    ("TWD=X", "美元/台幣 (USD/TWD)", "fx"),
]


def _fetch_one_yahoo_quote(sym: str, label: str, kind: str) -> dict[str, Any]:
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
            # Compare against previous trading day's close
            prev_close = valid_pairs[-2][1] if abs(float(price) - float(valid_pairs[-1][1])) < 1e-6 else valid_pairs[-1][1]
        elif len(valid_pairs) == 1 and price is None:
            price = valid_pairs[0][1]

        price_f = float(price) if price is not None else None
        prev_f = float(prev_close) if prev_close is not None else None
        chg = (price_f - prev_f) if (price_f is not None and prev_f is not None) else None
        chg_pct = ((chg / prev_f) * 100.0) if (chg is not None and prev_f) else None
        market_ts = meta.get("regularMarketTime")
        as_of = datetime.fromtimestamp(market_ts).strftime("%m/%d %H:%M") if market_ts else ""

        return {
            "symbol": sym,
            "label": label,
            "kind": kind,
            "price": round(price_f, 2) if price_f is not None else None,
            "change": round(chg, 2) if chg is not None else None,
            "change_pct": round(chg_pct, 2) if chg_pct is not None else None,
            "as_of": as_of,
            "ok": price_f is not None,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "symbol": sym,
            "label": label,
            "kind": kind,
            "price": None,
            "change": None,
            "change_pct": None,
            "as_of": "",
            "ok": False,
            "error": str(exc),
        }


def fetch_global_market_quotes() -> list[dict[str, Any]]:
    """Fetch key US equity indices, TSM ADR, VIX, 10Y Treasury, and USD/TWD in parallel."""
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_fetch_one_yahoo_quote, sym, label, kind) for sym, label, kind in GLOBAL_SYMBOLS]
        return [f.result() for f in futures]


def fetch_finance_news_rss(
    query: str = "美股 OR 台積電ADR OR 費半 OR 台指期 OR 聯準會",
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
                items.append(
                    {
                        "title": title,
                        "url": link,
                        "pub_date": pub_date,
                        "source": source,
                    }
                )
    except Exception:  # noqa: BLE001
        pass
    return items


def fetch_live_macro_bundle(news_query: str | None = None) -> dict[str, Any]:
    """Fetch both global market quotes and breaking financial news headlines."""
    q = news_query or "美股 OR 台積電ADR OR 費半 OR 台指期 OR 聯準會"
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_quotes = pool.submit(fetch_global_market_quotes)
        f_news = pool.submit(fetch_finance_news_rss, q, 8)
        quotes = f_quotes.result()
        news = f_news.result()
    return {
        "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "quotes": quotes,
        "news": news,
    }


def format_macro_bundle_text(bundle: dict[str, Any]) -> str:
    """Format global quotes & news into a compact prompt block for Gemini."""
    lines = [f"【即時全球連動市場行情（抓取時間 {bundle.get('fetched_at', '')}）】"]
    for q in bundle.get("quotes", []):
        if q.get("ok"):
            unit = "%" if q["kind"] == "rate" else ""
            lines.append(
                f"  - {q['label']} ({q['symbol']})：{q['price']:,.2f}{unit}（{q['change_pct']:+.2f}%，更新 {q['as_of']}）"
            )
    news = bundle.get("news", [])
    if news:
        lines.append("\n【最新國際與台股財經新聞頭條（Google News 即時檢索）】")
        for idx, n in enumerate(news, 1):
            lines.append(f"  {idx}. [{n['pub_date']}] {n['title']}")
    return "\n".join(lines)
