"""Official TAIFEX & TWSE data fetchers with OpenAPI-first sync, FinMind backfill, and live quote fallback."""

from __future__ import annotations

import csv
import io
import logging
import os
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from core.db import (
    DEFAULT_DB_PATH,
    get_existing_dates,
    init_db,
    set_sync_meta,
    upsert_taifex_fut_contracts,
    upsert_taifex_fut_daily,
    upsert_taifex_inst_fut,
    upsert_taifex_inst_opt,
    upsert_taifex_large_traders,
    upsert_taifex_opt_oi_walls,
    upsert_twse_inst_spot,
    upsert_twse_margin_daily,
    upsert_twse_spot_daily,
)

logger = logging.getLogger(__name__)

TZ_TAIPEI = timezone(timedelta(hours=8))

# Official TAIFEX OpenAPI v1 (primary daily sync — JSON REST, unaffected by www.taifex.com.tw browser challenge)
TAIFEX_OPENAPI_INST_FUT_URL = (
    "https://openapi.taifex.com.tw/v1/"
    "MarketDataOfMajorInstitutionalTradersDetailsOfFuturesContractsBytheDate"
)
TAIFEX_OPENAPI_INST_OPT_URL = (
    "https://openapi.taifex.com.tw/v1/"
    "MarketDataOfMajorInstitutionalTradersDetailsOfCallsAndPutsBytheDate"
)
TAIFEX_OPENAPI_LARGE_TRADER_URL = "https://openapi.taifex.com.tw/v1/OpenInterestOfLargeTradersFutures"
TAIFEX_OPENAPI_FUT_URL = "https://openapi.taifex.com.tw/v1/DailyMarketReportFut"
TAIFEX_OPENAPI_OPT_URL = "https://openapi.taifex.com.tw/v1/DailyMarketReportOpt"

# Legacy TAIFEX web CSV download endpoints (kept as optional fallback when not behind Cloudflare challenge)
TAIFEX_INST_FUT_URL = "https://www.taifex.com.tw/cht/3/futContractsDateDown"
TAIFEX_INST_OPT_URL = "https://www.taifex.com.tw/cht/3/callsAndPutsDateDown"
TAIFEX_OPT_DAILY_URL = "https://www.taifex.com.tw/cht/3/dlOptDataDown"
TAIFEX_LARGE_TRADER_URL = "https://www.taifex.com.tw/cht/3/largeTraderFutDown"
TAIFEX_DAILY_FUT_URL = "https://www.taifex.com.tw/cht/3/dlFutDataDown"
TAIFEX_MIS_QUOTE_URL = "https://mis.taifex.com.tw/futures/api/getQuoteList"

# FinMind public REST API (multi-day historical TAIFEX backfill fallback)
FINMIND_API_URL = "https://api.finmindtrade.com/api/v4/data"

# Public live TX futures quote fallbacks when mis.taifex.com.tw is behind Cloudflare challenge
YAHOO_TW_TX_QUOTE_URL = (
    "https://tw.stock.yahoo.com/_td-stock/api/resource/StockServices.stockList;symbols=WTX%26"
)
TRADINGVIEW_FUTURES_SCAN_URL = "https://scanner.tradingview.com/futures/scan"

# Official TWSE RWD JSON endpoints
TWSE_MI_5MINS_HIST_URL = "https://www.twse.com.tw/rwd/zh/TAIEX/MI_5MINS_HIST"
TWSE_FMTQIK_URL = "https://www.twse.com.tw/rwd/zh/afterTrading/FMTQIK"
TWSE_BFI82U_URL = "https://www.twse.com.tw/rwd/zh/fund/BFI82U"
TWSE_MI_MARGN_URL = "https://www.twse.com.tw/rwd/zh/marginTrading/MI_MARGN"

PRODUCT_NAME_MAP = {
    "臺股期貨": "TX",
    "台股期貨": "TX",
    "小型臺指期貨": "MTX",
    "小型台指期貨": "MTX",
    "微型臺指期貨": "TMF",
    "微型台指期貨": "TMF",
}

PRODUCT_CODE_TO_NAME = {
    "TX": "臺股期貨",
    "MTX": "小型臺指期貨",
    "TMF": "微型臺指期貨",
}

INVESTOR_NAME_MAP = {
    "外資及陸資": "foreign",
    "外資": "foreign",
    "投信": "trust",
    "自營商": "dealer",
}

INVESTOR_CODE_TO_NAME = {
    "foreign": "外資及陸資",
    "trust": "投信",
    "dealer": "自營商",
}

TARGET_CONTRACTS = ("TX", "MTX", "TMF")

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "zh-TW,zh;q=0.9,en-US;q=0.8,en;q=0.7",
}


class TaifexLegacyBlockedError(RuntimeError):
    """Raised when legacy www.taifex.com.tw or mis.taifex.com.tw returns a Cloudflare anti-bot challenge."""


def build_session() -> requests.Session:
    """Create a requests Session with retry/backoff for transient HTTP errors."""
    session = requests.Session()
    session.headers.update(DEFAULT_HEADERS)
    retry = Retry(
        total=3,
        backoff_factor=1.2,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "POST"),
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _is_cloudflare_challenge(resp: requests.Response) -> bool:
    """Detect Cloudflare Managed Challenge / Turnstile interstitial responses."""
    if resp.status_code not in (403, 503):
        return False
    server = (resp.headers.get("Server") or "").lower()
    cf_mitigated = any(k.lower() == "cf-mitigated" for k in resp.headers)
    head = resp.text[:600].lower()
    return cf_mitigated or "just a moment" in head or ("cloudflare" in server and "<html" in head)


def _raise_for_taifex_response(resp: requests.Response) -> None:
    if _is_cloudflare_challenge(resp):
        raise TaifexLegacyBlockedError(
            f"TAIFEX 舊版網頁端點啟用 Cloudflare 驗證 (HTTP {resp.status_code}): {resp.url}"
        )
    resp.raise_for_status()


def _decode_taifex_bytes(raw: bytes) -> str:
    """Auto-detect cp950 / big5 / utf-8 encoding for TAIFEX CSV payloads."""
    for enc in ("cp950", "big5", "utf-8-sig", "utf-8"):
        try:
            text = raw.decode(enc)
            if "日期" in text[:200] or "契約" in text[:200] or "<html" in text[:200].lower():
                return text
        except UnicodeDecodeError:
            continue
    return raw.decode("cp950", errors="replace")


def _is_html_or_empty(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    head = stripped[:400].lower()
    if head.startswith("<") or "<html" in head or "<!doctype" in head:
        return True
    if "查無資料" in stripped[:300] or "無法下載" in stripped[:300]:
        return True
    return False


def _parse_int(val: object, default: int = 0) -> int:
    if val is None:
        return default
    s = str(val).strip().replace(",", "").replace("%", "")
    if not s or s in ("-", "--", "NULL", "None", "nan"):
        return default
    try:
        return int(round(float(s)))
    except ValueError:
        return default


def _parse_float(val: object) -> float | None:
    if val is None:
        return None
    s = str(val).strip().replace(",", "").replace("%", "")
    if not s or s in ("-", "--", "NULL", "None", "nan"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _norm_slash_date(raw_date: str) -> str | None:
    """Convert '2026/12/15', '115/12/15', '20261215', or '2026-12-15' to '2026-12-15'."""
    s = str(raw_date).strip()
    if not s:
        return None
    if "/" in s:
        parts = s.split("/")
        if len(parts) == 3:
            y = int(parts[0])
            if y < 1911:
                y += 1911
            return f"{y:04d}-{int(parts[1]):02d}-{int(parts[2]):02d}"
    elif len(s) == 8 and s.isdigit():
        return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    elif "-" in s and len(s) == 10:
        return s
    return None


def _date_chunks(start_dt: date, end_dt: date, max_days: int = 28) -> list[tuple[date, date]]:
    """Split [start_dt, end_dt] into inclusive ranges of at most max_days (<=30 for TAIFEX)."""
    chunks: list[tuple[date, date]] = []
    cur = start_dt
    while cur <= end_dt:
        chunk_end = min(cur + timedelta(days=max_days), end_dt)
        chunks.append((cur, chunk_end))
        cur = chunk_end + timedelta(days=1)
    return chunks


def _month_starts(start_dt: date, end_dt: date) -> list[date]:
    """Return first-of-month dates spanning [start_dt, end_dt]."""
    months: list[date] = []
    cur = date(start_dt.year, start_dt.month, 1)
    end_first = date(end_dt.year, end_dt.month, 1)
    while cur <= end_first:
        months.append(cur)
        if cur.month == 12:
            cur = date(cur.year + 1, 1, 1)
        else:
            cur = date(cur.year, cur.month + 1, 1)
    return months


def _filter_by_end_date(rows: list[dict[str, object]], max_date_iso: str) -> list[dict[str, object]]:
    return [r for r in rows if str(r.get("trade_date", "")) <= max_date_iso]


# ---------------------------------------------------------------------------
# 1. TAIFEX Official OpenAPI v1 Fetchers (Primary — Latest Trading Day JSON)
# ---------------------------------------------------------------------------

def fetch_taifex_openapi_inst_fut(
    session: requests.Session | None = None,
) -> list[dict[str, object]]:
    """Fetch latest trading day TAIFEX institutional futures report via Official OpenAPI v1."""
    sess = session or build_session()
    resp = sess.get(TAIFEX_OPENAPI_INST_FUT_URL, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    if not isinstance(data, list):
        return []

    results: list[dict[str, object]] = []
    for item in data:
        product_name = str(item.get("ContractCode", "")).strip()
        product_code = PRODUCT_NAME_MAP.get(product_name)
        if not product_code:
            continue
        investor_name = str(item.get("Item", "")).strip()
        investor_code = INVESTOR_NAME_MAP.get(investor_name)
        if not investor_code:
            continue
        trade_date = _norm_slash_date(str(item.get("Date", "")))
        if not trade_date:
            continue

        results.append(
            {
                "trade_date": trade_date,
                "product_code": product_code,
                "product_name": product_name,
                "investor_code": investor_code,
                "investor_name": investor_name,
                "long_trade_vol": _parse_int(item.get("TradingVolume(Long)")),
                "long_trade_val": _parse_int(item.get("TradingValue(Long)(Thousands)")),
                "short_trade_vol": _parse_int(item.get("TradingVolume(Short)")),
                "short_trade_val": _parse_int(item.get("TradingValue(Short)(Thousands)")),
                "net_trade_vol": _parse_int(item.get("TradingVolume(Net)")),
                "net_trade_val": _parse_int(item.get("TradingValue(Net)(Thousands)")),
                "long_oi": _parse_int(item.get("OpenInterest(Long)")),
                "long_oi_val": _parse_int(item.get("ContractValueofOpenInterest(Long)(Thousands)")),
                "short_oi": _parse_int(item.get("OpenInterest(Short)")),
                "short_oi_val": _parse_int(item.get("ContractValueofOpenInterest(Short)(Thousands)")),
                "net_oi": _parse_int(item.get("OpenInterest(Net)")),
                "net_oi_val": _parse_int(item.get("ContractValueofOpenInterest(Net)(Thousands)")),
            }
        )
    return results


def fetch_taifex_openapi_inst_opt(
    session: requests.Session | None = None,
) -> list[dict[str, object]]:
    """Fetch latest trading day TAIFEX institutional TXO CALL/PUT report via Official OpenAPI v1."""
    sess = session or build_session()
    resp = sess.get(TAIFEX_OPENAPI_INST_OPT_URL, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    if not isinstance(data, list):
        return []

    results: list[dict[str, object]] = []
    for item in data:
        product_name = str(item.get("ContractCode", "")).strip()
        if product_name not in ("臺指選擇權", "台指選擇權"):
            continue
        opt_type = str(item.get("CallPut", "")).strip().upper()
        if opt_type not in ("CALL", "PUT"):
            continue
        investor_name = str(item.get("Item", "")).strip()
        investor_code = INVESTOR_NAME_MAP.get(investor_name)
        if not investor_code:
            continue
        trade_date = _norm_slash_date(str(item.get("Date", "")))
        if not trade_date:
            continue

        results.append(
            {
                "trade_date": trade_date,
                "option_type": opt_type,
                "investor_code": investor_code,
                "investor_name": investor_name,
                "buy_trade_vol": _parse_int(item.get("TradingVolume(Long)")),
                "buy_trade_val": _parse_int(item.get("TradingValue(Long)(Thousands)")),
                "sell_trade_vol": _parse_int(item.get("TradingVolume(Short)")),
                "sell_trade_val": _parse_int(item.get("TradingValue(Short)(Thousands)")),
                "net_trade_vol": _parse_int(item.get("TradingVolume(Net)")),
                "net_trade_val": _parse_int(item.get("TradingValue(Net)(Thousands)")),
                "buy_oi": _parse_int(item.get("OpenInterest(Long)")),
                "buy_oi_val": _parse_int(item.get("ContractValueofOpenInterest(Long)(Thousands)")),
                "sell_oi": _parse_int(item.get("OpenInterest(Short)")),
                "sell_oi_val": _parse_int(item.get("ContractValueofOpenInterest(Short)(Thousands)")),
                "net_oi": _parse_int(item.get("OpenInterest(Net)")),
                "net_oi_val": _parse_int(item.get("ContractValueofOpenInterest(Net)(Thousands)")),
            }
        )
    return results


def _finalize_large_trader_records(
    raw_by_date: dict[str, dict[str, object]],
) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    for _td, rec in sorted(raw_by_date.items()):
        monthly_map: dict[str, dict[str, int]] = rec.pop("_monthly", {})  # type: ignore[assignment]
        if monthly_map:
            nearest_month = sorted(monthly_map.keys())[0]
            rec["near_month"] = nearest_month
            rec["top10_near_net"] = monthly_map[nearest_month].get("0", 0)
            rec["spec_near_net"] = monthly_map[nearest_month].get("1", 0)
        rec["nonspec_near_net"] = int(rec["top10_near_net"]) - int(rec["spec_near_net"])
        rec["nonspec_all_net"] = int(rec["top10_all_net"]) - int(rec["spec_all_net"])
        rec["top10_far_net"] = int(rec["top10_all_net"]) - int(rec["top10_near_net"])
        rec["spec_far_net"] = int(rec["spec_all_net"]) - int(rec["spec_near_net"])
        rec["nonspec_far_net"] = int(rec["nonspec_all_net"]) - int(rec["nonspec_near_net"])
        results.append(rec)
    return results


def fetch_taifex_openapi_large_traders(
    session: requests.Session | None = None,
) -> list[dict[str, object]]:
    """Fetch latest trading day TX Top-10 large traders OI via Official OpenAPI v1."""
    sess = session or build_session()
    resp = sess.get(TAIFEX_OPENAPI_LARGE_TRADER_URL, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    if not isinstance(data, list):
        return []

    by_date: dict[str, dict[str, object]] = {}
    for item in data:
        if str(item.get("Contract", "")).strip() != "TX":
            continue
        trade_date = _norm_slash_date(str(item.get("Date", "")))
        if not trade_date:
            continue
        month_code = str(item.get("SettlementMonth", "")).strip()
        trader_type = str(item.get("TypeOfTraders", "")).strip()
        if trader_type not in ("0", "1"):
            continue
        net_10 = _parse_int(item.get("Top10Buy")) - _parse_int(item.get("Top10Sell"))
        mkt_oi = _parse_int(item.get("OIOfMarket"))

        rec = by_date.setdefault(
            trade_date,
            {
                "trade_date": trade_date,
                "near_month": None,
                "top10_near_net": 0,
                "spec_near_net": 0,
                "nonspec_near_net": 0,
                "top10_all_net": 0,
                "spec_all_net": 0,
                "nonspec_all_net": 0,
                "top10_far_net": 0,
                "spec_far_net": 0,
                "nonspec_far_net": 0,
                "market_oi_all": 0,
                "_monthly": {},
            },
        )
        # OpenAPI uses "999912" (legacy CSV used "999999") for all-months total
        if month_code.startswith("9999"):
            if trader_type == "0":
                rec["top10_all_net"] = net_10
                rec["market_oi_all"] = mkt_oi
            else:
                rec["spec_all_net"] = net_10
        elif len(month_code) == 6 and month_code.isdigit() and month_code != "666666":
            monthly_map: dict[str, dict[str, int]] = rec["_monthly"]  # type: ignore[assignment]
            monthly_map.setdefault(month_code, {})[trader_type] = net_10

    return _finalize_large_trader_records(by_date)


def _aggregate_txo_oi_walls(
    rows_by_date: dict[str, list[tuple[str, str, int, int]]],
) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    for trade_date_iso, all_rows in sorted(rows_by_date.items()):
        if not all_rows:
            continue
        months_seen = {cm for cm, _, _, _ in all_rows}
        near_expiries = set(sorted(months_seen)[:2])
        total_oi: dict[tuple[str, int], int] = {}
        near_oi: dict[tuple[str, int], int] = {}
        for cm, opt_type, strike, oi in all_rows:
            key = (opt_type, strike)
            total_oi[key] = total_oi.get(key, 0) + oi
            if cm in near_expiries:
                near_oi[key] = near_oi.get(key, 0) + oi

        for (opt_type, strike), oi_sum in sorted(total_oi.items()):
            if oi_sum >= 200:
                results.append(
                    {
                        "trade_date": trade_date_iso,
                        "option_type": opt_type,
                        "strike": strike,
                        "oi": oi_sum,
                        "near_oi": near_oi.get((opt_type, strike), 0),
                    }
                )
    return results


def fetch_taifex_openapi_txo_oi_walls(
    session: requests.Session | None = None,
) -> list[dict[str, object]]:
    """Fetch latest trading day TXO strike-by-strike OI walls via Official OpenAPI v1."""
    sess = session or build_session()
    resp = sess.get(TAIFEX_OPENAPI_OPT_URL, timeout=45)
    resp.raise_for_status()
    data = resp.json()
    if not isinstance(data, list):
        return []

    rows_by_date: dict[str, list[tuple[str, str, int, int]]] = {}
    for item in data:
        if str(item.get("Contract", "")).strip() != "TXO":
            continue
        if str(item.get("TradingSession", "")).strip() != "一般":
            continue
        trade_date = _norm_slash_date(str(item.get("Date", "")))
        if not trade_date:
            continue
        cm = str(item.get("ContractMonth(Week)", "")).strip()
        cp_raw = str(item.get("CallPut", "")).strip()
        opt_type = "CALL" if cp_raw == "買權" else ("PUT" if cp_raw == "賣權" else "")
        if not opt_type or not cm:
            continue
        strike_f = _parse_float(item.get("StrikePrice"))
        oi = _parse_int(item.get("OpenInterest"))
        if strike_f is None or oi <= 0:
            continue
        rows_by_date.setdefault(trade_date, []).append((cm, opt_type, int(round(strike_f)), oi))

    return _aggregate_txo_oi_walls(rows_by_date)


# ---------------------------------------------------------------------------
# 2. Legacy TAIFEX CSV Fetchers (Optional Fallback When Not Cloudflare-Blocked)
# ---------------------------------------------------------------------------

def fetch_taifex_inst_fut(
    start_dt: date,
    end_dt: date,
    session: requests.Session | None = None,
    sleep_sec: float = 1.0,
) -> list[dict[str, object]]:
    """Fetch TAIFEX institutional futures daily report in <=28-day chunks via legacy CSV endpoint."""
    sess = session or build_session()
    results: list[dict[str, object]] = []
    chunks = _date_chunks(start_dt, end_dt, max_days=28)

    for idx, (c_start, c_end) in enumerate(chunks):
        payload = {
            "queryStartDate": c_start.strftime("%Y/%m/%d"),
            "queryEndDate": c_end.strftime("%Y/%m/%d"),
        }
        resp = sess.post(TAIFEX_INST_FUT_URL, data=payload, timeout=30)
        _raise_for_taifex_response(resp)
        text = _decode_taifex_bytes(resp.content)
        if not _is_html_or_empty(text):
            reader = csv.DictReader(io.StringIO(text))
            for raw_row in reader:
                row = {
                    (k.strip() if k else ""): (v.strip() if isinstance(v, str) else "")
                    for k, v in raw_row.items()
                    if k is not None
                }
                product_name = row.get("商品名稱", "")
                product_code = PRODUCT_NAME_MAP.get(product_name)
                if not product_code:
                    continue
                investor_name = row.get("身份別", "")
                investor_code = INVESTOR_NAME_MAP.get(investor_name)
                if not investor_code:
                    continue
                trade_date = _norm_slash_date(row.get("日期", ""))
                if not trade_date:
                    continue

                results.append(
                    {
                        "trade_date": trade_date,
                        "product_code": product_code,
                        "product_name": product_name,
                        "investor_code": investor_code,
                        "investor_name": investor_name,
                        "long_trade_vol": _parse_int(row.get("多方交易口數")),
                        "long_trade_val": _parse_int(row.get("多方交易契約金額(千元)")),
                        "short_trade_vol": _parse_int(row.get("空方交易口數")),
                        "short_trade_val": _parse_int(row.get("空方交易契約金額(千元)")),
                        "net_trade_vol": _parse_int(row.get("多空交易口數淨額")),
                        "net_trade_val": _parse_int(row.get("多空交易契約金額淨額(千元)")),
                        "long_oi": _parse_int(row.get("多方未平倉口數")),
                        "long_oi_val": _parse_int(row.get("多方未平倉契約金額(千元)")),
                        "short_oi": _parse_int(row.get("空方未平倉口數")),
                        "short_oi_val": _parse_int(row.get("空方未平倉契約金額(千元)")),
                        "net_oi": _parse_int(row.get("多空未平倉口數淨額")),
                        "net_oi_val": _parse_int(row.get("多空未平倉契約金額淨額(千元)")),
                    }
                )
        if idx < len(chunks) - 1 and sleep_sec > 0:
            time.sleep(sleep_sec)

    return results


def fetch_taifex_inst_opt(
    start_dt: date,
    end_dt: date,
    session: requests.Session | None = None,
    sleep_sec: float = 1.0,
) -> list[dict[str, object]]:
    """Fetch TAIFEX institutional TXO CALL/PUT daily report in <=28-day chunks via legacy CSV endpoint."""
    sess = session or build_session()
    results: list[dict[str, object]] = []
    chunks = _date_chunks(start_dt, end_dt, max_days=28)

    for idx, (c_start, c_end) in enumerate(chunks):
        payload = {
            "queryStartDate": c_start.strftime("%Y/%m/%d"),
            "queryEndDate": c_end.strftime("%Y/%m/%d"),
        }
        resp = sess.post(TAIFEX_INST_OPT_URL, data=payload, timeout=30)
        _raise_for_taifex_response(resp)
        text = _decode_taifex_bytes(resp.content)
        if not _is_html_or_empty(text):
            reader = csv.DictReader(io.StringIO(text))
            for raw_row in reader:
                row = {
                    (k.strip() if k else ""): (v.strip() if isinstance(v, str) else "")
                    for k, v in raw_row.items()
                    if k is not None
                }
                product_name = row.get("商品名稱", "")
                if product_name not in ("臺指選擇權", "台指選擇權"):
                    continue
                opt_type = row.get("買賣權別", "").upper()
                if opt_type not in ("CALL", "PUT"):
                    continue
                investor_name = row.get("身份別", "")
                investor_code = INVESTOR_NAME_MAP.get(investor_name)
                if not investor_code:
                    continue
                trade_date = _norm_slash_date(row.get("日期", ""))
                if not trade_date:
                    continue

                results.append(
                    {
                        "trade_date": trade_date,
                        "option_type": opt_type,
                        "investor_code": investor_code,
                        "investor_name": investor_name,
                        "buy_trade_vol": _parse_int(row.get("買方交易口數")),
                        "buy_trade_val": _parse_int(row.get("買方交易契約金額(千元)")),
                        "sell_trade_vol": _parse_int(row.get("賣方交易口數")),
                        "sell_trade_val": _parse_int(row.get("賣方交易契約金額(千元)")),
                        "net_trade_vol": _parse_int(row.get("交易口數買賣淨額")),
                        "net_trade_val": _parse_int(row.get("交易契約金額買賣淨額(千元)")),
                        "buy_oi": _parse_int(row.get("買方未平倉口數")),
                        "buy_oi_val": _parse_int(row.get("買方未平倉契約金額(千元)")),
                        "sell_oi": _parse_int(row.get("賣方未平倉口數")),
                        "sell_oi_val": _parse_int(row.get("賣方未平倉契約金額(千元)")),
                        "net_oi": _parse_int(row.get("未平倉口數買賣淨額")),
                        "net_oi_val": _parse_int(row.get("未平倉契約金額買賣淨額(千元)")),
                    }
                )
        if idx < len(chunks) - 1 and sleep_sec > 0:
            time.sleep(sleep_sec)

    return results


def fetch_taifex_large_traders(
    start_dt: date,
    end_dt: date,
    session: requests.Session | None = None,
    sleep_sec: float = 1.0,
) -> list[dict[str, object]]:
    """Fetch TAIFEX Top-10 large traders TX open interest via legacy CSV endpoint."""
    sess = session or build_session()
    by_date: dict[str, dict[str, object]] = {}
    chunks = _date_chunks(start_dt, end_dt, max_days=28)

    for idx, (c_start, c_end) in enumerate(chunks):
        payload = {
            "queryStartDate": c_start.strftime("%Y/%m/%d"),
            "queryEndDate": c_end.strftime("%Y/%m/%d"),
        }
        resp = sess.post(TAIFEX_LARGE_TRADER_URL, data=payload, timeout=30)
        _raise_for_taifex_response(resp)
        text = _decode_taifex_bytes(resp.content)
        if not _is_html_or_empty(text):
            reader = csv.DictReader(io.StringIO(text))
            for raw_row in reader:
                row = {
                    (k.strip() if k else ""): (v.strip() if isinstance(v, str) else "")
                    for k, v in raw_row.items()
                    if k is not None
                }
                if row.get("商品(契約)", "") != "TX":
                    continue
                trade_date = _norm_slash_date(row.get("日期", ""))
                if not trade_date:
                    continue
                month_code = row.get("到期月份(週別)", "")
                trader_type = row.get("交易人類別", "")
                if trader_type not in ("0", "1"):
                    continue
                net_10 = _parse_int(row.get("前十大交易人買方")) - _parse_int(row.get("前十大交易人賣方"))
                mkt_oi = _parse_int(row.get("全市場未沖銷部位數"))

                rec = by_date.setdefault(
                    trade_date,
                    {
                        "trade_date": trade_date,
                        "near_month": None,
                        "top10_near_net": 0,
                        "spec_near_net": 0,
                        "nonspec_near_net": 0,
                        "top10_all_net": 0,
                        "spec_all_net": 0,
                        "nonspec_all_net": 0,
                        "top10_far_net": 0,
                        "spec_far_net": 0,
                        "nonspec_far_net": 0,
                        "market_oi_all": 0,
                        "_monthly": {},
                    },
                )
                if month_code.startswith("9999"):
                    if trader_type == "0":
                        rec["top10_all_net"] = net_10
                        rec["market_oi_all"] = mkt_oi
                    else:
                        rec["spec_all_net"] = net_10
                elif len(month_code) == 6 and month_code.isdigit() and month_code != "666666":
                    monthly_map: dict[str, dict[str, int]] = rec["_monthly"]  # type: ignore[assignment]
                    monthly_map.setdefault(month_code, {})[trader_type] = net_10
        if idx < len(chunks) - 1 and sleep_sec > 0:
            time.sleep(sleep_sec)

    return _finalize_large_trader_records(by_date)


def fetch_taifex_txo_oi_walls(
    target_date_iso: str,
    session: requests.Session | None = None,
) -> list[dict[str, object]]:
    """Fetch TXO strike-by-strike CALL & PUT Open Interest for a single trading date via legacy CSV."""
    sess = session or build_session()
    dt_slash = target_date_iso.replace("-", "/")
    payload = {
        "down_type": "1",
        "commodity_id": "TXO",
        "queryStartDate": dt_slash,
        "queryEndDate": dt_slash,
    }
    resp = sess.post(TAIFEX_OPT_DAILY_URL, data=payload, timeout=30)
    _raise_for_taifex_response(resp)
    text = _decode_taifex_bytes(resp.content)
    if _is_html_or_empty(text):
        return []

    reader = csv.DictReader(io.StringIO(text))
    rows_by_date: dict[str, list[tuple[str, str, int, int]]] = {}
    for raw_row in reader:
        row = {
            (k.strip() if k else ""): (v.strip() if isinstance(v, str) else "")
            for k, v in raw_row.items()
            if k is not None
        }
        if row.get("交易時段") != "一般":
            continue
        cm = row.get("到期月份(週別)", "")
        cp_raw = row.get("買賣權", "")
        opt_type = "CALL" if cp_raw == "買權" else ("PUT" if cp_raw == "賣權" else "")
        if not opt_type or not cm:
            continue
        strike_f = _parse_float(row.get("履約價"))
        oi = _parse_int(row.get("未沖銷契約數"))
        if strike_f is None or oi <= 0:
            continue
        rows_by_date.setdefault(target_date_iso, []).append((cm, opt_type, int(round(strike_f)), oi))

    return _aggregate_txo_oi_walls(rows_by_date)


# ---------------------------------------------------------------------------
# 3. FinMind Historical Multi-Day Backfill Fetchers (Public REST API Fallback)
# ---------------------------------------------------------------------------

def _finmind_query(
    dataset: str,
    data_id: str,
    start_dt: date,
    end_dt: date,
    session: requests.Session | None = None,
) -> list[dict[str, object]]:
    """Query FinMind public v4 REST API (works without token; optionally uses FINMIND_API_TOKEN)."""
    sess = session or build_session()
    params = {
        "dataset": dataset,
        "data_id": data_id,
        "start_date": start_dt.isoformat(),
        "end_date": end_dt.isoformat(),
    }
    headers: dict[str, str] = {}
    token = (os.getenv("FINMIND_API_TOKEN") or "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"

    resp = sess.get(FINMIND_API_URL, params=params, headers=headers or None, timeout=45)
    if resp.status_code == 429:
        time.sleep(3.0)
        resp = sess.get(FINMIND_API_URL, params=params, headers=headers or None, timeout=45)
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("status") not in (200, "200") and payload.get("msg") != "success":
        raise RuntimeError(f"FinMind {dataset}({data_id}) error: {payload.get('msg')}")
    data = payload.get("data") or []
    return data if isinstance(data, list) else []


def fetch_finmind_inst_fut(
    start_dt: date,
    end_dt: date,
    contracts: tuple[str, ...] = TARGET_CONTRACTS,
    session: requests.Session | None = None,
    sleep_sec: float = 0.4,
) -> list[dict[str, object]]:
    """Backfill historical TAIFEX institutional futures (TX/MTX/TMF) from FinMind public API."""
    sess = session or build_session()
    results: list[dict[str, object]] = []
    for idx, cid in enumerate(contracts):
        rows = _finmind_query("TaiwanFuturesInstitutionalInvestors", cid, start_dt, end_dt, session=sess)
        for item in rows:
            investor_raw = str(item.get("institutional_investors", "")).strip()
            investor_code = INVESTOR_NAME_MAP.get(investor_raw)
            if not investor_code:
                continue
            trade_date = _norm_slash_date(str(item.get("date", "")))
            if not trade_date:
                continue
            l_vol = _parse_int(item.get("long_deal_volume"))
            l_val = _parse_int(item.get("long_deal_amount"))
            s_vol = _parse_int(item.get("short_deal_volume"))
            s_val = _parse_int(item.get("short_deal_amount"))
            l_oi = _parse_int(item.get("long_open_interest_balance_volume"))
            l_oi_val = _parse_int(item.get("long_open_interest_balance_amount"))
            s_oi = _parse_int(item.get("short_open_interest_balance_volume"))
            s_oi_val = _parse_int(item.get("short_open_interest_balance_amount"))

            results.append(
                {
                    "trade_date": trade_date,
                    "product_code": cid,
                    "product_name": PRODUCT_CODE_TO_NAME.get(cid, cid),
                    "investor_code": investor_code,
                    "investor_name": INVESTOR_CODE_TO_NAME.get(investor_code, investor_raw),
                    "long_trade_vol": l_vol,
                    "long_trade_val": l_val,
                    "short_trade_vol": s_vol,
                    "short_trade_val": s_val,
                    "net_trade_vol": l_vol - s_vol,
                    "net_trade_val": l_val - s_val,
                    "long_oi": l_oi,
                    "long_oi_val": l_oi_val,
                    "short_oi": s_oi,
                    "short_oi_val": s_oi_val,
                    "net_oi": l_oi - s_oi,
                    "net_oi_val": l_oi_val - s_oi_val,
                }
            )
        if idx < len(contracts) - 1 and sleep_sec > 0:
            time.sleep(sleep_sec)
    return results


def fetch_finmind_inst_opt(
    start_dt: date,
    end_dt: date,
    session: requests.Session | None = None,
) -> list[dict[str, object]]:
    """Backfill historical TAIFEX institutional TXO CALL/PUT report from FinMind public API."""
    sess = session or build_session()
    rows = _finmind_query("TaiwanOptionInstitutionalInvestors", "TXO", start_dt, end_dt, session=sess)
    results: list[dict[str, object]] = []
    for item in rows:
        cp_raw = str(item.get("call_put", "")).strip()
        if cp_raw in ("買權", "CALL", "call"):
            opt_type = "CALL"
        elif cp_raw in ("賣權", "PUT", "put"):
            opt_type = "PUT"
        else:
            continue
        investor_raw = str(item.get("institutional_investors", "")).strip()
        investor_code = INVESTOR_NAME_MAP.get(investor_raw)
        if not investor_code:
            continue
        trade_date = _norm_slash_date(str(item.get("date", "")))
        if not trade_date:
            continue

        b_vol = _parse_int(item.get("long_deal_volume"))
        b_val = _parse_int(item.get("long_deal_amount"))
        s_vol = _parse_int(item.get("short_deal_volume"))
        s_val = _parse_int(item.get("short_deal_amount"))
        b_oi = _parse_int(item.get("long_open_interest_balance_volume"))
        b_oi_val = _parse_int(item.get("long_open_interest_balance_amount"))
        s_oi = _parse_int(item.get("short_open_interest_balance_volume"))
        s_oi_val = _parse_int(item.get("short_open_interest_balance_amount"))

        results.append(
            {
                "trade_date": trade_date,
                "option_type": opt_type,
                "investor_code": investor_code,
                "investor_name": INVESTOR_CODE_TO_NAME.get(investor_code, investor_raw),
                "buy_trade_vol": b_vol,
                "buy_trade_val": b_val,
                "sell_trade_vol": s_vol,
                "sell_trade_val": s_val,
                "net_trade_vol": b_vol - s_vol,
                "net_trade_val": b_val - s_val,
                "buy_oi": b_oi,
                "buy_oi_val": b_oi_val,
                "sell_oi": s_oi,
                "sell_oi_val": s_oi_val,
                "net_oi": b_oi - s_oi,
                "net_oi_val": b_oi_val - s_oi_val,
            }
        )
    return results


def fetch_finmind_daily_futures(
    start_dt: date,
    end_dt: date,
    contracts: tuple[str, ...] = TARGET_CONTRACTS,
    session: requests.Session | None = None,
    sleep_sec: float = 0.4,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Backfill historical TAIFEX daily futures (一般 & 盤後) from FinMind public API."""
    sess = session or build_session()
    contract_rows: list[dict[str, object]] = []
    night_rows: list[dict[str, object]] = []

    for idx, cid in enumerate(contracts):
        rows = _finmind_query("TaiwanFuturesDaily", cid, start_dt, end_dt, session=sess)
        for item in rows:
            session_raw = str(item.get("trading_session", "")).strip()
            if session_raw not in ("position", "after_market"):
                continue
            c_month = str(item.get("contract_date", "")).strip()
            if not c_month or "/" in c_month:
                continue
            trade_date = _norm_slash_date(str(item.get("date", "")))
            if not trade_date:
                continue
            vol = _parse_int(item.get("volume"))
            oi = _parse_int(item.get("open_interest"))
            o_px = _parse_float(item.get("open"))
            h_px = _parse_float(item.get("max"))
            l_px = _parse_float(item.get("min"))
            c_px = _parse_float(item.get("close"))
            s_px = _parse_float(item.get("settlement_price"))
            if vol == 0 and (o_px == 0.0 and c_px == 0.0):
                o_px = h_px = l_px = c_px = None
            if s_px is not None and s_px <= 0.0:
                s_px = None

            row_obj = {
                "trade_date": trade_date,
                "contract": cid,
                "contract_month": c_month,
                "open": o_px,
                "high": h_px,
                "low": l_px,
                "close": c_px,
                "settle": s_px,
                "volume": vol,
                "oi": oi,
            }
            if session_raw == "position":
                contract_rows.append(row_obj)
            else:
                night_rows.append(row_obj)
        if idx < len(contracts) - 1 and sleep_sec > 0:
            time.sleep(sleep_sec)

    daily_rows = _aggregate_contracts_to_daily(contract_rows, night_rows=night_rows)
    return contract_rows, daily_rows


def fetch_finmind_txo_oi_walls(
    target_date_iso: str,
    session: requests.Session | None = None,
) -> list[dict[str, object]]:
    """Backfill TXO strike-by-strike OI walls for a specific date from FinMind public API."""
    dt = date.fromisoformat(target_date_iso)
    rows = _finmind_query("TaiwanOptionDaily", "TXO", dt, dt, session=session)
    rows_by_date: dict[str, list[tuple[str, str, int, int]]] = {}
    for item in rows:
        if str(item.get("trading_session", "")).strip() != "position":
            continue
        cm = str(item.get("contract_date", "")).strip()
        cp_raw = str(item.get("call_put", "")).strip().lower()
        opt_type = "CALL" if cp_raw in ("call", "買權") else ("PUT" if cp_raw in ("put", "賣權") else "")
        if not opt_type or not cm:
            continue
        strike_f = _parse_float(item.get("strike_price"))
        oi = _parse_int(item.get("open_interest"))
        if strike_f is None or oi <= 0:
            continue
        rows_by_date.setdefault(target_date_iso, []).append((cm, opt_type, int(round(strike_f)), oi))

    return _aggregate_txo_oi_walls(rows_by_date)


# ---------------------------------------------------------------------------
# 4. TAIFEX 期貨每日行情 (OpenAPI + dlFutDataDown) & Live TX Quote (MIS + Fallbacks)
# ---------------------------------------------------------------------------

def _aggregate_contracts_to_daily(
    contract_rows: list[dict[str, object]],
    night_rows: list[dict[str, object]] | None = None,
) -> list[dict[str, object]]:
    """Aggregate single-leg 一般 contracts + 盤後 night rows per (trade_date, contract) into day/night/full."""
    grouped: dict[tuple[str, str], list[dict[str, object]]] = {}
    for r in contract_rows:
        key = (str(r["trade_date"]), str(r["contract"]))
        grouped.setdefault(key, []).append(r)

    night_lookup: dict[tuple[str, str, str], dict[str, object]] = {}
    for nr in (night_rows or []):
        nkey = (str(nr["trade_date"]), str(nr["contract"]), str(nr["contract_month"]))
        night_lookup[nkey] = nr

    daily_rows: list[dict[str, object]] = []
    for (trade_date, contract), items in sorted(grouped.items()):
        total_oi = sum(int(x["oi"]) for x in items)
        total_volume = sum(int(x["volume"]) for x in items)

        # Standard monthly contracts have 6 digits YYYYMM (exclude weekly like 202612W4)
        monthly = [
            x
            for x in items
            if len(str(x["contract_month"])) == 6
            and str(x["contract_month"]).isdigit()
            and x["close"] is not None
        ]
        monthly.sort(key=lambda x: str(x["contract_month"]))

        if not monthly:
            monthly = [
                x
                for x in items
                if len(str(x["contract_month"])) == 6 and str(x["contract_month"]).isdigit()
            ]
            monthly.sort(key=lambda x: str(x["contract_month"]))

        front = monthly[0] if len(monthly) >= 1 else None
        nxt = monthly[1] if len(monthly) >= 2 else None

        front_month = str(front["contract_month"]) if front else None
        front_open = front["open"] if front else None
        front_high = front["high"] if front else None
        front_low = front["low"] if front else None
        front_close = front["close"] if front else None
        front_volume = int(front["volume"]) if front else 0

        # Match front-month night session (盤後) to build official 台指期「全」 (night + day)
        night = night_lookup.get((trade_date, contract, front_month)) if front_month else None
        night_open = night["open"] if night else None
        night_high = night["high"] if night else None
        night_low = night["low"] if night else None
        night_close = night["close"] if night else None
        night_volume = int(night["volume"]) if night else 0

        highs = [v for v in (night_high, front_high) if v is not None]
        lows = [v for v in (night_low, front_low) if v is not None]

        all_open = night_open if night_open is not None else front_open
        all_high = max(highs) if highs else front_high
        all_low = min(lows) if lows else front_low
        all_close = front_close
        all_volume = night_volume + front_volume

        daily_rows.append(
            {
                "trade_date": trade_date,
                "contract": contract,
                "front_month": front_month,
                "front_open": front_open,
                "front_high": front_high,
                "front_low": front_low,
                "front_close": front_close,
                "front_settle": front["settle"] if front else None,
                "front_volume": front_volume,
                "front_oi": int(front["oi"]) if front else 0,
                "next_month": nxt["contract_month"] if nxt else None,
                "next_open": nxt["open"] if nxt else None,
                "next_high": nxt["high"] if nxt else None,
                "next_low": nxt["low"] if nxt else None,
                "next_close": nxt["close"] if nxt else None,
                "next_settle": nxt["settle"] if nxt else None,
                "next_volume": int(nxt["volume"]) if nxt else 0,
                "next_oi": int(nxt["oi"]) if nxt else 0,
                "total_volume": total_volume,
                "total_oi": total_oi,
                "night_open": night_open,
                "night_high": night_high,
                "night_low": night_low,
                "night_close": night_close,
                "night_volume": night_volume,
                "all_open": all_open,
                "all_high": all_high,
                "all_low": all_low,
                "all_close": all_close,
                "all_volume": all_volume,
            }
        )

    return daily_rows


def fetch_taifex_openapi_latest(
    session: requests.Session | None = None,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Fetch latest trading day futures quotes (both 一般 & 盤後) from TAIFEX OpenAPI."""
    sess = session or build_session()
    resp = sess.get(TAIFEX_OPENAPI_FUT_URL, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    if not isinstance(data, list):
        return [], []

    contract_rows: list[dict[str, object]] = []
    night_rows: list[dict[str, object]] = []
    for item in data:
        contract = str(item.get("Contract", "")).strip()
        if contract not in TARGET_CONTRACTS:
            continue
        session_name = str(item.get("TradingSession", "")).strip()
        if session_name not in ("一般", "盤後"):
            continue
        c_month = str(item.get("ContractMonth(Week)", "")).strip()
        if not c_month or "/" in c_month:
            continue
        trade_date = _norm_slash_date(str(item.get("Date", "")))
        if not trade_date:
            continue

        row_obj = {
            "trade_date": trade_date,
            "contract": contract,
            "contract_month": c_month,
            "open": _parse_float(item.get("Open")),
            "high": _parse_float(item.get("High")),
            "low": _parse_float(item.get("Low")),
            "close": _parse_float(item.get("Last")),
            "settle": _parse_float(item.get("SettlementPrice")),
            "volume": _parse_int(item.get("Volume")),
            "oi": _parse_int(item.get("OpenInterest")),
        }
        if session_name == "一般":
            contract_rows.append(row_obj)
        else:
            night_rows.append(row_obj)

    daily_rows = _aggregate_contracts_to_daily(contract_rows, night_rows=night_rows)
    return contract_rows, daily_rows


def fetch_taifex_daily_futures(
    start_dt: date,
    end_dt: date,
    contracts: tuple[str, ...] = TARGET_CONTRACTS,
    session: requests.Session | None = None,
    sleep_sec: float = 1.0,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Fetch historical TAIFEX daily futures market report (both 一般 & 盤後) via legacy dlFutDataDown."""
    sess = session or build_session()
    contract_rows: list[dict[str, object]] = []
    night_rows: list[dict[str, object]] = []
    chunks = _date_chunks(start_dt, end_dt, max_days=28)

    total_calls = len(chunks) * len(contracts)
    call_idx = 0
    for c_start, c_end in chunks:
        for cid in contracts:
            call_idx += 1
            payload = {
                "down_type": "1",
                "commodity_id": cid,
                "queryStartDate": c_start.strftime("%Y/%m/%d"),
                "queryEndDate": c_end.strftime("%Y/%m/%d"),
            }
            resp = sess.post(TAIFEX_DAILY_FUT_URL, data=payload, timeout=30)
            _raise_for_taifex_response(resp)
            text = _decode_taifex_bytes(resp.content)
            if not _is_html_or_empty(text):
                reader = csv.DictReader(io.StringIO(text))
                for raw_row in reader:
                    row = {
                        (k.strip() if k else ""): (v.strip() if isinstance(v, str) else "")
                        for k, v in raw_row.items()
                        if k is not None
                    }
                    session_name = row.get("交易時段", "")
                    if session_name not in ("一般", "盤後"):
                        continue
                    contract = row.get("契約", "")
                    if contract != cid:
                        continue
                    c_month = row.get("到期月份(週別)", "")
                    if not c_month or "/" in c_month:
                        continue
                    trade_date = _norm_slash_date(row.get("交易日期", ""))
                    if not trade_date:
                        continue
                    row_obj = {
                        "trade_date": trade_date,
                        "contract": contract,
                        "contract_month": c_month,
                        "open": _parse_float(row.get("開盤價")),
                        "high": _parse_float(row.get("最高價")),
                        "low": _parse_float(row.get("最低價")),
                        "close": _parse_float(row.get("收盤價")),
                        "settle": _parse_float(row.get("結算價")),
                        "volume": _parse_int(row.get("成交量")),
                        "oi": _parse_int(row.get("未沖銷契約數")),
                    }
                    if session_name == "一般":
                        contract_rows.append(row_obj)
                    else:
                        night_rows.append(row_obj)
            if call_idx < total_calls and sleep_sec > 0:
                time.sleep(sleep_sec)

    daily_rows = _aggregate_contracts_to_daily(contract_rows, night_rows=night_rows)
    return contract_rows, daily_rows


def _fetch_live_tx_from_yahoo_tw(sess: requests.Session) -> dict[str, object] | None:
    """Fallback live TX front-month quote from Yahoo Taiwan Futures (`WTX&`)."""
    try:
        resp = sess.get(YAHOO_TW_TX_QUOTE_URL, timeout=10)
        resp.raise_for_status()
        items = resp.json()
        if not isinstance(items, list) or not items:
            return None
        item = items[0]

        def _raw_val(field: object) -> object:
            return field.get("raw") if isinstance(field, dict) else field

        last_px = _parse_float(_raw_val(item.get("price")))
        if last_px is None:
            return None

        raw_ts = str(item.get("regularMarketTime") or "").strip()
        is_night_quote = False
        fmt_time = ""
        if raw_ts:
            try:
                dt_tw = datetime.fromisoformat(raw_ts.replace("Z", "+00:00")).astimezone(TZ_TAIPEI)
                fmt_time = dt_tw.strftime("%m/%d %H:%M:%S")
                is_night_quote = dt_tw.hour >= 15 or dt_tw.hour < 6
            except ValueError:
                fmt_time = raw_ts

        quote = {
            "symbol_id": str(item.get("symbol") or "WTX&"),
            "name": str(item.get("symbolName") or "台指期近一"),
            "last": last_px,
            "open": _parse_float(_raw_val(item.get("regularMarketOpen"))),
            "high": _parse_float(_raw_val(item.get("regularMarketDayHigh"))),
            "low": _parse_float(_raw_val(item.get("regularMarketDayLow"))),
            "ref": _parse_float(_raw_val(item.get("regularMarketPreviousClose"))),
            "diff": _parse_float(_raw_val(item.get("change"))) or 0.0,
            "diff_pct": _parse_float(item.get("changePercent")) or 0.0,
            "volume": _parse_int(item.get("volume")),
            "time": fmt_time,
        }
        return {
            "quote": quote,
            "is_night": is_night_quote,
        }
    except Exception:  # noqa: BLE001
        return None


def _fetch_live_tx_from_tradingview(sess: requests.Session) -> dict[str, object] | None:
    """Tertiary fallback live TX front-month quote from TradingView Futures Scanner (`TAIFEX:TXF1!`)."""
    try:
        resp = sess.post(
            TRADINGVIEW_FUTURES_SCAN_URL,
            json={
                "symbols": {"tickers": ["TAIFEX:TXF1!"], "query": {"types": []}},
                "columns": ["name", "description", "close", "open", "high", "low", "change", "change_abs", "volume"],
            },
            timeout=10,
        )
        resp.raise_for_status()
        rows = resp.json().get("data") or []
        if not rows:
            return None
        d = rows[0].get("d") or []
        if len(d) < 9:
            return None
        last_px = _parse_float(d[2])
        if last_px is None:
            return None
        diff_val = _parse_float(d[7]) or 0.0
        now_tw = datetime.now(tz=TZ_TAIPEI)
        quote = {
            "symbol_id": "TAIFEX:TXF1!",
            "name": "台指期近月 (TXF1!)",
            "last": last_px,
            "open": _parse_float(d[3]),
            "high": _parse_float(d[4]),
            "low": _parse_float(d[5]),
            "ref": round(last_px - diff_val, 2),
            "diff": diff_val,
            "diff_pct": round(_parse_float(d[6]) or 0.0, 2),
            "volume": _parse_int(d[8]),
            "time": now_tw.strftime("%H:%M:%S"),
        }
        return {
            "quote": quote,
            "is_night": now_tw.hour >= 15 or now_tw.hour < 8,
        }
    except Exception:  # noqa: BLE001
        return None


def fetch_taifex_live_tx_quote(session: requests.Session | None = None) -> dict[str, object]:
    """
    Fetch real-time TX front-month quotes for Day & Night sessions.
    Priority:
      1) Official TAIFEX MIS API (MarketType=0 day + MarketType=1 night)
      2) Yahoo Taiwan Futures (`WTX&`) fallback when MIS is behind Cloudflare challenge
      3) TradingView Futures Scanner (`TAIFEX:TXF1!`) tertiary fallback
    """
    sess = session or build_session()
    mis_headers = {
        **DEFAULT_HEADERS,
        "Content-Type": "application/json;charset=UTF-8",
        "Referer": "https://mis.taifex.com.tw/futures/",
    }
    now_tw = datetime.now(tz=TZ_TAIPEI)
    mis_blocked = False

    def _query_session(market_type: str) -> dict[str, object] | None:
        nonlocal mis_blocked
        if mis_blocked:
            return None
        try:
            resp = sess.post(
                TAIFEX_MIS_QUOTE_URL,
                headers=mis_headers,
                json={
                    "MarketType": market_type,
                    "SymbolType": "F",
                    "KindID": "1",
                    "CID": "TXF",
                    "ExpireMonth": "",
                    "RowSize": "全部",
                    "PageNo": "",
                    "SortColumn": "",
                    "AscDesc": "A",
                },
                timeout=10,
            )
            if _is_cloudflare_challenge(resp):
                mis_blocked = True
                return None
            resp.raise_for_status()
            qlist = resp.json().get("RtData", {}).get("QuoteList", [])
            for item in qlist:
                sid = str(item.get("SymbolID", "")).strip()
                cname = str(item.get("DispCName", "")).strip()
                if not sid or sid.endswith("-S") or sid.endswith("-P") or "/" in cname:
                    continue
                last_px = _parse_float(item.get("CLastPrice"))
                if last_px is None:
                    continue
                raw_time = str(item.get("CTime", "")).strip()
                fmt_time = f"{raw_time[:2]}:{raw_time[2:4]}:{raw_time[4:6]}" if len(raw_time) == 6 else raw_time
                return {
                    "symbol_id": sid,
                    "name": cname,
                    "last": last_px,
                    "open": _parse_float(item.get("COpenPrice")),
                    "high": _parse_float(item.get("CHighPrice")),
                    "low": _parse_float(item.get("CLowPrice")),
                    "ref": _parse_float(item.get("CRefPrice")),
                    "diff": _parse_float(item.get("CDiff")) or 0.0,
                    "diff_pct": _parse_float(item.get("CDiffRate")) or 0.0,
                    "volume": _parse_int(item.get("CTotalVolume")),
                    "time": fmt_time,
                }
        except Exception:  # noqa: BLE001
            return None
        return None

    day_q = _query_session("0")
    night_q = _query_session("1")

    is_night_hours = now_tw.hour >= 15 or now_tw.hour < 8
    active = None
    active_label = ""
    source = "TAIFEX MIS"

    if is_night_hours and night_q:
        active = night_q
        active_label = "🌙 盤後夜盤即時"
    elif day_q:
        active = day_q
        active_label = "☀️ 一般日盤即時"
    elif night_q:
        active = night_q
        active_label = "🌙 盤後夜盤最新"

    # Automatic fallback when TAIFEX MIS is behind Cloudflare challenge or unreachable
    if active is None:
        ytw = _fetch_live_tx_from_yahoo_tw(sess)
        if ytw and ytw.get("quote"):
            active = ytw["quote"]  # type: ignore[assignment]
            is_night = bool(ytw["is_night"])
            if is_night:
                night_q = active
                active_label = "🌙 盤後夜盤報價"
            else:
                day_q = active
                active_label = "☀️ 一般日盤報價"
            source = "Yahoo TW Futures"

    if active is None:
        tv = _fetch_live_tx_from_tradingview(sess)
        if tv and tv.get("quote"):
            active = tv["quote"]  # type: ignore[assignment]
            is_night = bool(tv["is_night"])
            if is_night:
                night_q = active
                active_label = "🌙 盤後夜盤報價"
            else:
                day_q = active
                active_label = "☀️ 一般日盤報價"
            source = "TradingView"

    return {
        "ok": active is not None,
        "source": source if active is not None else "",
        "active_label": active_label,
        "active": active,
        "day": day_q,
        "night": night_q,
        "fetched_at": now_tw.strftime("%H:%M:%S"),
    }


# ---------------------------------------------------------------------------
# 5. TWSE 現貨指數、成交值、三大法人買賣超、融資餘額
# ---------------------------------------------------------------------------

def fetch_twse_spot_month(
    month_first: date,
    session: requests.Session | None = None,
    sleep_sec: float = 0.6,
) -> list[dict[str, object]]:
    """Fetch TAIEX OHLC (MI_5MINS_HIST) and market trade value (FMTQIK) for a calendar month."""
    sess = session or build_session()
    date_param = month_first.strftime("%Y%m%d")
    by_date: dict[str, dict[str, object]] = {}

    # 1) OHLC via MI_5MINS_HIST
    r1 = sess.get(
        TWSE_MI_5MINS_HIST_URL,
        params={"date": date_param, "response": "json"},
        timeout=25,
    )
    r1.raise_for_status()
    j1 = r1.json()
    if j1.get("stat") == "OK":
        for rec in j1.get("data", []):
            if len(rec) < 5:
                continue
            td = _norm_slash_date(rec[0])
            if not td:
                continue
            by_date[td] = {
                "trade_date": td,
                "open": _parse_float(rec[1]),
                "high": _parse_float(rec[2]),
                "low": _parse_float(rec[3]),
                "close": _parse_float(rec[4]),
                "change_pts": None,
                "trade_volume": None,
                "trade_value": None,
            }

    if sleep_sec > 0:
        time.sleep(sleep_sec)

    # 2) Trade value & change via FMTQIK
    r2 = sess.get(
        TWSE_FMTQIK_URL,
        params={"date": date_param, "response": "json"},
        timeout=25,
    )
    r2.raise_for_status()
    j2 = r2.json()
    if j2.get("stat") == "OK":
        for rec in j2.get("data", []):
            if len(rec) < 6:
                continue
            td = _norm_slash_date(rec[0])
            if not td:
                continue
            entry = by_date.setdefault(
                td,
                {
                    "trade_date": td,
                    "open": None,
                    "high": None,
                    "low": None,
                    "close": _parse_float(rec[4]),
                    "change_pts": None,
                    "trade_volume": None,
                    "trade_value": None,
                },
            )
            entry["trade_volume"] = _parse_int(rec[1])
            entry["trade_value"] = _parse_float(rec[2])
            if entry["close"] is None:
                entry["close"] = _parse_float(rec[4])
            entry["change_pts"] = _parse_float(rec[5])

    return list(by_date.values())


def fetch_twse_bfi82u_day(
    trade_date_iso: str,
    session: requests.Session | None = None,
) -> dict[str, object] | None:
    """Fetch TWSE daily institutional spot net buy/sell (BFI82U) for YYYY-MM-DD."""
    sess = session or build_session()
    day_param = trade_date_iso.replace("-", "")
    resp = sess.get(
        TWSE_BFI82U_URL,
        params={"type": "day", "dayDate": day_param, "response": "json"},
        timeout=25,
    )
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("stat") != "OK" or not payload.get("data"):
        return None

    foreign_buy = foreign_sell = foreign_net = 0.0
    trust_buy = trust_sell = trust_net = 0.0
    dealer_self_net = dealer_hedge_net = 0.0
    total_net = 0.0

    for row in payload["data"]:
        if len(row) < 4:
            continue
        name = str(row[0]).strip()
        buy = _parse_float(row[1]) or 0.0
        sell = _parse_float(row[2]) or 0.0
        net = _parse_float(row[3]) or 0.0

        if "外資" in name:
            foreign_buy += buy
            foreign_sell += sell
            foreign_net += net
        elif "投信" in name:
            trust_buy += buy
            trust_sell += sell
            trust_net += net
        elif "自營商" in name and "避險" in name:
            dealer_hedge_net += net
        elif "自營商" in name:
            dealer_self_net += net
        elif "合計" in name:
            total_net = net

    dealer_net = dealer_self_net + dealer_hedge_net
    if total_net == 0.0:
        total_net = foreign_net + trust_net + dealer_net

    return {
        "trade_date": trade_date_iso,
        "foreign_buy": foreign_buy,
        "foreign_sell": foreign_sell,
        "foreign_net": foreign_net,
        "trust_buy": trust_buy,
        "trust_sell": trust_sell,
        "trust_net": trust_net,
        "dealer_self_net": dealer_self_net,
        "dealer_hedge_net": dealer_hedge_net,
        "dealer_net": dealer_net,
        "total_net": total_net,
    }


def fetch_twse_margin_day(
    trade_date_iso: str,
    session: requests.Session | None = None,
) -> dict[str, object] | None:
    """Fetch TWSE daily margin trading summary (MI_MARGN selectType=MS) for YYYY-MM-DD."""
    sess = session or build_session()
    day_param = trade_date_iso.replace("-", "")
    resp = sess.get(
        TWSE_MI_MARGN_URL,
        params={"date": day_param, "selectType": "MS", "response": "json"},
        timeout=25,
    )
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("stat") != "OK":
        return None

    tables = payload.get("tables") or []
    summary_rows = None
    for tbl in tables:
        if tbl and tbl.get("data"):
            summary_rows = tbl["data"]
            break
    if not summary_rows:
        return None

    rec: dict[str, object] = {
        "trade_date": trade_date_iso,
        "margin_buy_units": 0,
        "margin_sell_units": 0,
        "margin_cash_repay_units": 0,
        "margin_prev_units": 0,
        "margin_balance_units": 0,
        "short_buy_units": 0,
        "short_sell_units": 0,
        "short_repay_units": 0,
        "short_prev_units": 0,
        "short_balance_units": 0,
        "margin_buy_k": 0.0,
        "margin_sell_k": 0.0,
        "margin_repay_k": 0.0,
        "margin_prev_k": 0.0,
        "margin_balance_k": 0.0,
        "margin_change_k": 0.0,
    }

    matched_amount = False
    for row in summary_rows:
        if len(row) < 6:
            continue
        label = str(row[0]).strip()
        if "融資(交易單位)" in label:
            rec["margin_buy_units"] = _parse_int(row[1])
            rec["margin_sell_units"] = _parse_int(row[2])
            rec["margin_cash_repay_units"] = _parse_int(row[3])
            rec["margin_prev_units"] = _parse_int(row[4])
            rec["margin_balance_units"] = _parse_int(row[5])
        elif "融券(交易單位)" in label:
            rec["short_buy_units"] = _parse_int(row[1])
            rec["short_sell_units"] = _parse_int(row[2])
            rec["short_repay_units"] = _parse_int(row[3])
            rec["short_prev_units"] = _parse_int(row[4])
            rec["short_balance_units"] = _parse_int(row[5])
        elif "融資金額" in label:
            prev_k = _parse_float(row[4]) or 0.0
            bal_k = _parse_float(row[5]) or 0.0
            rec["margin_buy_k"] = _parse_float(row[1]) or 0.0
            rec["margin_sell_k"] = _parse_float(row[2]) or 0.0
            rec["margin_repay_k"] = _parse_float(row[3]) or 0.0
            rec["margin_prev_k"] = prev_k
            rec["margin_balance_k"] = bal_k
            rec["margin_change_k"] = round(bal_k - prev_k, 2)
            matched_amount = True

    return rec if matched_amount else None


# ---------------------------------------------------------------------------
# 6. Orchestrated Incremental Sync Engine (OpenAPI-First + Smart Gap Backfill)
# ---------------------------------------------------------------------------

def sync_market_data(
    target_trading_days: int = 60,
    end_dt: date | None = None,
    start_dt: date | None = None,
    force_refresh_recent_days: int = 2,
    db_path: str | Path = DEFAULT_DB_PATH,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, object]:
    """
    Incrementally sync TAIFEX + TWSE official data into SQLite.
    Architecture:
      1) Sync TWSE monthly spot index first -> authoritative Taiwan trading calendar (auto-skips holidays).
      2) Sync all 5 Official TAIFEX OpenAPI v1 endpoints for latest trading day (fast JSON, zero Cloudflare block).
      3) Detect any true multi-day historical gaps vs TWSE trading calendar -> backfill via FinMind public API
         (and optional legacy TAIFEX CSV when not Cloudflare-challenged).
      4) Incrementally sync missing TWSE BFI82U (institutional spot) and MI_MARGN (margin balance) dates.
    """
    init_db(db_path)
    end_date = end_dt or datetime.now(tz=TZ_TAIPEI).date()
    if start_dt is None:
        lookback_cal_days = max(110, int(target_trading_days * 1.75) + 15)
        start_date = end_date - timedelta(days=lookback_cal_days)
    else:
        start_date = start_dt

    start_iso = start_date.isoformat()
    end_iso = end_date.isoformat()
    refresh_cutoff_iso = (
        (end_date - timedelta(days=max(0, int(force_refresh_recent_days)))).isoformat()
        if force_refresh_recent_days and force_refresh_recent_days > 0
        else None
    )

    def _log(msg: str) -> None:
        logger.info(msg)
        if progress_cb:
            progress_cb(msg)

    sess = build_session()
    stats: dict[str, object] = {
        "start_date": start_iso,
        "end_date": end_iso,
        "inst_fut_rows": 0,
        "inst_opt_rows": 0,
        "large_traders_rows": 0,
        "fut_daily_rows": 0,
        "opt_oi_walls_rows": 0,
        "spot_rows": 0,
        "inst_spot_rows": 0,
        "margin_rows": 0,
        "taifex_source": "TAIFEX OpenAPI v1",
        "pending_today_notice": "",
        "errors": [],
    }

    # --- Step 1: Sync TWSE monthly spot index first (gives authoritative Taiwan trading days) ---
    existing_spot_dates = get_existing_dates("twse_spot_daily", db_path=db_path)
    existing_inst_dates_pre = get_existing_dates("taifex_inst_fut", db_path=db_path)
    months = _month_starts(start_date, end_date)
    months_to_fetch: list[date] = []
    for m_start in months:
        ym = m_start.strftime("%Y-%m")
        month_inst_days = {d for d in existing_inst_dates_pre if d.startswith(ym)}
        month_spot_days = {d for d in existing_spot_dates if d.startswith(ym)}
        if ym == end_date.strftime("%Y-%m") or not month_spot_days or (month_inst_days - month_spot_days):
            months_to_fetch.append(m_start)

    total_spot_written = 0
    for idx, m_start in enumerate(months_to_fetch):
        _log(f"[TWSE] 下載大盤指數與成交值 ({m_start.strftime('%Y/%m')})...")
        try:
            spot_rows = _filter_by_end_date(fetch_twse_spot_month(m_start, session=sess, sleep_sec=0.6), end_iso)
            total_spot_written += upsert_twse_spot_daily(spot_rows, db_path=db_path)
        except Exception as exc:  # noqa: BLE001
            stats["errors"].append(f"TWSE spot {m_start}: {exc}")
        if idx < len(months_to_fetch) - 1:
            time.sleep(0.8)
    stats["spot_rows"] = total_spot_written

    # --- Step 2: Primary Official TAIFEX OpenAPI v1 sync (all 5 official tables) ---
    openapi_ok_count = 0
    openapi_dates: set[str] = set()

    # 2A. OpenAPI 三大法人期貨分商品日報
    try:
        _log("[TAIFEX OpenAPI] 同步最新三大法人期貨分商品日報...")
        oa_inst_fut = _filter_by_end_date(fetch_taifex_openapi_inst_fut(session=sess), end_iso)
        if oa_inst_fut:
            written = upsert_taifex_inst_fut(oa_inst_fut, db_path=db_path)
            stats["inst_fut_rows"] = int(stats["inst_fut_rows"]) + written
            openapi_dates.update(str(r["trade_date"]) for r in oa_inst_fut)
            openapi_ok_count += 1
            _log(f"[TAIFEX OpenAPI] 三大法人期貨寫入 {written} 筆（{max(str(r['trade_date']) for r in oa_inst_fut)}）")
    except Exception as exc:  # noqa: BLE001
        stats["errors"].append(f"TAIFEX OpenAPI inst_fut: {exc}")

    # 2B. OpenAPI 三大法人選擇權買賣權日報 (TXO CALL/PUT)
    try:
        _log("[TAIFEX OpenAPI] 同步最新三大法人選擇權買賣權日報 (CALL/PUT)...")
        oa_inst_opt = _filter_by_end_date(fetch_taifex_openapi_inst_opt(session=sess), end_iso)
        if oa_inst_opt:
            written = upsert_taifex_inst_opt(oa_inst_opt, db_path=db_path)
            stats["inst_opt_rows"] = int(stats["inst_opt_rows"]) + written
            openapi_dates.update(str(r["trade_date"]) for r in oa_inst_opt)
            openapi_ok_count += 1
            _log(f"[TAIFEX OpenAPI] 三大法人選擇權寫入 {written} 筆（{max(str(r['trade_date']) for r in oa_inst_opt)}）")
    except Exception as exc:  # noqa: BLE001
        stats["errors"].append(f"TAIFEX OpenAPI inst_opt: {exc}")

    # 2C. OpenAPI 台指期十大交易人未平倉日報
    try:
        _log("[TAIFEX OpenAPI] 同步最新台指期十大交易人未平倉日報...")
        oa_lt = _filter_by_end_date(fetch_taifex_openapi_large_traders(session=sess), end_iso)
        if oa_lt:
            written = upsert_taifex_large_traders(oa_lt, db_path=db_path)
            stats["large_traders_rows"] = int(stats["large_traders_rows"]) + written
            openapi_dates.update(str(r["trade_date"]) for r in oa_lt)
            openapi_ok_count += 1
            _log(f"[TAIFEX OpenAPI] 十大交易人寫入 {written} 筆（{max(str(r['trade_date']) for r in oa_lt)}）")
    except Exception as exc:  # noqa: BLE001
        stats["errors"].append(f"TAIFEX OpenAPI large_traders: {exc}")

    # 2D. OpenAPI 期貨每日行情 (TX/MTX/TMF 一般 + 盤後)
    try:
        _log("[TAIFEX OpenAPI] 同步最新期貨每日行情 (TX/MTX/TMF 日盤＋夜盤)...")
        oa_contracts, oa_daily = fetch_taifex_openapi_latest(session=sess)
        oa_contracts = _filter_by_end_date(oa_contracts, end_iso)
        oa_daily = _filter_by_end_date(oa_daily, end_iso)
        if oa_contracts:
            upsert_taifex_fut_contracts(oa_contracts, db_path=db_path)
        if oa_daily:
            written = upsert_taifex_fut_daily(oa_daily, db_path=db_path)
            stats["fut_daily_rows"] = int(stats["fut_daily_rows"]) + written
            openapi_dates.update(str(r["trade_date"]) for r in oa_daily)
            openapi_ok_count += 1
            _log(f"[TAIFEX OpenAPI] 期貨日行情寫入 {written} 筆（{max(str(r['trade_date']) for r in oa_daily)}）")
    except Exception as exc:  # noqa: BLE001
        stats["errors"].append(f"TAIFEX OpenAPI fut_daily: {exc}")

    # 2E. OpenAPI 選擇權 TXO 各履約價未平倉牆
    try:
        _log("[TAIFEX OpenAPI] 同步最新選擇權 TXO 各履約價未平倉牆...")
        oa_walls = _filter_by_end_date(fetch_taifex_openapi_txo_oi_walls(session=sess), end_iso)
        if oa_walls:
            written = upsert_taifex_opt_oi_walls(oa_walls, db_path=db_path)
            stats["opt_oi_walls_rows"] = int(stats["opt_oi_walls_rows"]) + written
            openapi_dates.update(str(r["trade_date"]) for r in oa_walls)
            openapi_ok_count += 1
            _log(f"[TAIFEX OpenAPI] 選擇權未平倉牆寫入 {written} 個關鍵履約價（{max(str(r['trade_date']) for r in oa_walls)}）")
    except Exception as exc:  # noqa: BLE001
        stats["errors"].append(f"TAIFEX OpenAPI opt_oi_walls: {exc}")

    # --- Step 2.5: Today's Early-Bird 3-Tier Waterfall (15:15~19:00 before OpenAPI v1 publishes) ---
    now_tw = datetime.now(tz=TZ_TAIPEI)
    openapi_latest = max(openapi_dates) if openapi_dates else ""
    twse_all_days = sorted(
        d for d in get_existing_dates("twse_spot_daily", db_path=db_path) if start_iso <= d <= end_iso
    )
    twse_latest = twse_all_days[-1] if twse_all_days else ""
    legacy_blocked = False
    is_after_1515 = (now_tw.hour > 15) or (now_tw.hour == 15 and now_tw.minute >= 15)
    should_probe_today = bool(
        twse_latest
        and (not openapi_latest or twse_latest > openapi_latest)
        and (twse_latest < now_tw.date().isoformat() or is_after_1515)
    )
    today_early_fetched = False

    if should_probe_today:
        today_td = twse_latest
        today_dt = date.fromisoformat(today_td)
        has_inst_fut = today_td in get_existing_dates("taifex_inst_fut", db_path=db_path)
        has_inst_opt = today_td in get_existing_dates("taifex_inst_opt", db_path=db_path)
        has_lt = today_td in get_existing_dates("taifex_large_traders", db_path=db_path)
        has_fut_daily = today_td in get_existing_dates(
            "taifex_fut_daily", where_clause="all_open IS NOT NULL", db_path=db_path
        )
        has_walls = today_td in get_existing_dates("taifex_opt_oi_walls", db_path=db_path)

        if not (has_inst_fut and has_inst_opt and has_lt and has_fut_daily and has_walls):
            _log(f"[當日搶鮮] 證交所最新收盤日 {today_td} 領先 OpenAPI ({openapi_latest or '無'})，啟動三層搶鮮瀑布...")
            got_from_web = False
            got_from_finmind = False

            # Tier 1 (15:15+ fastest): TAIFEX official web CSV for single day; fail-fast on first Cloudflare 403
            if not legacy_blocked:
                try:
                    if not has_inst_fut:
                        rows = [r for r in fetch_taifex_inst_fut(today_dt, today_dt, session=sess, sleep_sec=0.0) if r["trade_date"] == today_td]
                        if rows:
                            w = upsert_taifex_inst_fut(rows, db_path=db_path)
                            stats["inst_fut_rows"] = int(stats["inst_fut_rows"]) + w
                            has_inst_fut = True
                            got_from_web = True
                            _log(f"[當日搶鮮・主站] 三大法人期貨寫入 {w} 筆（{today_td}）")
                    if not has_inst_opt:
                        rows = [r for r in fetch_taifex_inst_opt(today_dt, today_dt, session=sess, sleep_sec=0.0) if r["trade_date"] == today_td]
                        if rows:
                            w = upsert_taifex_inst_opt(rows, db_path=db_path)
                            stats["inst_opt_rows"] = int(stats["inst_opt_rows"]) + w
                            has_inst_opt = True
                            got_from_web = True
                            _log(f"[當日搶鮮・主站] 三大法人選擇權寫入 {w} 筆（{today_td}）")
                    if not has_lt:
                        rows = [r for r in fetch_taifex_large_traders(today_dt, today_dt, session=sess, sleep_sec=0.0) if r["trade_date"] == today_td]
                        if rows:
                            w = upsert_taifex_large_traders(rows, db_path=db_path)
                            stats["large_traders_rows"] = int(stats["large_traders_rows"]) + w
                            has_lt = True
                            got_from_web = True
                            _log(f"[當日搶鮮・主站] 十大交易人寫入 {w} 筆（{today_td}）")
                    if not has_fut_daily:
                        c_rows, d_rows = fetch_taifex_daily_futures(today_dt, today_dt, session=sess, sleep_sec=0.0)
                        c_rows = [r for r in c_rows if r["trade_date"] == today_td]
                        d_rows = [r for r in d_rows if r["trade_date"] == today_td]
                        if c_rows:
                            upsert_taifex_fut_contracts(c_rows, db_path=db_path)
                        if d_rows:
                            w = upsert_taifex_fut_daily(d_rows, db_path=db_path)
                            stats["fut_daily_rows"] = int(stats["fut_daily_rows"]) + w
                            has_fut_daily = True
                            got_from_web = True
                            _log(f"[當日搶鮮・主站] 期貨日行情寫入 {w} 筆（{today_td}）")
                    if not has_walls:
                        w_rows = [r for r in fetch_taifex_txo_oi_walls(today_td, session=sess) if r["trade_date"] == today_td]
                        if w_rows:
                            w = upsert_taifex_opt_oi_walls(w_rows, db_path=db_path)
                            stats["opt_oi_walls_rows"] = int(stats["opt_oi_walls_rows"]) + w
                            has_walls = True
                            got_from_web = True
                            _log(f"[當日搶鮮・主站] 選擇權未平倉牆寫入 {w} 個履約價（{today_td}）")
                except TaifexLegacyBlockedError:
                    legacy_blocked = True
                    _log("[當日搶鮮・主站] 偵測 Cloudflare 驗證，立即優雅轉進第 2 層 FinMind 備援...")
                except Exception as exc:  # noqa: BLE001
                    _log(f"[當日搶鮮・主站] 單日嘗試略過：{exc}")

            # Tier 2 (16:30~18:00+ zero-Cloudflare): FinMind single-day probe for any remaining missing tables
            if not has_inst_fut:
                try:
                    fm_rows = [r for r in fetch_finmind_inst_fut(today_dt, today_dt, session=sess, sleep_sec=0.35) if r["trade_date"] == today_td]
                    if fm_rows:
                        w = upsert_taifex_inst_fut(fm_rows, db_path=db_path)
                        stats["inst_fut_rows"] = int(stats["inst_fut_rows"]) + w
                        has_inst_fut = True
                        got_from_finmind = True
                        _log(f"[當日搶鮮・FinMind] 三大法人期貨寫入 {w} 筆（{today_td}）")
                except Exception as exc:  # noqa: BLE001
                    _log(f"[當日搶鮮・FinMind] 三大法人期貨尚未更新或略過：{exc}")

            if not has_inst_opt:
                try:
                    fm_rows = [r for r in fetch_finmind_inst_opt(today_dt, today_dt, session=sess) if r["trade_date"] == today_td]
                    if fm_rows:
                        w = upsert_taifex_inst_opt(fm_rows, db_path=db_path)
                        stats["inst_opt_rows"] = int(stats["inst_opt_rows"]) + w
                        has_inst_opt = True
                        got_from_finmind = True
                        _log(f"[當日搶鮮・FinMind] 三大法人選擇權寫入 {w} 筆（{today_td}）")
                except Exception as exc:  # noqa: BLE001
                    _log(f"[當日搶鮮・FinMind] 三大法人選擇權尚未更新或略過：{exc}")

            if not has_fut_daily:
                try:
                    c_rows, d_rows = fetch_finmind_daily_futures(today_dt, today_dt, session=sess, sleep_sec=0.35)
                    c_rows = [r for r in c_rows if r["trade_date"] == today_td]
                    d_rows = [r for r in d_rows if r["trade_date"] == today_td]
                    if c_rows:
                        upsert_taifex_fut_contracts(c_rows, db_path=db_path)
                    if d_rows:
                        w = upsert_taifex_fut_daily(d_rows, db_path=db_path)
                        stats["fut_daily_rows"] = int(stats["fut_daily_rows"]) + w
                        has_fut_daily = True
                        got_from_finmind = True
                        _log(f"[當日搶鮮・FinMind] 期貨日行情寫入 {w} 筆（{today_td}）")
                except Exception as exc:  # noqa: BLE001
                    _log(f"[當日搶鮮・FinMind] 期貨日行情尚未更新或略過：{exc}")

            if not has_walls:
                try:
                    w_rows = [r for r in fetch_finmind_txo_oi_walls(today_td, session=sess) if r["trade_date"] == today_td]
                    if w_rows:
                        w = upsert_taifex_opt_oi_walls(w_rows, db_path=db_path)
                        stats["opt_oi_walls_rows"] = int(stats["opt_oi_walls_rows"]) + w
                        has_walls = True
                        got_from_finmind = True
                        _log(f"[當日搶鮮・FinMind] 選擇權未平倉牆寫入 {w} 個履約價（{today_td}）")
                except Exception as exc:  # noqa: BLE001
                    _log(f"[當日搶鮮・FinMind] 選擇權未平倉牆尚未更新或略過：{exc}")

            if got_from_web and got_from_finmind:
                stats["taifex_source"] = "TAIFEX 主站搶鮮 + FinMind + OpenAPI v1"
                today_early_fetched = True
            elif got_from_web:
                stats["taifex_source"] = "TAIFEX 主站當日搶鮮 + OpenAPI v1"
                today_early_fetched = True
            elif got_from_finmind:
                stats["taifex_source"] = "TAIFEX OpenAPI v1 + FinMind 當日搶鮮"
                today_early_fetched = True

    # --- Step 3: Smart Historical Gap Backfill (ONLY when true trading-day gaps exist) ---
    # Keep historical gap window anchored to openapi_latest so Step 3 does not re-probe today_td redundantly
    expected_upper = min(end_iso, openapi_latest) if openapi_latest else end_iso
    expected_days = [d for d in twse_all_days if d <= expected_upper]
    if len(expected_days) > target_trading_days:
        expected_window = expected_days[-target_trading_days:]
    else:
        expected_window = expected_days

    def _compute_missing_chunks(
        existing_set: set[str],
        ref_days: list[str],
        chunk_days: int = 89,
    ) -> list[tuple[date, date]]:
        """Return only <=chunk_days calendar sub-ranges that actually contain missing trading days."""
        missing = sorted(d for d in ref_days if d not in existing_set)
        if not missing:
            in_range_existing = [d for d in existing_set if start_iso <= d <= end_iso]
            if len(in_range_existing) < target_trading_days and not ref_days:
                return _date_chunks(start_date, end_date, max_days=chunk_days)
            return []
        missing_set = set(missing)
        raw_chunks = _date_chunks(date.fromisoformat(missing[0]), date.fromisoformat(missing[-1]), max_days=chunk_days)
        active_chunks: list[tuple[date, date]] = []
        for c_s, c_e in raw_chunks:
            cs_iso, ce_iso = c_s.isoformat(), c_e.isoformat()
            sub_missing = [d for d in missing_set if cs_iso <= d <= ce_iso]
            if sub_missing:
                active_chunks.append((date.fromisoformat(min(sub_missing)), date.fromisoformat(max(sub_missing))))
        return active_chunks

    # 3A. Backfill missing taifex_inst_fut dates (chunked <=89 days to avoid FinMind timeout/429)
    inst_chunks = _compute_missing_chunks(get_existing_dates("taifex_inst_fut", db_path=db_path), expected_window, chunk_days=89)
    if inst_chunks:
        _log(f"[歷史補齊] 偵測三大法人期貨缺口，分 {len(inst_chunks)} 段透過 FinMind 公開 API 安全補齊...")
        for c_idx, (g_start, g_end) in enumerate(inst_chunks, 1):
            try:
                _log(f"[FinMind] 三大法人期貨補齊段 {c_idx}/{len(inst_chunks)} ({g_start} ~ {g_end})...")
                fm_rows = fetch_finmind_inst_fut(g_start, g_end, session=sess, sleep_sec=0.55)
                if fm_rows:
                    written = upsert_taifex_inst_fut(fm_rows, db_path=db_path)
                    stats["inst_fut_rows"] = int(stats["inst_fut_rows"]) + written
                    stats["taifex_source"] = "TAIFEX OpenAPI v1 + FinMind Backfill"
                    _log(f"[FinMind] 三大法人期貨寫入 {written} 筆")
            except Exception as exc:  # noqa: BLE001
                stats["errors"].append(f"FinMind inst_fut backfill ({g_start}~{g_end}): {exc}")
                if not legacy_blocked:
                    try:
                        leg_rows = fetch_taifex_inst_fut(g_start, g_end, session=sess, sleep_sec=1.0)
                        if leg_rows:
                            written = upsert_taifex_inst_fut(leg_rows, db_path=db_path)
                            stats["inst_fut_rows"] = int(stats["inst_fut_rows"]) + written
                    except TaifexLegacyBlockedError as cf_exc:
                        legacy_blocked = True
                        stats["errors"].append(str(cf_exc))
                    except Exception as leg_exc:  # noqa: BLE001
                        stats["errors"].append(f"Legacy inst_fut backfill: {leg_exc}")
            if c_idx < len(inst_chunks):
                time.sleep(0.75)

    # 3B. Backfill missing taifex_inst_opt dates (chunked <=89 days)
    opt_chunks = _compute_missing_chunks(get_existing_dates("taifex_inst_opt", db_path=db_path), expected_window, chunk_days=89)
    if opt_chunks:
        _log(f"[歷史補齊] 偵測三大法人選擇權缺口，分 {len(opt_chunks)} 段透過 FinMind 公開 API 安全補齊...")
        for c_idx, (g_start, g_end) in enumerate(opt_chunks, 1):
            try:
                _log(f"[FinMind] 三大法人選擇權補齊段 {c_idx}/{len(opt_chunks)} ({g_start} ~ {g_end})...")
                fm_rows = fetch_finmind_inst_opt(g_start, g_end, session=sess)
                if fm_rows:
                    written = upsert_taifex_inst_opt(fm_rows, db_path=db_path)
                    stats["inst_opt_rows"] = int(stats["inst_opt_rows"]) + written
                    stats["taifex_source"] = "TAIFEX OpenAPI v1 + FinMind Backfill"
                    _log(f"[FinMind] 三大法人選擇權寫入 {written} 筆")
            except Exception as exc:  # noqa: BLE001
                stats["errors"].append(f"FinMind inst_opt backfill ({g_start}~{g_end}): {exc}")
                if not legacy_blocked:
                    try:
                        leg_rows = fetch_taifex_inst_opt(g_start, g_end, session=sess, sleep_sec=1.0)
                        if leg_rows:
                            written = upsert_taifex_inst_opt(leg_rows, db_path=db_path)
                            stats["inst_opt_rows"] = int(stats["inst_opt_rows"]) + written
                    except TaifexLegacyBlockedError as cf_exc:
                        legacy_blocked = True
                        stats["errors"].append(str(cf_exc))
                    except Exception as leg_exc:  # noqa: BLE001
                        stats["errors"].append(f"Legacy inst_opt backfill: {leg_exc}")
            if c_idx < len(opt_chunks):
                time.sleep(0.75)

    # 3C. Backfill missing taifex_fut_daily (including TX Full night+day columns, chunked <=89 days)
    existing_full_dates = get_existing_dates("taifex_fut_daily", where_clause="all_open IS NOT NULL", db_path=db_path)
    fut_chunks = _compute_missing_chunks(existing_full_dates, expected_window, chunk_days=89)
    if fut_chunks:
        _log(f"[歷史補齊] 偵測期貨日行情缺口，分 {len(fut_chunks)} 段透過 FinMind 公開 API 安全補齊...")
        for c_idx, (g_start, g_end) in enumerate(fut_chunks, 1):
            try:
                _log(f"[FinMind] 期貨日行情補齊段 {c_idx}/{len(fut_chunks)} ({g_start} ~ {g_end})...")
                c_rows, d_rows = fetch_finmind_daily_futures(g_start, g_end, session=sess, sleep_sec=0.55)
                if c_rows:
                    upsert_taifex_fut_contracts(c_rows, db_path=db_path)
                if d_rows:
                    written = upsert_taifex_fut_daily(d_rows, db_path=db_path)
                    stats["fut_daily_rows"] = int(stats["fut_daily_rows"]) + written
                    stats["taifex_source"] = "TAIFEX OpenAPI v1 + FinMind Backfill"
                    _log(f"[FinMind] 期貨日行情寫入 {written} 筆")
            except Exception as exc:  # noqa: BLE001
                stats["errors"].append(f"FinMind fut_daily backfill ({g_start}~{g_end}): {exc}")
                if not legacy_blocked:
                    try:
                        c_rows, d_rows = fetch_taifex_daily_futures(g_start, g_end, session=sess, sleep_sec=1.0)
                        if c_rows:
                            upsert_taifex_fut_contracts(c_rows, db_path=db_path)
                        if d_rows:
                            written = upsert_taifex_fut_daily(d_rows, db_path=db_path)
                            stats["fut_daily_rows"] = int(stats["fut_daily_rows"]) + written
                    except TaifexLegacyBlockedError as cf_exc:
                        legacy_blocked = True
                        stats["errors"].append(str(cf_exc))
                    except Exception as leg_exc:  # noqa: BLE001
                        stats["errors"].append(f"Legacy fut_daily backfill: {leg_exc}")
            if c_idx < len(fut_chunks):
                time.sleep(0.75)

    # 3D. Backfill missing taifex_large_traders (legacy CSV only; skip gracefully if Cloudflare-blocked)
    # Only probe legacy CSV when missing dates fall within the recent 60d window OR explicit backfill; single probe prevents spam
    lt_chunks = _compute_missing_chunks(get_existing_dates("taifex_large_traders", db_path=db_path), expected_window, chunk_days=28)
    if lt_chunks and not legacy_blocked:
        _log(f"[歷史補齊] 偵測十大交易人缺口（共 {len(lt_chunks)} 段），嘗試透過期交所端點補齊...")
        for g_start, g_end in lt_chunks:
            if legacy_blocked:
                break
            try:
                lt_rows = fetch_taifex_large_traders(g_start, g_end, session=sess, sleep_sec=1.0)
                if lt_rows:
                    written = upsert_taifex_large_traders(lt_rows, db_path=db_path)
                    stats["large_traders_rows"] = int(stats["large_traders_rows"]) + written
                    _log(f"[TAIFEX] 十大交易人補齊 {written} 筆 ({g_start}~{g_end})")
            except TaifexLegacyBlockedError as cf_exc:
                legacy_blocked = True
                stats["errors"].append(f"十大交易人歷史缺口 ({g_start}~{g_end}) 暫無法補齊（已自動跳過餘段防 403）：{cf_exc}")
                break
            except Exception as leg_exc:  # noqa: BLE001
                stats["errors"].append(f"Legacy large_traders backfill ({g_start}~{g_end}): {leg_exc}")

    # --- Step 4: Derive verified trading days & ensure latest TXO OI walls ---
    trading_days = sorted(
        d for d in get_existing_dates("taifex_inst_fut", db_path=db_path) if start_iso <= d <= end_iso
    )

    if trading_days:
        latest_td = trading_days[-1]
        existing_wall_dates = get_existing_dates("taifex_opt_oi_walls", db_path=db_path)
        if latest_td not in existing_wall_dates:
            _log(f"[歷史補齊] 補齊最新交易日選擇權未平倉牆 ({latest_td})...")
            try:
                wall_rows = fetch_finmind_txo_oi_walls(latest_td, session=sess)
                if wall_rows:
                    written = upsert_taifex_opt_oi_walls(wall_rows, db_path=db_path)
                    stats["opt_oi_walls_rows"] = int(stats["opt_oi_walls_rows"]) + written
                    _log(f"[FinMind] 選擇權未平倉牆寫入 {written} 個關鍵履約價")
            except Exception as exc:  # noqa: BLE001
                stats["errors"].append(f"FinMind TXO OI walls {latest_td}: {exc}")

    # --- Step 5: TWSE BFI82U (institutional spot) with adaptive throttling for large backfills ---
    existing_bfi_dates = get_existing_dates("twse_inst_spot", db_path=db_path)
    bfi_target_days = sorted(set(trading_days) | ({twse_latest} if twse_latest else set()))
    missing_bfi = [
        d for d in bfi_target_days if (d not in existing_bfi_dates) or (refresh_cutoff_iso and d >= refresh_cutoff_iso)
    ]
    if missing_bfi:
        bfi_sleep = 0.78 if len(missing_bfi) > 20 else 0.55
        _log(f"[TWSE] 增量補齊三大法人現貨買賣超 BFI82U，共 {len(missing_bfi)} 個交易日（節流 {bfi_sleep:.2f}s）...")
        bfi_written = 0
        for idx, td in enumerate(missing_bfi, 1):
            try:
                rec = fetch_twse_bfi82u_day(td, session=sess)
                if rec:
                    bfi_written += upsert_twse_inst_spot([rec], db_path=db_path)
            except Exception as exc:  # noqa: BLE001
                stats["errors"].append(f"BFI82U {td}: {exc}")
                time.sleep(1.5)
            if idx % 15 == 0 or idx == len(missing_bfi):
                _log(f"[TWSE] BFI82U 進度 {idx}/{len(missing_bfi)}")
            time.sleep(bfi_sleep)
        stats["inst_spot_rows"] = bfi_written

    # --- Step 6: TWSE MI_MARGN (margin balance) with adaptive throttling for large backfills ---
    existing_margin_dates = get_existing_dates("twse_margin_daily", db_path=db_path)
    missing_margin = [
        d for d in trading_days if (d not in existing_margin_dates) or (refresh_cutoff_iso and d >= refresh_cutoff_iso)
    ]
    if missing_margin:
        mg_sleep = 0.78 if len(missing_margin) > 20 else 0.55
        _log(f"[TWSE] 增量補齊信用交易融資融券 MI_MARGN，共 {len(missing_margin)} 個交易日（節流 {mg_sleep:.2f}s）...")
        margin_written = 0
        for idx, td in enumerate(missing_margin, 1):
            try:
                rec = fetch_twse_margin_day(td, session=sess)
                if rec:
                    margin_written += upsert_twse_margin_daily([rec], db_path=db_path)
            except Exception as exc:  # noqa: BLE001
                stats["errors"].append(f"MI_MARGN {td}: {exc}")
                time.sleep(1.5)
            if idx % 15 == 0 or idx == len(missing_margin):
                _log(f"[TWSE] MI_MARGN 進度 {idx}/{len(missing_margin)}")
            time.sleep(mg_sleep)
        stats["margin_rows"] = margin_written

    # Fail loudly ONLY if ALL primary TAIFEX sources failed completely
    if openapi_ok_count == 0 and int(stats["inst_fut_rows"]) == 0 and int(stats["fut_daily_rows"]) == 0:
        err_summary = "; ".join(str(e) for e in stats["errors"]) or "未知錯誤"
        raise RuntimeError(f"TAIFEX OpenAPI 與備援來源皆無法取得任何資料：{err_summary}")

    latest_synced = max(trading_days) if trading_days else ""
    latest_fut_daily = max(get_existing_dates("taifex_fut_daily", db_path=db_path), default="")
    latest_lt = max(get_existing_dates("taifex_large_traders", db_path=db_path), default="")

    if twse_latest and (not latest_synced or twse_latest > latest_synced):
        fut_partial = "（期貨日行情已先行入庫，三大法人待補）" if latest_fut_daily == twse_latest else ""
        if twse_latest == now_tw.date().isoformat() and not is_after_1515:
            stats["pending_today_notice"] = (
                f"ℹ️ 證交所大盤已收盤 ({twse_latest})，期交所盤後籌碼約 15:15 後陸續發布，請稍後再同步。"
            )
        elif legacy_blocked:
            stats["pending_today_notice"] = (
                f"ℹ️ 證交所大盤已收盤 ({twse_latest})，但雲端抓取期交所主站受 Cloudflare 限制{fut_partial}；"
                "FinMind 約 18:00、期交所 OpenAPI 約 19:00 更新當日籌碼，屆時請再同步。"
            )
        else:
            stats["pending_today_notice"] = (
                f"ℹ️ 證交所大盤已收盤 ({twse_latest})，期交所主站與 FinMind 尚未發布當日三大法人籌碼{fut_partial}；"
                "FinMind 約 18:00、期交所 OpenAPI 約 19:00 更新，屆時請再同步。"
            )
    elif twse_latest and latest_synced == twse_latest and today_early_fetched and latest_lt < twse_latest:
        stats["pending_today_notice"] = (
            f"ℹ️ 已搶鮮同步 {twse_latest} 當日期貨與選擇權三大法人籌碼（十大交易人待 19:00 期交所 OpenAPI、融資餘額待 21:00 證交所更新後自動補齊）。"
        )

    set_sync_meta("last_sync", latest_synced, db_path=db_path)
    stats["trading_days_count"] = len(trading_days)
    stats["latest_trade_date"] = latest_synced
    _log(
        f"[完成] 資料庫同步完成（來源：{stats['taifex_source']}），"
        f"涵蓋 {len(trading_days)} 個交易日（最新：{latest_synced}）。"
    )
    if stats["pending_today_notice"]:
        _log(str(stats["pending_today_notice"]))
    return stats
