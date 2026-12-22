"""Official TAIFEX & TWSE data fetchers with encoding detection, chunking, and incremental sync."""

from __future__ import annotations

import csv
import io
import logging
import time
from datetime import date, datetime, timedelta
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

TAIFEX_INST_FUT_URL = "https://www.taifex.com.tw/cht/3/futContractsDateDown"
TAIFEX_INST_OPT_URL = "https://www.taifex.com.tw/cht/3/callsAndPutsDateDown"
TAIFEX_OPT_DAILY_URL = "https://www.taifex.com.tw/cht/3/dlOptDataDown"
TAIFEX_LARGE_TRADER_URL = "https://www.taifex.com.tw/cht/3/largeTraderFutDown"
TAIFEX_OPENAPI_FUT_URL = "https://openapi.taifex.com.tw/v1/DailyMarketReportFut"
TAIFEX_DAILY_FUT_URL = "https://www.taifex.com.tw/cht/3/dlFutDataDown"
TAIFEX_MIS_QUOTE_URL = "https://mis.taifex.com.tw/futures/api/getQuoteList"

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

INVESTOR_NAME_MAP = {
    "外資及陸資": "foreign",
    "外資": "foreign",
    "投信": "trust",
    "自營商": "dealer",
}

TARGET_CONTRACTS = ("TX", "MTX", "TMF")

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "zh-TW,zh;q=0.9,en-US;q=0.8,en;q=0.7",
}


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
    """Convert '2026/12/15' or '20261215' to '2026-12-15'."""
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


# ---------------------------------------------------------------------------
# 1. TAIFEX 三大法人期貨分商品日報
# ---------------------------------------------------------------------------

def fetch_taifex_inst_fut(
    start_dt: date,
    end_dt: date,
    session: requests.Session | None = None,
    sleep_sec: float = 1.0,
) -> list[dict[str, object]]:
    """Fetch TAIFEX institutional futures daily report in <=28-day chunks."""
    sess = session or build_session()
    results: list[dict[str, object]] = []
    chunks = _date_chunks(start_dt, end_dt, max_days=28)

    for idx, (c_start, c_end) in enumerate(chunks):
        payload = {
            "queryStartDate": c_start.strftime("%Y/%m/%d"),
            "queryEndDate": c_end.strftime("%Y/%m/%d"),
        }
        resp = sess.post(TAIFEX_INST_FUT_URL, data=payload, timeout=30)
        resp.raise_for_status()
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


# ---------------------------------------------------------------------------
# 1B. TAIFEX 三大法人選擇權買賣權分商品日報 (TXO CALL & PUT 口數與金額)
# ---------------------------------------------------------------------------

def fetch_taifex_inst_opt(
    start_dt: date,
    end_dt: date,
    session: requests.Session | None = None,
    sleep_sec: float = 1.0,
) -> list[dict[str, object]]:
    """Fetch TAIFEX institutional TXO CALL/PUT daily report in <=28-day chunks."""
    sess = session or build_session()
    results: list[dict[str, object]] = []
    chunks = _date_chunks(start_dt, end_dt, max_days=28)

    for idx, (c_start, c_end) in enumerate(chunks):
        payload = {
            "queryStartDate": c_start.strftime("%Y/%m/%d"),
            "queryEndDate": c_end.strftime("%Y/%m/%d"),
        }
        resp = sess.post(TAIFEX_INST_OPT_URL, data=payload, timeout=30)
        resp.raise_for_status()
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


# ---------------------------------------------------------------------------
# 1C. TAIFEX 台指期十大交易人未平倉日報 (前十大 / 特定法人 / 非特法)
# ---------------------------------------------------------------------------

def fetch_taifex_large_traders(
    start_dt: date,
    end_dt: date,
    session: requests.Session | None = None,
    sleep_sec: float = 1.0,
) -> list[dict[str, object]]:
    """Fetch TAIFEX Top-10 large traders TX open interest (near month vs all months)."""
    sess = session or build_session()
    by_date: dict[str, dict[str, object]] = {}
    chunks = _date_chunks(start_dt, end_dt, max_days=28)

    for idx, (c_start, c_end) in enumerate(chunks):
        payload = {
            "queryStartDate": c_start.strftime("%Y/%m/%d"),
            "queryEndDate": c_end.strftime("%Y/%m/%d"),
        }
        resp = sess.post(TAIFEX_LARGE_TRADER_URL, data=payload, timeout=30)
        resp.raise_for_status()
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
                    },
                )
                if month_code == "999999":
                    if trader_type == "0":
                        rec["top10_all_net"] = net_10
                        rec["market_oi_all"] = mkt_oi
                    else:
                        rec["spec_all_net"] = net_10
                elif len(month_code) == 6 and month_code.isdigit() and month_code != "666666":
                    # Near monthly contract (YYYYMM)
                    rec["near_month"] = month_code
                    if trader_type == "0":
                        rec["top10_near_net"] = net_10
                    else:
                        rec["spec_near_net"] = net_10
        if idx < len(chunks) - 1 and sleep_sec > 0:
            time.sleep(sleep_sec)

    results: list[dict[str, object]] = []
    for td, rec in sorted(by_date.items()):
        rec["nonspec_near_net"] = int(rec["top10_near_net"]) - int(rec["spec_near_net"])
        rec["nonspec_all_net"] = int(rec["top10_all_net"]) - int(rec["spec_all_net"])
        rec["top10_far_net"] = int(rec["top10_all_net"]) - int(rec["top10_near_net"])
        rec["spec_far_net"] = int(rec["spec_all_net"]) - int(rec["spec_near_net"])
        rec["nonspec_far_net"] = int(rec["nonspec_all_net"]) - int(rec["nonspec_near_net"])
        results.append(rec)
    return results


# ---------------------------------------------------------------------------
# 1D. TAIFEX 臺指選擇權 (TXO) 各履約價未平倉牆 (CALL 壓力牆 / PUT 支撐地板)
# ---------------------------------------------------------------------------

def fetch_taifex_txo_oi_walls(
    target_date_iso: str,
    session: requests.Session | None = None,
) -> list[dict[str, object]]:
    """Fetch TXO strike-by-strike CALL & PUT Open Interest for a single trading date."""
    sess = session or build_session()
    dt_slash = target_date_iso.replace("-", "/")
    payload = {
        "down_type": "1",
        "commodity_id": "TXO",
        "queryStartDate": dt_slash,
        "queryEndDate": dt_slash,
    }
    resp = sess.post(TAIFEX_OPT_DAILY_URL, data=payload, timeout=30)
    resp.raise_for_status()
    text = _decode_taifex_bytes(resp.content)
    if _is_html_or_empty(text):
        return []

    reader = csv.DictReader(io.StringIO(text))
    total_oi: dict[tuple[str, int], int] = {}
    near_oi: dict[tuple[str, int], int] = {}
    all_rows: list[tuple[str, str, int, int]] = []
    months_seen: set[str] = set()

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
        strike = int(round(strike_f))
        months_seen.add(cm)
        all_rows.append((cm, opt_type, strike, oi))

    if not all_rows:
        return []

    # Identify nearest 2 active expiry codes (weekly + front monthly) for near_oi focus
    near_expiries = set(sorted(months_seen)[:2])
    for cm, opt_type, strike, oi in all_rows:
        key = (opt_type, strike)
        total_oi[key] = total_oi.get(key, 0) + oi
        if cm in near_expiries:
            near_oi[key] = near_oi.get(key, 0) + oi

    results: list[dict[str, object]] = []
    for (opt_type, strike), oi_sum in sorted(total_oi.items()):
        if oi_sum >= 200:  # Filter negligible noise strikes to keep SQLite tiny & fast
            results.append(
                {
                    "trade_date": target_date_iso,
                    "option_type": opt_type,
                    "strike": strike,
                    "oi": oi_sum,
                    "near_oi": near_oi.get((opt_type, strike), 0),
                }
            )
    return results


# ---------------------------------------------------------------------------
# 2. TAIFEX 期貨每日行情 (OpenAPI + dlFutDataDown)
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
    """Fetch historical TAIFEX daily futures market report (both 一般 & 盤後) via dlFutDataDown."""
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
            resp.raise_for_status()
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


def fetch_taifex_live_tx_quote(session: requests.Session | None = None) -> dict[str, object]:
    """
    Fetch real-time TX front-month quotes for BOTH Day session (一般 MarketType=0)
    and Night session (盤後 MarketType=1) from TAIFEX official MIS API.
    """
    sess = session or build_session()
    mis_headers = {
        **DEFAULT_HEADERS,
        "Content-Type": "application/json;charset=UTF-8",
        "Referer": "https://mis.taifex.com.tw/futures/",
    }

    def _query_session(market_type: str) -> dict[str, object] | None:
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
            resp.raise_for_status()
            qlist = resp.json().get("RtData", {}).get("QuoteList", [])
            # Pick first real futures contract (skip TXF-S / TXF-P spot row and spread rows)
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

    # Determine which session is most recent based on Taipei clock (night: 15:00~05:00, day: 08:45~14:59)
    now_tw_hour = (datetime.utcnow().hour + 8) % 24
    is_night_hours = now_tw_hour >= 15 or now_tw_hour < 8
    active = None
    active_label = ""
    if is_night_hours and night_q:
        active = night_q
        active_label = "🌙 盤後夜盤即時"
    elif day_q:
        active = day_q
        active_label = "☀️ 一般日盤即時"
    elif night_q:
        active = night_q
        active_label = "🌙 盤後夜盤最新"

    return {
        "ok": active is not None,
        "active_label": active_label,
        "active": active,
        "day": day_q,
        "night": night_q,
        "fetched_at": datetime.now().strftime("%H:%M:%S"),
    }


# ---------------------------------------------------------------------------
# 3. TWSE 現貨指數、成交值、三大法人買賣超、融資餘額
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
# 4. Orchestrated Incremental Sync Engine
# ---------------------------------------------------------------------------

def sync_market_data(
    target_trading_days: int = 60,
    end_dt: date | None = None,
    start_dt: date | None = None,
    force_refresh_recent_days: int = 3,
    db_path: str | Path = DEFAULT_DB_PATH,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, object]:
    """
    Incrementally sync TAIFEX + TWSE official data into SQLite.
    - Automatically skips weekends and market holidays by deriving trading days from official feeds.
    - Only downloads missing dates for daily per-date TWSE endpoints (BFI82U & MI_MARGN).
    """
    init_db(db_path)
    end_date = end_dt or date.today()
    # Look back enough calendar days (~1.65x trading days + buffer for holidays) to guarantee >= target_trading_days
    if start_dt is None:
        lookback_cal_days = max(110, int(target_trading_days * 1.75) + 15)
        start_date = end_date - timedelta(days=lookback_cal_days)
    else:
        start_date = start_dt

    def _log(msg: str) -> None:
        logger.info(msg)
        if progress_cb:
            progress_cb(msg)

    sess = build_session()
    stats: dict[str, object] = {
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "inst_fut_rows": 0,
        "fut_daily_rows": 0,
        "spot_rows": 0,
        "inst_spot_rows": 0,
        "margin_rows": 0,
        "errors": [],
    }

    # --- Step A: Determine incremental start date for TAIFEX batch tables ---
    existing_inst_dates = get_existing_dates("taifex_inst_fut", db_path=db_path)
    existing_fut_dates = get_existing_dates("taifex_fut_daily", db_path=db_path)

    need_full_inst = (
        len([d for d in existing_inst_dates if start_date.isoformat() <= d <= end_date.isoformat()])
        < target_trading_days
    )
    if need_full_inst or not existing_inst_dates:
        inst_fetch_start = start_date
    else:
        max_inst = date.fromisoformat(max(existing_inst_dates))
        inst_fetch_start = max(start_date, max_inst - timedelta(days=force_refresh_recent_days))

    if inst_fetch_start <= end_date:
        _log(f"[TAIFEX] 下載三大法人期貨分商品日報 ({inst_fetch_start} ~ {end_date})...")
        inst_rows = fetch_taifex_inst_fut(inst_fetch_start, end_date, session=sess, sleep_sec=1.0)
        stats["inst_fut_rows"] = upsert_taifex_inst_fut(inst_rows, db_path=db_path)
        _log(f"[TAIFEX] 三大法人期貨寫入 {stats['inst_fut_rows']} 筆")

    # --- Step A2: TAIFEX 三大法人選擇權買賣權日報 (TXO CALL & PUT) ---
    existing_opt_dates = get_existing_dates("taifex_inst_opt", db_path=db_path)
    need_full_opt = (
        len([d for d in existing_opt_dates if start_date.isoformat() <= d <= end_date.isoformat()])
        < target_trading_days
    )
    if need_full_opt or not existing_opt_dates:
        opt_fetch_start = start_date
    else:
        max_opt = date.fromisoformat(max(existing_opt_dates))
        opt_fetch_start = max(start_date, max_opt - timedelta(days=force_refresh_recent_days))

    if opt_fetch_start <= end_date:
        _log(f"[TAIFEX] 下載三大法人選擇權買賣權日報 CALL/PUT ({opt_fetch_start} ~ {end_date})...")
        opt_rows = fetch_taifex_inst_opt(opt_fetch_start, end_date, session=sess, sleep_sec=1.0)
        stats["inst_opt_rows"] = upsert_taifex_inst_opt(opt_rows, db_path=db_path)
        _log(f"[TAIFEX] 三大法人選擇權寫入 {stats['inst_opt_rows']} 筆")

    # --- Step A3: TAIFEX 台指期十大交易人未平倉日報 ---
    existing_lt_dates = get_existing_dates("taifex_large_traders", db_path=db_path)
    need_full_lt = (
        len([d for d in existing_lt_dates if start_date.isoformat() <= d <= end_date.isoformat()])
        < target_trading_days
    )
    if need_full_lt or not existing_lt_dates:
        lt_fetch_start = start_date
    else:
        max_lt = date.fromisoformat(max(existing_lt_dates))
        lt_fetch_start = max(start_date, max_lt - timedelta(days=force_refresh_recent_days))

    if lt_fetch_start <= end_date:
        _log(f"[TAIFEX] 下載台指期十大交易人未平倉日報 ({lt_fetch_start} ~ {end_date})...")
        lt_rows = fetch_taifex_large_traders(lt_fetch_start, end_date, session=sess, sleep_sec=1.0)
        stats["large_traders_rows"] = upsert_taifex_large_traders(lt_rows, db_path=db_path)
        _log(f"[TAIFEX] 十大交易人寫入 {stats['large_traders_rows']} 筆")

    # --- Step B: TAIFEX OpenAPI latest + dlFutDataDown historical/missing ---
    try:
        _log("[TAIFEX] 查詢 OpenAPI 最新期貨每日行情...")
        oa_contracts, oa_daily = fetch_taifex_openapi_latest(session=sess)
        if oa_contracts:
            upsert_taifex_fut_contracts(oa_contracts, db_path=db_path)
        if oa_daily:
            upsert_taifex_fut_daily(oa_daily, db_path=db_path)
    except Exception as exc:  # noqa: BLE001
        stats["errors"].append(f"OpenAPI warning: {exc}")

    existing_fut_dates = get_existing_dates("taifex_fut_daily", db_path=db_path)
    existing_full_dates = get_existing_dates("taifex_fut_daily", where_clause="all_open IS NOT NULL", db_path=db_path)
    need_full_fut = (
        len([d for d in existing_fut_dates if start_date.isoformat() <= d <= end_date.isoformat()])
        < target_trading_days
        or len([d for d in existing_full_dates if start_date.isoformat() <= d <= end_date.isoformat()])
        < target_trading_days
    )
    if need_full_fut or not existing_fut_dates:
        fut_fetch_start = start_date
    else:
        max_fut = date.fromisoformat(max(existing_fut_dates))
        fut_fetch_start = max(start_date, max_fut - timedelta(days=force_refresh_recent_days))

    # Also ensure any dates present in taifex_inst_fut but missing in taifex_fut_daily are covered
    refreshed_inst_dates = get_existing_dates("taifex_inst_fut", db_path=db_path)
    missing_fut_dates = sorted(
        d for d in refreshed_inst_dates if start_date.isoformat() <= d <= end_date.isoformat() and d not in existing_fut_dates
    )
    if missing_fut_dates:
        earliest_missing = date.fromisoformat(missing_fut_dates[0])
        fut_fetch_start = min(fut_fetch_start, earliest_missing)

    if fut_fetch_start <= end_date:
        _log(f"[TAIFEX] 下載期貨每日行情 TX/MTX/TMF ({fut_fetch_start} ~ {end_date})...")
        c_rows, d_rows = fetch_taifex_daily_futures(fut_fetch_start, end_date, session=sess, sleep_sec=1.0)
        upsert_taifex_fut_contracts(c_rows, db_path=db_path)
        stats["fut_daily_rows"] = upsert_taifex_fut_daily(d_rows, db_path=db_path)
        _log(f"[TAIFEX] 期貨日行情寫入 {stats['fut_daily_rows']} 筆")

    # --- Step C: TWSE monthly spot index + trade value ---
    existing_spot_dates = get_existing_dates("twse_spot_daily", db_path=db_path)
    months = _month_starts(start_date, end_date)
    months_to_fetch: list[date] = []
    for m_start in months:
        ym = m_start.strftime("%Y-%m")
        # Always refresh current/end month, and fetch any month missing spot data vs inst_fut
        month_inst_days = {d for d in refreshed_inst_dates if d.startswith(ym)}
        month_spot_days = {d for d in existing_spot_dates if d.startswith(ym)}
        if ym == end_date.strftime("%Y-%m") or not month_spot_days or (month_inst_days - month_spot_days):
            months_to_fetch.append(m_start)

    total_spot_written = 0
    for idx, m_start in enumerate(months_to_fetch):
        _log(f"[TWSE] 下載大盤指數與成交值 ({m_start.strftime('%Y/%m')})...")
        try:
            spot_rows = fetch_twse_spot_month(m_start, session=sess, sleep_sec=0.6)
            total_spot_written += upsert_twse_spot_daily(spot_rows, db_path=db_path)
        except Exception as exc:  # noqa: BLE001
            stats["errors"].append(f"TWSE spot {m_start}: {exc}")
        if idx < len(months_to_fetch) - 1:
            time.sleep(0.8)
    stats["spot_rows"] = total_spot_written

    # --- Step D: Derive verified trading days (auto-skipping weekends & holidays) ---
    trading_days = sorted(
        d
        for d in get_existing_dates("taifex_inst_fut", db_path=db_path)
        if start_date.isoformat() <= d <= end_date.isoformat()
    )

    # --- Step D2: TAIFEX TXO Strike OI Walls for latest trading day (Support/Resistance Walls) ---
    if trading_days:
        latest_td = trading_days[-1]
        existing_wall_dates = get_existing_dates("taifex_opt_oi_walls", db_path=db_path)
        if latest_td not in existing_wall_dates:
            try:
                _log(f"[TAIFEX] 下載選擇權 TXO 各履約價未平倉牆 ({latest_td})...")
                wall_rows = fetch_taifex_txo_oi_walls(latest_td, session=sess)
                stats["opt_oi_walls_rows"] = upsert_taifex_opt_oi_walls(wall_rows, db_path=db_path)
                _log(f"[TAIFEX] 選擇權未平倉牆寫入 {stats['opt_oi_walls_rows']} 個關鍵履約價")
            except Exception as exc:  # noqa: BLE001
                stats["errors"].append(f"TXO OI walls {latest_td}: {exc}")

    # --- Step E: TWSE BFI82U (institutional spot) for missing trading days only ---
    existing_bfi_dates = get_existing_dates("twse_inst_spot", db_path=db_path)
    missing_bfi = [d for d in trading_days if d not in existing_bfi_dates]
    if missing_bfi:
        _log(f"[TWSE] 增量補齊三大法人現貨買賣超 BFI82U，共 {len(missing_bfi)} 個交易日...")
        bfi_written = 0
        for idx, td in enumerate(missing_bfi, 1):
            try:
                rec = fetch_twse_bfi82u_day(td, session=sess)
                if rec:
                    bfi_written += upsert_twse_inst_spot([rec], db_path=db_path)
            except Exception as exc:  # noqa: BLE001
                stats["errors"].append(f"BFI82U {td}: {exc}")
            if idx % 15 == 0 or idx == len(missing_bfi):
                _log(f"[TWSE] BFI82U 進度 {idx}/{len(missing_bfi)}")
            time.sleep(0.55)
        stats["inst_spot_rows"] = bfi_written

    # --- Step F: TWSE MI_MARGN (margin balance) for missing trading days only ---
    existing_margin_dates = get_existing_dates("twse_margin_daily", db_path=db_path)
    missing_margin = [d for d in trading_days if d not in existing_margin_dates]
    if missing_margin:
        _log(f"[TWSE] 增量補齊信用交易融資融券 MI_MARGN，共 {len(missing_margin)} 個交易日...")
        margin_written = 0
        for idx, td in enumerate(missing_margin, 1):
            try:
                rec = fetch_twse_margin_day(td, session=sess)
                if rec:
                    margin_written += upsert_twse_margin_daily([rec], db_path=db_path)
            except Exception as exc:  # noqa: BLE001
                stats["errors"].append(f"MI_MARGN {td}: {exc}")
            if idx % 15 == 0 or idx == len(missing_margin):
                _log(f"[TWSE] MI_MARGN 進度 {idx}/{len(missing_margin)}")
            time.sleep(0.55)
        stats["margin_rows"] = margin_written

    latest_synced = max(trading_days) if trading_days else ""
    set_sync_meta("last_sync", latest_synced, db_path=db_path)
    stats["trading_days_count"] = len(trading_days)
    stats["latest_trade_date"] = latest_synced
    _log(f"[完成] 資料庫同步完成，涵蓋 {len(trading_days)} 個交易日（最新：{latest_synced}）。")
    return stats
