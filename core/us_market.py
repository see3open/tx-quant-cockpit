"""Real-time US Pre/Post-Market & Live Tech Stocks (SOXX, NVDA, AMD, TSM, MU, ANT, AVGO, NQ=F)
+ Global Macro Indicators (including DXY Dollar Index, VIX, 10Y Treasury, USD/TWD)
+ Universal Global Economic Calendar (TradingView + ForexFactory: PCE, CPI, NFP, FOMC, GDP, PMI, PPI, BOJ, TW)
+ Dual-Track Breaking Finance News RSS (Macro Data Track + US/TW Equities Track, strictly newest-first).

100% free, zero API key required.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import quote_plus

import requests

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
}

TV_CALENDAR_URL = "https://economic-calendar.tradingview.com/events"
FF_CALENDAR_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"

TZ_TAIPEI = timezone(timedelta(hours=8))

# Priority LIVE Pre-Market / Intraday / After-Hours US Tech & Semi Leaders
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

# Global Macro, Rates, FX & Risk Sentiment Indicators
GLOBAL_MACRO_SYMBOLS: list[tuple[str, str, str]] = [
    ("^SOX", "費城半導體指數 (^SOX)", "index"),
    ("^IXIC", "那斯達克 (^IXIC)", "index"),
    ("^GSPC", "標普 500 (^GSPC)", "index"),
    ("ES=F", "標普 500 期貨 (ES=F)", "future"),
    ("^VIX", "恐慌指數 (VIX)", "vol"),
    ("^TNX", "10Y 美債殖利率", "rate"),
    ("DX-Y.NYB", "美元指數 (DXY)", "fx"),
    ("TWD=X", "美元/台幣 (USD/TWD)", "fx"),
]

# ---------------------------------------------------------------------------
# Universal Tier-1 / Tier-2 Global Macro Event Classifier (Zero Hardcoded Dates!)
# Covers EVERY recurring market-moving release: PCE, CPI, NFP, FOMC, GDP,
# ISM PMI, PPI, Retail Sales, Durable Goods, Jobless Claims, JOLTs,
# Personal Spending, BOJ/ECB/Fed speeches & rate decisions, TW Export Orders, CN PMI.
# ---------------------------------------------------------------------------
# Each rule: (country, regex_pattern, zh_name, tier, category, impact_rule, high_warn_floor)
# impact_rule:
#   "inflation"    : Actual > Forecast (or > prev when >= high_warn_floor) => hawkish/bearish for tech & TX
#   "claims"       : Actual < Forecast => tight labor (mild hawkish); big jump => recession risk
#   "jobs_hot"     : NFP / Spending => very hot = hawkish pressure, big miss = recession fear, mild beat = soft landing
#   "growth"       : GDP / ISM PMI / Durable Goods / Retail Sales / Exports => Actual > Forecast bullish, < Forecast bearish
#   "central_bank" : FOMC / BOJ / ECB rate decisions & speeches => high volatility watch
MACRO_EVENT_RULES: list[tuple[str, str, str, str, str, str, float | None]] = [
    # --- US Inflation (Tier S) ---
    ("US", r"^Core PCE Price Index YoY$", "美國核心 PCE 物價年增率", "S", "通膨", "inflation", 2.8),
    ("US", r"^Core PCE Price Index MoM$", "美國核心 PCE 物價月增率", "S", "通膨", "inflation", 0.3),
    ("US", r"^PCE Price Index YoY$", "美國整體 PCE 物價年增率", "S", "通膨", "inflation", 3.0),
    ("US", r"^PCE Price Index MoM$", "美國整體 PCE 物價月增率", "A", "通膨", "inflation", 0.3),
    ("US", r"^Core Inflation Rate YoY$", "美國核心 CPI 年增率", "S", "通膨", "inflation", 3.0),
    ("US", r"^Core Inflation Rate MoM$", "美國核心 CPI 月增率", "S", "通膨", "inflation", 0.3),
    ("US", r"^Inflation Rate YoY$", "美國整體 CPI 年增率", "S", "通膨", "inflation", 3.0),
    ("US", r"^Inflation Rate MoM$", "美國整體 CPI 月增率", "A", "通膨", "inflation", 0.3),
    ("US", r"^Core PPI MoM$", "美國核心 PPI 生產者物價月增率", "A", "通膨", "inflation", 0.3),
    ("US", r"^PPI MoM$", "美國 PPI 生產者物價月增率", "A", "通膨", "inflation", 0.3),
    # --- US Central Bank (Tier S) ---
    ("US", r"(Fed Interest Rate Decision|Federal Funds Rate)", "美國聯準會 (FOMC) 利率決議", "S", "央行利率", "central_bank", None),
    ("US", r"(FOMC Minutes|FOMC Press Conference|Fed Chair.*Speak)", "聯準會 FOMC 紀要／主席談話", "S", "央行利率", "central_bank", None),
    # --- US Jobs & Labor (Tier S / A) ---
    ("US", r"^Non Farm Payrolls$", "美國非農就業人口變動 (NFP)", "S", "就業", "jobs_hot", None),
    ("US", r"^Unemployment Rate$", "美國失業率", "S", "就業", "claims", None),
    ("US", r"^ADP Employment Change$", "美國 ADP 小非農就業", "A", "就業", "jobs_hot", None),
    ("US", r"^Initial Jobless Claims$", "美國初領失業金人數", "A", "就業", "claims", None),
    ("US", r"^JOLTs Job Openings$", "美國 JOLTs 職位空缺數", "A", "就業", "jobs_hot", None),
    # --- US Growth, Manufacturing & Consumption (Tier S / A) ---
    ("US", r"^GDP Growth Rate QoQ", "美國 GDP 季增年率", "S", "景氣GDP", "growth", None),
    ("US", r"^ISM Manufacturing PMI$", "美國 ISM 製造業 PMI", "S", "景氣PMI", "growth", None),
    ("US", r"^ISM Services PMI$", "美國 ISM 服務業 PMI", "S", "景氣PMI", "growth", None),
    ("US", r"^Retail Sales MoM$", "美國零售銷售月增率", "S", "消費景氣", "growth", None),
    ("US", r"^Durable Goods Orders MoM$", "美國耐久財訂單月增率", "A", "資本支出", "growth", None),
    ("US", r"^Personal Spending MoM$", "美國個人消費支出月增率", "A", "消費景氣", "jobs_hot", None),
    ("US", r"^Michigan Consumer Sentiment", "美國密西根大學消費者信心", "A", "消費信心", "growth", None),
    # --- Asia & Global Catalysts impacting Taiwan Futures (BOJ / ECB / TW / CN) ---
    ("JP", r"^(Interest Rate|BoJ Interest Rate Decision)$", "日本央行 (BOJ) 利率決議", "S", "央行利率", "central_bank", None),
    ("JP", r"(BOJ Gov.*Speak|Ueda.*Speak)", "日本央行總裁植田和男談話", "A", "央行利率", "central_bank", None),
    ("JP", r"^Inflation Rate YoY$", "日本全國 CPI 年增率", "A", "日本通膨", "inflation", 2.5),
    ("EU", r"^(Interest Rate|ECB Interest Rate Decision)$", "歐洲央行 (ECB) 利率決議", "A", "央行利率", "central_bank", None),
    ("EU", r"^Inflation Rate YoY", "歐元區 CPI 年增率", "A", "歐洲通膨", "inflation", 2.5),
    ("TW", r"^Export Orders YoY$", "台灣外銷訂單年增率", "A", "台灣景氣", "growth", None),
    ("TW", r"^Inflation Rate YoY$", "台灣 CPI 年增率", "A", "台灣通膨", "inflation", 2.5),
    ("TW", r"^(Interest Rate|CBC Interest Rate)", "台灣央行 (CBC) 利率決議", "S", "央行利率", "central_bank", None),
    ("CN", r"^NBS Manufacturing PMI$", "中國官方製造業 PMI", "A", "中國景氣", "growth", None),
    ("CN", r"^GDP Growth Rate YoY$", "中國 GDP 年增率", "A", "中國景氣", "growth", None),
]

COUNTRY_FLAGS: dict[str, str] = {
    "US": "🇺🇸",
    "TW": "🇹🇼",
    "JP": "🇯🇵",
    "EU": "🇪🇺",
    "CN": "🇨🇳",
}

FF_COUNTRY_MAP: dict[str, str] = {
    "USD": "US",
    "JPY": "JP",
    "EUR": "EU",
    "CNY": "CN",
    "TWD": "TW",
}


def _fmt_tw_time(epoch_sec: int | float | None) -> str:
    if not epoch_sec:
        return ""
    return datetime.fromtimestamp(float(epoch_sec), tz=TZ_TAIPEI).strftime("%m/%d %H:%M")


def _fmt_cal_val(val: Any, unit: str | None = None, scale: str | None = None) -> str:
    if val is None or val == "":
        return "—"
    if isinstance(val, str):
        return val.strip()
    try:
        f = float(val)
        txt = f"{f:.2f}".rstrip("0").rstrip(".") if abs(f) < 1000 else f"{f:,.1f}".rstrip("0").rstrip(".")
        suffix = ""
        if scale and str(scale) not in ("None", ""):
            suffix += str(scale)
        if unit and str(unit) not in ("None", ""):
            if str(unit) == "$":
                return f"${txt}{suffix}"
            suffix += str(unit)
        return f"{txt}{suffix}"
    except Exception:  # noqa: BLE001
        return str(val)


def _match_macro_rule(country: str, title: str) -> tuple[str, str, str, str, float | None] | None:
    clean_t = (title or "").strip()
    for ctry, pat, zh_name, tier, cat, rule, floor in MACRO_EVENT_RULES:
        if ctry == country and re.search(pat, clean_t, flags=re.IGNORECASE):
            return zh_name, tier, cat, rule, floor
    return None


def _evaluate_macro_surprise(
    actual: float | None,
    forecast: float | None,
    previous: float | None,
    rule: str,
    zh_name: str,
    tier: str,
    high_floor: float | None,
    unit_str: str,
) -> tuple[str, float, str]:
    """
    Evaluate real-time market impact of a released macro indicator (Actual vs Forecast/Previous).
    Returns: (impact_direction: 'bearish'|'bullish'|'neutral', score_delta, plain_zh_note)
    """
    if actual is None:
        return "neutral", 0.0, "尚未公布實際值，留意公布前後波動"

    weight = 2.4 if tier == "S" else 1.2
    diff_f = (actual - forecast) if forecast is not None else None
    diff_p = (actual - previous) if previous is not None else None

    if rule == "inflation":
        # Hotter than forecast OR elevated & rising vs previous => hawkish / bearish for tech & TX
        if diff_f is not None and diff_f > 0.04:
            return (
                "bearish",
                -weight,
                f"高於預期 ({diff_f:+.2g}{unit_str})，通膨黏著壓抑降息預期，偏空科技股與台指",
            )
        if diff_f is not None and diff_f < -0.04:
            return (
                "bullish",
                +weight,
                f"低於預期 ({diff_f:+.2g}{unit_str})，通膨降溫打開降息空間，利多美股與台指",
            )
        if high_floor is not None and actual >= high_floor and (diff_p is not None and diff_p > 0.04):
            return (
                "bearish",
                -weight * 0.75,
                f"雖符合預期但較前值升溫至 {actual:g}{unit_str}（仍遠高於 2% 目標），維持鷹派利率壓力",
            )
        if high_floor is not None and actual >= high_floor:
            return (
                "bearish",
                -weight * 0.35,
                f"符合預期但絕對值仍高檔 ({actual:g}{unit_str})，聯準會難快速轉鴿",
            )
        return "neutral", 0.0, "大致符合預期，通膨暫無意外驚嚇"

    if rule == "growth":
        if diff_f is not None and diff_f < -0.25:
            return (
                "bearish",
                -weight * 0.85,
                f"低於預期 ({diff_f:+.2g}{unit_str})，需求／景氣動能放緩，不利風險資產",
            )
        if diff_f is not None and diff_f > 0.25:
            return (
                "bullish",
                +weight * 0.7,
                f"優於預期 ({diff_f:+.2g}{unit_str})，基本面景氣具支撐",
            )
        return "neutral", 0.0, "符合市場預期，景氣表現平穩"

    if rule == "claims":
        if diff_f is not None and diff_f < -5.0:
            return (
                "bearish",
                -weight * 0.5,
                f"低於預期（就業依然緊繃），強化聯準會鷹派底氣",
            )
        if diff_f is not None and diff_f > 15.0:
            return (
                "bearish",
                -weight * 0.6,
                f"大幅高於預期，留意就業轉弱引發衰退擔憂",
            )
        if diff_f is not None and diff_f > 3.0:
            return (
                "bullish",
                +weight * 0.4,
                f"溫和高於預期，就業小幅降溫有利緩和升息壓力",
            )
        return "neutral", 0.0, "就業數據平穩符合預期"

    if rule == "jobs_hot":
        if diff_f is not None and diff_f > 0.08:
            return (
                "bearish",
                -weight * 0.55,
                f"高於預期 ({diff_f:+.2g}{unit_str})，消費／就業偏強使利率易高難低",
            )
        if diff_f is not None and diff_f < -0.15:
            return (
                "bearish",
                -weight * 0.65,
                f"明顯低於預期 ({diff_f:+.2g}{unit_str})，留意經濟降溫風險",
            )
        return "neutral", 0.0, "符合市場預期"

    return "neutral", 0.0, "重大央行事件，關注會後聲明與利率路徑指引"


def fetch_economic_calendar(days_back: int = 2, days_ahead: int = 14) -> dict[str, Any]:
    """
    Fetch structured global macro calendar (Actual / Forecast / Previous / Impact / Taipei Time)
    for ALL Tier-S and Tier-A events (PCE, CPI, NFP, FOMC, GDP, ISM PMI, PPI, Retail Sales,
    Durable Goods, Jobless Claims, BOJ, ECB, Taiwan Export Orders/CPI, China PMI).
    """
    now_tw = datetime.now(tz=TZ_TAIPEI)
    now_utc = now_tw.astimezone(timezone.utc)
    start_utc = (now_utc - timedelta(days=days_back)).strftime("%Y-%m-%dT00:00:00.000Z")
    end_utc = (now_utc + timedelta(days=days_ahead)).strftime("%Y-%m-%dT23:59:59.000Z")

    events: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str]] = set()

    # 1. Primary source: TradingView Economic Calendar API (structured Actual / Forecast / Previous)
    try:
        tv_headers = {
            **HEADERS,
            "Origin": "https://www.tradingview.com",
            "Referer": "https://www.tradingview.com/",
        }
        resp = requests.get(
            TV_CALENDAR_URL,
            params={"from": start_utc, "to": end_utc, "countries": "US,TW,JP,EU,CN"},
            headers=tv_headers,
            timeout=12,
        )
        resp.raise_for_status()
        for item in resp.json().get("result", []):
            ctry = str(item.get("country") or "").upper()
            raw_title = str(item.get("title") or "").strip()
            matched = _match_macro_rule(ctry, raw_title)
            if not matched:
                continue

            zh_name, tier, category, rule, high_floor = matched
            dt_str = str(item.get("date") or "")
            if not dt_str:
                continue
            try:
                dt_utc = datetime.fromisoformat(dt_str.replace("Z", "+00:00"))
                dt_tw = dt_utc.astimezone(TZ_TAIPEI)
            except ValueError:
                continue

            dedup_key = (ctry, zh_name, dt_tw.strftime("%Y-%m-%d %H:%M"))
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            actual = item.get("actual")
            forecast = item.get("forecast")
            previous = item.get("previous")
            unit = item.get("unit")
            scale = item.get("scale")

            actual_f = float(actual) if actual is not None else None
            forecast_f = float(forecast) if forecast is not None else None
            previous_f = float(previous) if previous is not None else None
            unit_str = (str(scale or "") if str(scale or "") != "None" else "") + (
                str(unit or "") if str(unit or "") != "None" else ""
            )

            hours_diff = (dt_tw - now_tw).total_seconds() / 3600.0
            if actual_f is not None and -24.0 <= hours_diff <= 1.0:
                status = "recent"
                status_badge = "🔴 剛剛公布"
            elif actual_f is not None and hours_diff < -24.0:
                status = "past"
                status_badge = "📌 昨日公布"
            elif 0.0 <= hours_diff <= 24.0:
                status = "imminent"
                hrs = max(0.1, hours_diff)
                status_badge = f"⏰ {hrs:.1f} 小時後公布" if hrs >= 1.0 else "🚨 即將公布"
            elif hours_diff < 0.0 and actual_f is None:
                # Released time just passed but feed hasn't filled actual yet
                status = "imminent" if hours_diff >= -2.0 else "past"
                status_badge = "⏳ 等待數據更新" if hours_diff >= -2.0 else "📌 已過期"
            else:
                status = "upcoming"
                status_badge = "📅 重磅預告"

            impact_dir, score_delta, plain_impact = _evaluate_macro_surprise(
                actual_f, forecast_f, previous_f, rule, zh_name, tier, high_floor, unit_str
            )

            events.append(
                {
                    "country": ctry,
                    "flag": COUNTRY_FLAGS.get(ctry, "🌐"),
                    "title": raw_title,
                    "zh_name": zh_name,
                    "tier": tier,
                    "category": category,
                    "dt_tw": dt_tw.strftime("%Y-%m-%d %H:%M"),
                    "dt_tw_short": dt_tw.strftime("%m/%d %H:%M"),
                    "dt_iso": dt_tw.strftime("%Y-%m-%d %H:%M:%S"),
                    "hours_from_now": round(hours_diff, 2),
                    "status": status,
                    "status_badge": status_badge,
                    "actual": actual_f,
                    "forecast": forecast_f,
                    "previous": previous_f,
                    "actual_str": _fmt_cal_val(actual, unit, scale),
                    "forecast_str": _fmt_cal_val(forecast, unit, scale),
                    "previous_str": _fmt_cal_val(previous, unit, scale),
                    "impact_dir": impact_dir,
                    "score_delta": round(score_delta, 2),
                    "plain_impact": plain_impact,
                    "source": "TradingView",
                }
            )
    except Exception:  # noqa: BLE001
        pass

    # 2. Supplementary source: ForexFactory public JSON (catches Central Bank Speeches like BOJ Ueda / Fed Powell!)
    try:
        resp_ff = requests.get(FF_CALENDAR_URL, headers=HEADERS, timeout=10)
        if resp_ff.status_code == 200:
            for item in resp_ff.json():
                if str(item.get("impact") or "") not in ("High", "Medium"):
                    continue
                ctry = FF_COUNTRY_MAP.get(str(item.get("country") or "").upper(), "")
                if not ctry:
                    continue
                raw_title = str(item.get("title") or "").strip()
                matched = _match_macro_rule(ctry, raw_title)
                if not matched:
                    continue
                zh_name, tier, category, rule, _ = matched
                dt_str = str(item.get("date") or "")
                if not dt_str:
                    continue
                try:
                    dt_tw = datetime.fromisoformat(dt_str).astimezone(TZ_TAIPEI)
                except ValueError:
                    continue
                dedup_key = (ctry, zh_name, dt_tw.strftime("%Y-%m-%d %H:%M"))
                # Also skip if TradingView already has same zh_name on same date
                if dedup_key in seen_keys or any(
                    e["zh_name"] == zh_name and e["dt_tw"][:10] == dt_tw.strftime("%Y-%m-%d") for e in events
                ):
                    continue
                seen_keys.add(dedup_key)

                hours_diff = (dt_tw - now_tw).total_seconds() / 3600.0
                if hours_diff < -24.0:
                    continue
                status = "imminent" if 0.0 <= hours_diff <= 24.0 else ("recent" if hours_diff < 0 else "upcoming")
                status_badge = (
                    f"⏰ {max(0.5, hours_diff):.1f} 小時後"
                    if status == "imminent"
                    else ("📌 近期事件" if status == "recent" else "📅 重磅預告")
                )
                events.append(
                    {
                        "country": ctry,
                        "flag": COUNTRY_FLAGS.get(ctry, "🌐"),
                        "title": raw_title,
                        "zh_name": zh_name,
                        "tier": tier,
                        "category": category,
                        "dt_tw": dt_tw.strftime("%Y-%m-%d %H:%M"),
                        "dt_tw_short": dt_tw.strftime("%m/%d %H:%M"),
                        "dt_iso": dt_tw.strftime("%Y-%m-%d %H:%M:%S"),
                        "hours_from_now": round(hours_diff, 2),
                        "status": status,
                        "status_badge": status_badge,
                        "actual": None,
                        "forecast": None,
                        "previous": None,
                        "actual_str": _fmt_cal_val(item.get("actual")),
                        "forecast_str": _fmt_cal_val(item.get("forecast")),
                        "previous_str": _fmt_cal_val(item.get("previous")),
                        "impact_dir": "neutral",
                        "score_delta": 0.0,
                        "plain_impact": "央行重要談話／政策訊號，留意匯率與日圓／美債波動",
                        "source": "ForexFactory",
                    }
                )
    except Exception:  # noqa: BLE001
        pass

    events.sort(key=lambda e: e["dt_tw"])

    recent_released = [e for e in events if e["status"] == "recent"]
    imminent_24h = [e for e in events if e["status"] == "imminent"]
    upcoming_14d = [e for e in events if e["status"] == "upcoming"]
    past_48h = [e for e in events if e["status"] == "past"]

    # Sort recent_released by tier (S first) then newest first
    recent_released.sort(key=lambda e: (0 if e["tier"] == "S" else 1, -e["hours_from_now"]))

    # Aggregate quantitative macro surprise score (-6.0 ~ +6.0) from last 24h releases
    raw_score = sum(float(e["score_delta"]) for e in recent_released)
    impact_score = round(max(-6.0, min(6.0, raw_score)), 1)

    latest_release_ts = max((e["dt_iso"] for e in recent_released), default="")

    # Build crisp plain-language headline alert for Cockpit Tab 1 & AI
    headline_parts: list[str] = []
    if recent_released:
        top_rel = recent_released[:4]
        rel_strs = [f"{e['zh_name']} {e['actual_str']}（預期 {e['forecast_str']}）" for e in top_rel]
        tone = (
            "偏空／鷹派壓力升溫"
            if impact_score <= -1.5
            else ("偏多／鴿派利多支撐" if impact_score >= 1.5 else "多空交錯／中性消化")
        )
        headline_parts.append(f"🔴 剛公布重磅數據（{tone}）：" + " ｜ ".join(rel_strs))
    if imminent_24h:
        top_imm = imminent_24h[:2]
        imm_strs = [f"{e['dt_tw_short']} {e['flag']}{e['zh_name']}" for e in top_imm]
        headline_parts.append("⏰ 24H 內重磅警戒（慎防劇烈震盪）：" + "、".join(imm_strs))
    if not headline_parts and upcoming_14d:
        nxt = upcoming_14d[0]
        headline_parts.append(f"📅 下一個全球重磅數據：{nxt['dt_tw_short']} {nxt['flag']}{nxt['zh_name']}（前值 {nxt['previous_str']}）")

    headline_alert = " ∥ ".join(headline_parts) if headline_parts else "📅 未來 24 小時暫無 S 級美國重磅數據公布"

    return {
        "ok": len(events) > 0,
        "fetched_at": now_tw.strftime("%Y-%m-%d %H:%M:%S"),
        "recent_released": recent_released,
        "imminent_24h": imminent_24h,
        "upcoming_14d": upcoming_14d[:12],
        "past_48h": past_48h[-4:],
        "impact_score": impact_score,
        "latest_release_ts": latest_release_ts,
        "headline_alert": headline_alert,
    }


def _fetch_live_extended_quote(sym: str, label: str, kind: str) -> dict[str, Any]:
    """
    Fetch real-time Yahoo Finance v8 quote WITH pre-market & after-hours bars (`includePrePost=true`).
    Detects session state (`盤前 LIVE` / `盤中 LIVE` / `盤後 LIVE` / `24H 期指 LIVE` / `收盤`)
    and separates:
      - `reg_change_pct`: Regular session % change vs previous regular close
      - `ext_change_pct`: Extended-hours (pre/post) % change vs regular session close
      - `total_change_pct`: Cumulative % change from previous regular close to live extended price
      - `effective_change_pct`: True Taiwan-market-impact % change:
          * Pre-Market (`🌅 盤前 LIVE`): `ext_change_pct` (Taiwan already priced yesterday's US close)
          * After-Hours / Intraday / 24H Futures / Closed: `total_change_pct` (Taiwan must price full US session + after-hours!)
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

        session_label = "📌 收盤"
        is_extended = False
        ref_px = prev_close_f
        reg_chg_pct = 0.0
        ext_chg_pct = 0.0
        total_chg_pct = 0.0
        eff_chg_pct = 0.0

        if kind == "future":
            session_label = "⚡ 24H 期指 LIVE"
            live_px = last_px if valid_bars else (reg_price_f or 0.0)
            ref_px = prev_close_f or reg_price_f
            total_chg_pct = ((live_px - ref_px) / ref_px * 100.0) if (live_px and ref_px) else 0.0
            reg_chg_pct = total_chg_pct
            ext_chg_pct = 0.0
            eff_chg_pct = total_chg_pct
        else:
            pre_s, pre_e = pre_p.get("start", 0), pre_p.get("end", 0)
            reg_s, reg_e = reg_p.get("start", 0), reg_p.get("end", 0)
            post_s, post_e = post_p.get("start", 0), post_p.get("end", 0)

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
                ext_chg_pct = ((live_px - ref_px) / ref_px * 100.0) if (live_px and ref_px) else 0.0
                total_chg_pct = ext_chg_pct
                eff_chg_pct = ext_chg_pct
            elif post_s and post_e and post_s <= last_ts <= post_e and (reg_time is None or last_ts >= reg_e):
                session_label = "🌃 盤後 LIVE"
                is_extended = True
                live_px = last_px
                ref_px = prev_close_f or reg_price_f
                ext_chg_pct = (
                    ((live_px - reg_price_f) / reg_price_f * 100.0)
                    if (live_px and reg_price_f)
                    else 0.0
                )
                total_chg_pct = (
                    ((live_px - prev_close_f) / prev_close_f * 100.0)
                    if (live_px and prev_close_f)
                    else ext_chg_pct
                )
                eff_chg_pct = total_chg_pct
            elif reg_s and reg_e and reg_s <= last_ts <= reg_e:
                session_label = "🔥 盤中 LIVE"
                live_px = reg_price_f if reg_price_f is not None else last_px
                ref_px = prev_close_f or live_px
                ext_chg_pct = 0.0
                total_chg_pct = ((live_px - ref_px) / ref_px * 100.0) if (live_px and ref_px) else 0.0
                reg_chg_pct = total_chg_pct
                eff_chg_pct = total_chg_pct
            else:
                if reg_time and last_ts > reg_time + 60 and reg_price_f is not None:
                    # Distinguish post-market vs pre-market even on early-close/holiday sessions
                    is_post_fallback = bool(reg_e and last_ts >= reg_e)
                    if is_post_fallback:
                        session_label = "🌃 盤後 LIVE"
                        is_extended = True
                        live_px = last_px
                        ref_px = prev_close_f or reg_price_f
                        ext_chg_pct = ((live_px - reg_price_f) / reg_price_f * 100.0) if reg_price_f else 0.0
                        total_chg_pct = (
                            ((live_px - prev_close_f) / prev_close_f * 100.0)
                            if (live_px and prev_close_f)
                            else ext_chg_pct
                        )
                        eff_chg_pct = total_chg_pct
                    else:
                        session_label = "🌅 盤前 LIVE"
                        is_extended = True
                        live_px = last_px
                        ref_px = reg_price_f
                        ext_chg_pct = ((live_px - ref_px) / ref_px * 100.0) if (live_px and ref_px) else 0.0
                        total_chg_pct = ext_chg_pct
                        eff_chg_pct = ext_chg_pct
                else:
                    session_label = "📌 收盤"
                    live_px = reg_price_f if reg_price_f is not None else last_px
                    ref_px = prev_close_f or live_px
                    ext_chg_pct = 0.0
                    total_chg_pct = ((live_px - ref_px) / ref_px * 100.0) if (live_px and ref_px) else 0.0
                    reg_chg_pct = total_chg_pct
                    eff_chg_pct = total_chg_pct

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
            "change_pct": round(float(eff_chg_pct), 2),
            "reg_change_pct": round(float(reg_chg_pct), 2),
            "ext_change_pct": round(float(ext_chg_pct), 2),
            "total_change_pct": round(float(total_chg_pct), 2),
            "effective_change_pct": round(float(eff_chg_pct), 2),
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
            "ext_change_pct": None,
            "total_change_pct": None,
            "effective_change_pct": None,
            "as_of": "",
            "ok": False,
            "error": str(exc),
        }


def _fetch_macro_daily_quote(sym: str, label: str, kind: str) -> dict[str, Any]:
    """Fetch 5-day daily quote for indices, VIX, 10Y Treasury, DXY, and USD/TWD."""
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
            prev_close = (
                valid_pairs[-2][1]
                if abs(float(price) - float(valid_pairs[-1][1])) / max(1.0, abs(float(price))) < 0.0005
                else valid_pairs[-1][1]
            )
        elif len(valid_pairs) == 1 and price is None:
            price = valid_pairs[0][1]

        price_f = float(price) if price is not None else None
        prev_f = float(prev_close) if prev_close is not None else None
        chg = (price_f - prev_f) if (price_f is not None and prev_f is not None) else None
        chg_pct = ((chg / prev_f) * 100.0) if (chg is not None and prev_f) else None
        market_ts = meta.get("regularMarketTime")

        # Phase 7: For bond yields (e.g. ^TNX), compute 1D & 5D bps pulses directly from existing 5d bars
        chg_bps = None
        chg_5d_bps = None
        if kind == "rate" and price_f is not None:
            if prev_f is not None:
                chg_bps = round((price_f - prev_f) * 100.0, 1)
            first_valid_close = float(valid_pairs[0][1]) if valid_pairs else prev_f
            if first_valid_close is not None:
                chg_5d_bps = round((price_f - first_valid_close) * 100.0, 1)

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
            "chg_bps": chg_bps,
            "chg_5d_bps": chg_5d_bps,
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
            "chg_bps": None,
            "chg_5d_bps": None,
            "as_of": "",
            "ok": False,
            "error": str(exc),
        }


def fetch_finance_news_rss(
    query: str = "美股 OR 台積電ADR OR 費半 OR NVDA OR 台指期 OR 聯準會",
    limit: int = 8,
    tag: str = "市場",
) -> list[dict[str, Any]]:
    """Fetch recent Traditional Chinese market news via Google News RSS, sorted strictly newest-first."""
    q_recent = query if "when:" in query else f"({query}) when:2d"
    url = (
        f"https://news.google.com/rss/search?"
        f"q={quote_plus(q_recent)}&hl=zh-TW&gl=TW&ceid=TW:zh-Hant"
    )
    items: list[dict[str, Any]] = []
    try:
        resp = requests.get(url, headers=HEADERS, timeout=12)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
        for node in root.findall(".//item")[: limit * 3]:
            title = (node.findtext("title") or "").strip()
            link = (node.findtext("link") or "").strip()
            pub_date = (node.findtext("pubDate") or "").strip()
            source = (node.findtext("source") or "").strip()
            if not (title and link):
                continue
            ts = 0.0
            pub_tw = pub_date
            try:
                dt_obj = parsedate_to_datetime(pub_date)
                ts = dt_obj.timestamp()
                pub_tw = dt_obj.astimezone(TZ_TAIPEI).strftime("%m/%d %H:%M")
            except Exception:  # noqa: BLE001
                pass
            items.append(
                {
                    "title": title,
                    "url": link,
                    "pub_date": pub_tw,
                    "ts": ts,
                    "source": source,
                    "tag": tag,
                }
            )
    except Exception:  # noqa: BLE001
        pass

    items.sort(key=lambda x: x["ts"], reverse=True)
    return items[:limit]


def fetch_live_macro_bundle(news_query: str | None = None) -> dict[str, Any]:
    """Fetch LIVE US pre/post-market tech stocks, global macro indices, Economic Calendar, and Dual-Track RSS in parallel."""
    eq_q = news_query or "美股 OR 台積電ADR OR 費半 OR NVDA OR 台指期 OR 外資"
    macro_q = "PCE OR CPI OR 非農 OR FOMC OR 聯準會 OR 升息 OR 降息 OR GDP OR 失業金 OR PMI OR 通膨"

    with ThreadPoolExecutor(max_workers=16) as pool:
        f_tech = [pool.submit(_fetch_live_extended_quote, sym, lbl, k) for sym, lbl, k in LIVE_US_TECH_SYMBOLS]
        f_macro = [pool.submit(_fetch_macro_daily_quote, sym, lbl, k) for sym, lbl, k in GLOBAL_MACRO_SYMBOLS]
        f_cal = pool.submit(fetch_economic_calendar, 2, 21)
        f_news_macro = pool.submit(fetch_finance_news_rss, macro_q, 7, "總經數據")
        f_news_eq = pool.submit(fetch_finance_news_rss, eq_q, 6, "美台股")

        tech_quotes = [f.result() for f in f_tech]
        macro_quotes = [f.result() for f in f_macro]
        calendar = f_cal.result()
        news_macro = f_news_macro.result()
        news_eq = f_news_eq.result()

    # Merge dual-track news strictly newest-first, deduplicating by title prefix
    merged_news: list[dict[str, Any]] = []
    seen_titles: set[str] = set()
    for n in sorted(news_macro + news_eq, key=lambda x: x.get("ts", 0.0), reverse=True):
        key = n["title"][:24]
        if key not in seen_titles:
            seen_titles.add(key)
            merged_news.append(n)

    # Compute live US tech/semi sentiment using `effective_change_pct` across SOXX/NVDA/AMD/TSM/MU/ANT/AVGO
    core_stocks = [
        t
        for t in tech_quotes
        if t.get("ok")
        and t["kind"] in ("etf", "stock")
        and (t.get("effective_change_pct") is not None or t.get("change_pct") is not None)
    ]
    avg_tech_pct = (
        round(
            sum(float(t.get("effective_change_pct") if t.get("effective_change_pct") is not None else t["change_pct"]) for t in core_stocks)
            / len(core_stocks),
            2,
        )
        if core_stocks
        else 0.0
    )
    any_ext = any(t.get("is_extended") for t in core_stocks)
    active_sessions = [t["session_label"] for t in core_stocks if t.get("session_label")]
    dominant_session = active_sessions[0] if active_sessions else "📌 收盤"

    if avg_tech_pct <= -2.5:
        sentiment = f"🚨 美股半導體／AI 重挫（7 檔均值 {avg_tech_pct:+.2f}%），嚴防台指大幅向下跳空！"
    elif avg_tech_pct <= -1.0:
        sentiment = f"📉 美股科技股偏弱（7 檔均值 {avg_tech_pct:+.2f}%），不利台指多方表現"
    elif avg_tech_pct >= 2.5:
        sentiment = f"🚀 美股半導體／AI 強勢大漲（7 檔均值 {avg_tech_pct:+.2f}%），強力助攻台指偏多！"
    elif avg_tech_pct >= 1.0:
        sentiment = f"📈 美股科技股偏強（7 檔均值 {avg_tech_pct:+.2f}%），有利台指反彈或開高"
    else:
        sentiment = f"🟡 美股半導體／AI 溫和震盪（7 檔均值 {avg_tech_pct:+.2f}%）"

    # Phase 7: 10Y Treasury Yield (^TNX) bps Rate Pulse Alarm × VIX Cross-Check (independent macro alert)
    macro_by_sym = {q["symbol"]: q for q in macro_quotes if q.get("ok")}
    tnx_q = macro_by_sym.get("^TNX")
    vix_q = macro_by_sym.get("^VIX")
    if tnx_q and tnx_q.get("price") is not None:
        tnx_px = float(tnx_q["price"])
        chg_bps = float(tnx_q.get("chg_bps") or 0.0)
        chg_5d_bps = float(tnx_q.get("chg_5d_bps") or 0.0)
        vix_px = float(vix_q["price"]) if (vix_q and vix_q.get("price") is not None) else 0.0
        vix_chg_pct = float(vix_q["change_pct"]) if (vix_q and vix_q.get("change_pct") is not None) else 0.0

        if chg_bps >= 8.0 or chg_5d_bps >= 20.0:
            rp_level = "danger"
            rp_badge = "🚨 利率脈衝急升"
            rp_msg = (
                f"🚨 10Y 美債利率脈衝急升（單日 {chg_bps:+.1f} bps / 5日 {chg_5d_bps:+.1f} bps，水位 {tnx_px:.2f}%），"
                "壓抑科技股估值與外資買盤！"
            )
        elif chg_bps <= -8.0 and (vix_chg_pct >= 5.0 or vix_px >= 22.0):
            rp_level = "warning"
            rp_badge = "⚠️ 股債避險分化"
            rp_msg = (
                f"⚠️ 股債避險分化：10Y 美債急跌（{chg_bps:+.1f} bps）但 VIX 同步走高（{vix_px:.1f}），"
                "屬避險資金逃難，切勿誤當降息利多！"
            )
        elif chg_bps <= -8.0:
            rp_level = "bullish"
            rp_badge = "🟢 殖利率急回喘息"
            rp_msg = f"🟢 10Y 美債殖利率回落（{chg_bps:+.1f} bps）且 VIX 平穩，利於科技股估值喘息反彈。"
        elif tnx_px >= 4.8:
            rp_level = "neutral"
            rp_badge = "🟡 美債高檔震盪"
            rp_msg = (
                f"🟡 10Y 美債高檔震盪（{tnx_px:.2f}%，日 {chg_bps:+.1f} bps / 5日 {chg_5d_bps:+.1f} bps），"
                "估值天花板偏緊但暫無單日急殺脈衝。"
            )
        else:
            rp_level = "neutral"
            rp_badge = "🟢 美債利率平穩"
            rp_msg = f"🟢 10Y 美債平穩（{tnx_px:.2f}%，日 {chg_bps:+.1f} bps），利率壓力可控。"

        rate_pulse = {
            "available": True,
            "level": rp_level,
            "badge": rp_badge,
            "message": rp_msg,
            "tnx_price": round(tnx_px, 2),
            "chg_bps": round(chg_bps, 1),
            "chg_5d_bps": round(chg_5d_bps, 1),
            "vix_price": round(vix_px, 2) if vix_px else None,
            "vix_change_pct": round(vix_chg_pct, 2) if (vix_q and vix_q.get("change_pct") is not None) else None,
            "as_of": str(tnx_q.get("as_of") or ""),
        }
    else:
        rate_pulse = {
            "available": False,
            "level": "neutral",
            "badge": "—",
            "message": "10Y 美債殖利率報價暫未載入",
            "tnx_price": None,
            "chg_bps": None,
            "chg_5d_bps": None,
            "vix_price": None,
            "vix_change_pct": None,
            "as_of": "",
        }

    return {
        "fetched_at": datetime.now(tz=TZ_TAIPEI).strftime("%Y-%m-%d %H:%M:%S"),
        "tech_quotes": tech_quotes,
        "macro_quotes": macro_quotes,
        "quotes": tech_quotes + macro_quotes,
        "tech_avg_pct": avg_tech_pct,
        "tech_is_extended": any_ext,
        "tech_session_label": dominant_session,
        "tech_sentiment": sentiment,
        "rate_pulse": rate_pulse,
        "calendar": calendar,
        "news_macro": news_macro,
        "news": merged_news[:12],
    }


def format_macro_bundle_text(bundle: dict[str, Any]) -> str:
    """Format Economic Calendar, LIVE US Tech Stocks, Global Macro, and Breaking News for Gemini."""
    lines: list[str] = []

    # 1. Global Macro Economic Calendar (TOP PRIORITY for PCE / CPI / NFP / FOMC / GDP / PMI!)
    cal = bundle.get("calendar") or {}
    if cal.get("ok"):
        lines.append(f"【★ 全球重磅總經數據日曆（抓取 {cal.get('fetched_at', '')}｜{cal.get('headline_alert', '')}）】")
        if cal.get("recent_released"):
            lines.append("  [🔴 過去 24 小時剛公布之重磅實際數據（必須逐項解讀對 Fed 利率與台指的衝擊）]：")
            for e in cal["recent_released"]:
                lines.append(
                    f"    - [{e['dt_tw_short']} 台北] {e['flag']} {e['zh_name']}（{e['tier']}級/{e['category']}）："
                    f"實際 {e['actual_str']} ｜ 市場預期 {e['forecast_str']} ｜ 前值 {e['previous_str']} → {e['plain_impact']}"
                )
        if cal.get("imminent_24h"):
            lines.append("  [⏰ 未來 24 小時內即將公布之重磅事件（慎防數據前後雙巴劇烈震盪）]：")
            for e in cal["imminent_24h"]:
                lines.append(
                    f"    - [{e['dt_tw_short']} 台北 / {e['status_badge']}] {e['flag']} {e['zh_name']}（{e['tier']}級）："
                    f"預期 {e['forecast_str']} ｜ 前值 {e['previous_str']}"
                )
        if cal.get("upcoming_14d"):
            lines.append("  [📅 未來 3 週全球重磅總經排程預告]：")
            for e in cal["upcoming_14d"][:10]:
                lines.append(
                    f"    - [{e['dt_tw_short']} 台北] {e['flag']} {e['zh_name']}（{e['tier']}級）：預期 {e['forecast_str']} ｜ 前值 {e['previous_str']}"
                )
        lines.append("")

    # 2. LIVE US Tech & Semi Leaders
    lines.append(
        f"【LIVE 美股盤前／盤中關鍵科技股（抓取時間 {bundle.get('fetched_at', '')}｜{bundle.get('tech_sentiment', '')}）】"
    )
    for q in bundle.get("tech_quotes", []):
        if q.get("ok"):
            eff = float(q.get("effective_change_pct") if q.get("effective_change_pct") is not None else (q.get("change_pct") or 0.0))
            if q.get("session_label") == "🌃 盤後 LIVE":
                reg_c = float(q.get("reg_change_pct") or 0.0)
                ext_c = float(q.get("ext_change_pct") or 0.0)
                detail = f"累計 {eff:+.2f}%（正規盤 {reg_c:+.2f}% ｜ 盤後 {ext_c:+.2f}%）"
            elif q.get("is_extended") and q.get("reg_price") is not None:
                detail = f"盤前 {eff:+.2f}%（對照正規收盤 {q['reg_price']:,.2f}）"
            else:
                detail = f"即時 {eff:+.2f}%"
            lines.append(f"  - [{q['session_label']}] {q['label']}：{q['price']:,.2f}（{detail}）｜更新 {q['as_of']}")

    # 3. Global Macro Indices, Yields & FX (+ Phase 7 10Y bps Rate Pulse × VIX Cross-Check)
    lines.append("\n【全球總經大盤、美債殖利率與匯率指標】")
    for q in bundle.get("macro_quotes", []):
        if q.get("ok"):
            if q["kind"] == "rate" and q.get("chg_bps") is not None:
                b1 = float(q["chg_bps"])
                b5 = float(q.get("chg_5d_bps") or 0.0)
                lines.append(
                    f"  - {q['label']}：{q['price']:,.2f}%（單日 {b1:+.1f} bps / 近 5 日 {b5:+.1f} bps，更新 {q['as_of']}）"
                )
            else:
                unit = "%" if q["kind"] == "rate" else ""
                lines.append(f"  - {q['label']}：{q['price']:,.2f}{unit}（{q['change_pct']:+.2f}%，更新 {q['as_of']}）")

    rp = bundle.get("rate_pulse") or {}
    if rp.get("available"):
        lines.append(f"【★ 10Y 美債利率脈衝 × VIX 交叉警報 ({str(rp.get('level', 'neutral')).upper()})】：{rp.get('message', '')}")

    # 4. Dual-Track Breaking News (newest first!)
    news = bundle.get("news", [])
    if news:
        lines.append("\n【最新總經與美台股即時財經快訊（依台北時間由新到舊排序）】")
        for idx, n in enumerate(news, 1):
            tag = n.get("tag") or "快訊"
            lines.append(f"  {idx}. [{n['pub_date']}｜{tag}] {n['title']}")
    return "\n".join(lines)
