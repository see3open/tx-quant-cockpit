"""Core quantitative analytics engine for TX Quant Cockpit."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

# 2026/12 TAIFEX official margin parameters (editable in UI)
DEFAULT_MARGIN_SPECS: dict[str, dict[str, float]] = {
    "TX": {
        "name": "臺股期貨 (大台 TX)",
        "multiplier": 200.0,
        "initial_margin": 701_000.0,
        "maintenance_margin": 538_000.0,
    },
    "MTX": {
        "name": "小型臺指 (小台 MTX)",
        "multiplier": 50.0,
        "initial_margin": 175_250.0,
        "maintenance_margin": 134_500.0,
    },
    "TMF": {
        "name": "微型臺指 (微台 TMF)",
        "multiplier": 10.0,
        "initial_margin": 35_050.0,
        "maintenance_margin": 26_900.0,
    },
}

DEFAULT_STRESS_DROPS: tuple[int, ...] = (800, 1500, 2400, 3500)


# ---------------------------------------------------------------------------
# 1. 外資台指期持倉成本線（核心移動加權成本演算法）
# ---------------------------------------------------------------------------

def calc_foreign_cost(
    df: pd.DataFrame,
    price_col: str = "close",
    multiplier: int = 200,
) -> pd.DataFrame:
    """
    df 需依日期由舊到新排序，包含欄位：
    - date: 交易日期
    - net_oi: 外資當日未平倉淨口數（空單為負，例如 -93429）
    - close: 台指期當日收盤價（亦用於每日未實現損益與緩衝點數計算）
    - <price_col>: 成本更新價格（版本 A 傳 "close"，版本 B 傳 "vwap_price"）
    """
    avg_cost = 0.0
    prev_oi = 0
    realized_pnl = 0.0
    records: list[dict[str, Any]] = []

    for row in df.itertuples():
        curr_oi = int(row.net_oi)
        px = float(getattr(row, price_col))
        close_px = float(row.close)
        delta = curr_oi - prev_oi

        if prev_oi == 0:
            avg_cost = px if curr_oi != 0 else 0.0
        elif (prev_oi > 0 and curr_oi > 0) or (prev_oi < 0 and curr_oi < 0):
            # 方向不變：判斷是「同向加碼」還是「減碼回補」
            if abs(curr_oi) > abs(prev_oi):
                # 同向加碼 -> 重新加權平均成本
                avg_cost = (abs(prev_oi) * avg_cost + abs(delta) * px) / abs(curr_oi)
            elif abs(curr_oi) < abs(prev_oi):
                # 減碼回補 -> 成本不變，認列已實現損益
                closed_qty = abs(prev_oi) - abs(curr_oi)
                direction = 1 if prev_oi > 0 else -1
                realized_pnl += direction * (px - avg_cost) * closed_qty * multiplier
        else:
            # 多空翻轉：舊部位全數平倉認列損益，新部位以當日價重置成本
            direction = 1 if prev_oi > 0 else -1
            realized_pnl += direction * (px - avg_cost) * abs(prev_oi) * multiplier
            avg_cost = px if curr_oi != 0 else 0.0

        # 未實現損益：多單 (現價-成本)，空單 (成本-現價)
        unrealized_pnl = (close_px - avg_cost) * curr_oi * multiplier
        prev_oi = curr_oi

        buffer_pts = (
            (avg_cost - close_px)
            if curr_oi < 0
            else ((close_px - avg_cost) if curr_oi > 0 else 0.0)
        )

        records.append(
            {
                "date": row.date,
                "net_oi": curr_oi,
                "avg_cost": round(avg_cost, 2),
                "buffer_pts": round(buffer_pts, 2),
                "unrealized_billion": round(unrealized_pnl / 1e8, 2),
                "realized_billion": round(realized_pnl / 1e8, 2),
            }
        )

    return pd.DataFrame(records)


def calc_foreign_cost_dual(
    inst_fut_df: pd.DataFrame,
    fut_daily_df: pd.DataFrame,
    multiplier: int = 200,
    cost_start_date: str | None = None,
) -> pd.DataFrame:
    """
    Compute both Version A (Close-weighted) and Version B (TAIFEX real VWAP-weighted)
    foreign institutional TX holding cost curves.
    If cost_start_date is provided (YYYY-MM-DD), moving weighted cost accumulation starts
    from that trading date (useful for comparing 60-day vs current-contract cycle cost).
    """
    if inst_fut_df.empty or fut_daily_df.empty:
        return pd.DataFrame()

    tx_foreign = inst_fut_df[
        (inst_fut_df["product_code"] == "TX") & (inst_fut_df["investor_code"] == "foreign")
    ].copy()
    tx_quotes = fut_daily_df[fut_daily_df["contract"] == "TX"].copy()

    if tx_foreign.empty or tx_quotes.empty:
        return pd.DataFrame()

    merged = (
        pd.merge(tx_foreign, tx_quotes, on="trade_date", how="inner")
        .sort_values("trade_date", ascending=True)
        .reset_index(drop=True)
    )
    if merged.empty:
        return pd.DataFrame()

    # Pre-compute true 1-day and 3-day net OI changes on full history before any cost-window slicing
    merged["net_oi_change"] = (merged["net_oi"] - merged["net_oi"].shift(1).fillna(merged["net_oi"])).astype(int)
    merged["foreign_oi_3d_chg"] = merged["net_oi"] - merged["net_oi"].shift(3)

    if cost_start_date:
        sliced = merged[merged["trade_date"] >= cost_start_date].reset_index(drop=True)
        if not sliced.empty:
            merged = sliced

    merged["date"] = merged["trade_date"]
    merged["close"] = merged["front_close"].astype(float)

    # Real TAIFEX VWAP = 交易契約金額(千元) * 1000 / (交易口數 * 乘數)
    long_vol = merged["long_trade_vol"].astype(float)
    short_vol = merged["short_trade_vol"].astype(float)
    long_val = merged["long_trade_val"].astype(float)
    short_val = merged["short_trade_val"].astype(float)

    merged["long_vwap"] = np.where(
        long_vol > 0, (long_val * 1000.0) / (long_vol * multiplier), merged["close"]
    )
    merged["short_vwap"] = np.where(
        short_vol > 0, (short_val * 1000.0) / (short_vol * multiplier), merged["close"]
    )
    tot_vol = long_vol + short_vol
    merged["combined_vwap"] = np.where(
        tot_vol > 0, ((long_val + short_val) * 1000.0) / (tot_vol * multiplier), merged["close"]
    )

    # Select directional VWAP for each day's net position change:
    # Net buy / initial long -> long_vwap; net sell / initial short -> short_vwap
    prev_oi_series = merged["net_oi"].shift(1).fillna(0)
    delta_oi = merged["net_oi"] - prev_oi_series

    vwap_prices: list[float] = []
    for idx, r in merged.iterrows():
        d = delta_oi.iloc[idx]
        if idx == 0:
            px = r["long_vwap"] if r["net_oi"] > 0 else (r["short_vwap"] if r["net_oi"] < 0 else r["combined_vwap"])
        elif d > 0:
            px = r["long_vwap"]
        elif d < 0:
            px = r["short_vwap"]
        else:
            px = r["combined_vwap"]
        vwap_prices.append(round(float(px), 2))
    merged["vwap_price"] = vwap_prices

    # Version A: Close-weighted cost
    res_a = calc_foreign_cost(
        merged[["date", "net_oi", "close"]],
        price_col="close",
        multiplier=multiplier,
    ).rename(
        columns={
            "avg_cost": "avg_cost_close",
            "buffer_pts": "buffer_pts_close",
            "unrealized_billion": "unrealized_billion_close",
            "realized_billion": "realized_billion_close",
        }
    )

    # Version B: Real TAIFEX VWAP-weighted cost
    res_b = calc_foreign_cost(
        merged[["date", "net_oi", "close", "vwap_price"]],
        price_col="vwap_price",
        multiplier=multiplier,
    ).rename(
        columns={
            "avg_cost": "avg_cost_vwap",
            "buffer_pts": "buffer_pts_vwap",
            "unrealized_billion": "unrealized_billion_vwap",
            "realized_billion": "realized_billion_vwap",
        }
    )

    for col, fallback in (
        ("night_open", "front_open"),
        ("night_high", "front_high"),
        ("night_low", "front_low"),
        ("night_close", "front_close"),
        ("all_open", "front_open"),
        ("all_high", "front_high"),
        ("all_low", "front_low"),
        ("all_close", "front_close"),
    ):
        if col not in merged.columns:
            merged[col] = merged[fallback]
        elif col.startswith("all_"):
            merged[col] = merged[col].fillna(merged[fallback])

    if "night_volume" not in merged.columns:
        merged["night_volume"] = 0
    if "all_volume" not in merged.columns:
        merged["all_volume"] = merged["front_volume"]
    else:
        merged["all_volume"] = merged["all_volume"].fillna(merged["front_volume"]).astype(int)

    out = merged[
        [
            "trade_date",
            "front_month",
            "front_open",
            "front_high",
            "front_low",
            "front_close",
            "front_settle",
            "front_volume",
            "front_oi",
            "night_open",
            "night_high",
            "night_low",
            "night_close",
            "night_volume",
            "all_open",
            "all_high",
            "all_low",
            "all_close",
            "all_volume",
            "next_month",
            "next_close",
            "next_settle",
            "next_volume",
            "next_oi",
            "total_volume",
            "total_oi",
            "long_trade_vol",
            "short_trade_vol",
            "long_oi",
            "short_oi",
            "net_oi",
            "net_oi_change",
            "foreign_oi_3d_chg",
            "long_vwap",
            "short_vwap",
            "combined_vwap",
            "vwap_price",
        ]
    ].copy()
    out["all_range_pts"] = (out["all_high"] - out["all_low"]).round(1)
    out["night_range_pts"] = (out["night_high"] - out["night_low"]).round(1)

    out["long_vwap"] = out["long_vwap"].round(2)
    out["short_vwap"] = out["short_vwap"].round(2)
    out["combined_vwap"] = out["combined_vwap"].round(2)

    out = pd.merge(
        out,
        res_a[["date", "avg_cost_close", "buffer_pts_close", "unrealized_billion_close", "realized_billion_close"]],
        left_on="trade_date",
        right_on="date",
        how="left",
    ).drop(columns=["date"])

    out = pd.merge(
        out,
        res_b[["date", "avg_cost_vwap", "buffer_pts_vwap", "unrealized_billion_vwap", "realized_billion_vwap"]],
        left_on="trade_date",
        right_on="date",
        how="left",
    ).drop(columns=["date"])

    return out


# ---------------------------------------------------------------------------
# 2. 小台 (MTX) & 微台 (TMF) 散戶多空比
# ---------------------------------------------------------------------------

def calc_retail_long_short_ratio(
    inst_fut_df: pd.DataFrame,
    fut_daily_df: pd.DataFrame,
    product_code: str,
) -> pd.DataFrame:
    """
    Calculate retail net open interest and retail long/short ratio (%):
      散戶未平倉淨口數 = -(外資 + 投信 + 自營商 的未平倉淨口數)
      散戶多空比(%) = 散戶未平倉淨口數 / 該商品全市場總未平倉量 * 100
    """
    if inst_fut_df.empty or fut_daily_df.empty:
        return pd.DataFrame()

    prod_inst = inst_fut_df[inst_fut_df["product_code"] == product_code]
    prod_daily = fut_daily_df[fut_daily_df["contract"] == product_code]
    if prod_inst.empty or prod_daily.empty:
        return pd.DataFrame()

    piv = (
        prod_inst.pivot_table(
            index="trade_date",
            columns="investor_code",
            values="net_oi",
            aggfunc="sum",
            fill_value=0,
        )
        .reset_index()
    )
    for col in ("foreign", "trust", "dealer"):
        if col not in piv.columns:
            piv[col] = 0

    piv["inst_net_oi"] = piv["foreign"] + piv["trust"] + piv["dealer"]
    piv["retail_net_oi"] = -piv["inst_net_oi"]

    merged = (
        pd.merge(
            piv,
            prod_daily[["trade_date", "front_close", "total_oi", "total_volume"]],
            on="trade_date",
            how="inner",
        )
        .sort_values("trade_date", ascending=True)
        .reset_index(drop=True)
    )

    merged["retail_ratio_pct"] = np.where(
        merged["total_oi"] > 0,
        (merged["retail_net_oi"] / merged["total_oi"]) * 100.0,
        np.nan,
    ).round(2)

    prefix = product_code.lower()
    return merged.rename(
        columns={
            "foreign": f"{prefix}_foreign_net_oi",
            "trust": f"{prefix}_trust_net_oi",
            "dealer": f"{prefix}_dealer_net_oi",
            "inst_net_oi": f"{prefix}_inst_net_oi",
            "retail_net_oi": f"{prefix}_retail_net_oi",
            "total_oi": f"{prefix}_total_oi",
            "total_volume": f"{prefix}_total_volume",
            "front_close": f"{prefix}_front_close",
            "retail_ratio_pct": f"{prefix}_retail_ratio_pct",
        }
    )


# ---------------------------------------------------------------------------
# 3. 左側抄底安全評分（0 ~ 100 分）
# ---------------------------------------------------------------------------

def _score_bias_20d(bias_pct: float | None) -> tuple[float, str]:
    """Factor 1 (0~30 pts): TAIEX negative bias vs 20MA."""
    if bias_pct is None or np.isnan(bias_pct):
        return 10.0, "月線資料尚在累積（給予中性基準分）"
    if bias_pct <= -8.0:
        return 30.0, f"大盤跌離月線 {bias_pct:+.2f}%（白話：跌得非常深，隨時容易出現超跌反彈・滿分）"
    if bias_pct < 0.0:
        pts = 5.0 + (-bias_pct / 8.0) * 25.0
        return round(pts, 1), f"大盤低於月線 {bias_pct:+.2f}%（白話：短線跌深，開始有超跌緩衝空間）"
    if bias_pct <= 5.0:
        pts = max(0.0, 5.0 - bias_pct)
        return round(pts, 1), f"大盤高於月線 {bias_pct:+.2f}%（白話：位階不低，不算撿便宜超跌區）"
    return 0.0, f"大盤高於月線 {bias_pct:+.2f}%（白話：短線漲多過熱，追高風險大）"


def _score_margin_5d(margin_5d_pct: float | None) -> tuple[float, str]:
    """Factor 2 (0~25 pts): 5-day margin balance flush magnitude."""
    if margin_5d_pct is None or np.isnan(margin_5d_pct):
        return 8.0, "融資近 5 日資料不足（中性基準）"
    if margin_5d_pct <= -6.0:
        return 25.0, f"近 5 日融資大減 {margin_5d_pct:+.2f}%（白話：借錢買股的散戶已大幅斷頭出場，籌碼極乾淨・滿分）"
    if margin_5d_pct < 0.0:
        pts = 5.0 + (-margin_5d_pct / 6.0) * 20.0
        return round(pts, 1), f"近 5 日融資減少 {margin_5d_pct:+.2f}%（白話：散戶槓桿正在慢慢瘦身，籌碼逐步沉澱）"
    if margin_5d_pct <= 3.0:
        pts = max(0.0, 5.0 * (1.0 - margin_5d_pct / 3.0))
        return round(pts, 1), f"近 5 日融資反增 {margin_5d_pct:+.2f}%（白話：散戶還在借錢硬扛進場，還沒洗乾淨）"
    return 0.0, f"近 5 日融資急增 {margin_5d_pct:+.2f}%（白話：槓桿籌碼過重，小心連鎖斷頭賣壓）"


def _score_tmf_retail(tmf_ratio_pct: float | None) -> tuple[float, str]:
    """Factor 3 (0~25 pts): TMF retail L/S ratio (>40% penalty, <0% bonus)."""
    if tmf_ratio_pct is None or np.isnan(tmf_ratio_pct):
        return 12.0, "微台散戶多空比資料不足（中性基準）"
    if tmf_ratio_pct > 40.0:
        pts = max(0.0, 5.0 - (tmf_ratio_pct - 40.0) * 0.5)
        return round(pts, 1), f"微台散戶多空比 {tmf_ratio_pct:+.2f}% > +40%（白話：散戶瘋狂逢低接刀做多，容易再殺一段・扣分）"
    if tmf_ratio_pct > 20.0:
        pts = 5.0 + ((40.0 - tmf_ratio_pct) / 20.0) * 7.0
        return round(pts, 1), f"微台散戶多空比 {tmf_ratio_pct:+.2f}%（白話：散戶仍偏多搶反彈，籌碼偏凌亂）"
    if tmf_ratio_pct >= 0.0:
        pts = 12.0 + ((20.0 - tmf_ratio_pct) / 20.0) * 6.0
        return round(pts, 1), f"微台散戶多空比 {tmf_ratio_pct:+.2f}%（白話：散戶熱度降溫，脫離危險接刀區）"
    pts = min(25.0, 18.0 + (-tmf_ratio_pct / 20.0) * 7.0)
    return round(pts, 1), f"微台散戶多空比 {tmf_ratio_pct:+.2f}% < 0%（白話：散戶嚇到翻空停損，反指標亮綠燈・加分）"


def _score_foreign_3d(foreign_oi_3d_chg: float | None) -> tuple[float, str]:
    """Factor 4 (0~20 pts): 3-day change in foreign TX net OI (positive = covering shorts)."""
    if foreign_oi_3d_chg is None or np.isnan(foreign_oi_3d_chg):
        return 10.0, "外資近 3 日淨單變化不足（中性基準）"
    if foreign_oi_3d_chg >= 10_000:
        return 20.0, f"外資近 3 日回補 {foreign_oi_3d_chg:+,.0f} 口（白話：外資大舉撤退空單，下跌壓力明顯減輕・滿分）"
    if foreign_oi_3d_chg > 0:
        pts = 10.0 + (foreign_oi_3d_chg / 10_000.0) * 10.0
        return round(pts, 1), f"外資近 3 日回補 {foreign_oi_3d_chg:+,.0f} 口（白話：外資開始小幅收斂空單，空方力道緩和）"
    if foreign_oi_3d_chg > -10_000:
        pts = max(0.0, 10.0 + (foreign_oi_3d_chg / 10_000.0) * 10.0)
        return round(pts, 1), f"外資近 3 日續加空 {foreign_oi_3d_chg:+,.0f} 口（白話：外資還在補空單壓盤，尚未認輸）"
    return 0.0, f"外資近 3 日猛加空 {foreign_oi_3d_chg:+,.0f} 口（白話：外資火力全開壓盤，切勿硬接）"


def classify_safety_score(score: float) -> tuple[str, str]:
    """Map 0~100 dip safety score to label and theme color."""
    if score >= 75:
        return "左側高勝率佈局區", "#00D4AA"
    if score >= 55:
        return "可分批試單觀察區", "#38BDF8"
    if score >= 35:
        return "謹慎觀望・等待清洗", "#F59E0B"
    return "高風險・切勿盲目接刀", "#FF4D6D"


def evaluate_dip_safety_row(
    bias_pct: float | None,
    margin_5d_pct: float | None,
    tmf_ratio_pct: float | None,
    foreign_oi_3d_chg: float | None,
) -> dict[str, Any]:
    """Compute 0~100 left-side dip safety score and structured 4-factor breakdown."""
    s_bias, desc_bias = _score_bias_20d(bias_pct)
    s_margin, desc_margin = _score_margin_5d(margin_5d_pct)
    s_retail, desc_retail = _score_tmf_retail(tmf_ratio_pct)
    s_foreign, desc_foreign = _score_foreign_3d(foreign_oi_3d_chg)

    total = round(float(np.clip(s_bias + s_margin + s_retail + s_foreign, 0.0, 100.0)), 1)
    label, color = classify_safety_score(total)

    return {
        "score_total": total,
        "signal_label": label,
        "signal_color": color,
        "score_bias": s_bias,
        "score_margin": s_margin,
        "score_retail": s_retail,
        "score_foreign": s_foreign,
        "breakdown": [
            {
                "factor": "大盤 20MA 負乖離率",
                "raw_value": f"{bias_pct:+.2f}%" if bias_pct is not None and not np.isnan(bias_pct) else "N/A",
                "score": s_bias,
                "max_score": 30,
                "note": desc_bias,
            },
            {
                "factor": "融資餘額近 5 日清洗幅度",
                "raw_value": f"{margin_5d_pct:+.2f}%" if margin_5d_pct is not None and not np.isnan(margin_5d_pct) else "N/A",
                "score": s_margin,
                "max_score": 25,
                "note": desc_margin,
            },
            {
                "factor": "微台 (TMF) 散戶多空比",
                "raw_value": f"{tmf_ratio_pct:+.2f}%" if tmf_ratio_pct is not None and not np.isnan(tmf_ratio_pct) else "N/A",
                "score": s_retail,
                "max_score": 25,
                "note": desc_retail,
            },
            {
                "factor": "外資淨空單近 3 日回補",
                "raw_value": (
                    f"{foreign_oi_3d_chg:+,.0f} 口"
                    if foreign_oi_3d_chg is not None and not np.isnan(foreign_oi_3d_chg)
                    else "N/A"
                ),
                "score": s_foreign,
                "max_score": 20,
                "note": desc_foreign,
            },
        ],
    }


# ---------------------------------------------------------------------------
# 4. 金字塔分批建倉與爆倉壓力測試計算機
# ---------------------------------------------------------------------------

def _normalize_direction(direction: Any) -> int:
    s = str(direction).strip().upper()
    if s in ("多", "做多", "LONG", "BUY", "L", "1", "+1"):
        return 1
    if s in ("空", "做空", "SHORT", "SELL", "S", "-1"):
        return -1
    raise ValueError(f"Unsupported direction: {direction}")


def calc_pyramid_risk(
    account_capital: float,
    orders: Sequence[Mapping[str, Any]],
    margin_specs: Mapping[str, Mapping[str, float]] | None = None,
    reference_price: float | None = None,
    stress_drops: Sequence[int] = DEFAULT_STRESS_DROPS,
) -> dict[str, Any]:
    """
    Calculate pyramid entry weighted average, notional exposure, leverage,
    after-hours margin call point (Equity < Maintenance Margin),
    intraday forced liquidation point (Risk Ratio < 25%), and stress test table.
    """
    specs = margin_specs or DEFAULT_MARGIN_SPECS
    valid_legs: list[dict[str, Any]] = []

    for leg in orders:
        qty = int(round(float(leg.get("qty", 0) or 0)))
        price = float(leg.get("price", 0) or 0)
        if qty <= 0 or price <= 0:
            continue
        contract = str(leg.get("contract", "TMF")).strip().upper()
        if contract not in specs:
            raise ValueError(f"Unknown contract: {contract}")
        sign = _normalize_direction(leg.get("direction", "多"))
        spec = specs[contract]
        mult = float(spec["multiplier"])
        init_m = float(spec["initial_margin"])
        maint_m = float(spec["maintenance_margin"])
        valid_legs.append(
            {
                "contract": contract,
                "price": price,
                "qty": qty,
                "sign": sign,
                "direction_label": "多" if sign > 0 else "空",
                "multiplier": mult,
                "initial_margin": init_m * qty,
                "maintenance_margin": maint_m * qty,
                "notional": price * qty * mult,
                "exposure_per_pt": sign * qty * mult,
                "gross_per_pt": qty * mult,
            }
        )

    if not valid_legs:
        return {"valid": False, "error": "請至少輸入一筆有效的掛單（點位 > 0 且口數 > 0）。"}

    total_qty = sum(x["qty"] for x in valid_legs)
    net_exposure_per_pt = sum(x["exposure_per_pt"] for x in valid_legs)
    gross_exposure_per_pt = sum(x["gross_per_pt"] for x in valid_legs)
    total_notional = sum(x["notional"] for x in valid_legs)
    total_initial_margin = sum(x["initial_margin"] for x in valid_legs)
    total_maintenance_margin = sum(x["maintenance_margin"] for x in valid_legs)

    weighted_signed_sum = sum(x["price"] * x["exposure_per_pt"] for x in valid_legs)
    weighted_gross_sum = sum(x["price"] * x["gross_per_pt"] for x in valid_legs)

    if net_exposure_per_pt != 0:
        avg_entry_price = weighted_signed_sum / net_exposure_per_pt
    else:
        avg_entry_price = weighted_gross_sum / gross_exposure_per_pt

    actual_leverage = (total_notional / account_capital) if account_capital > 0 else float("inf")

    # Margin call: E(P) = E0 + net_exposure * (P - avg_entry) = total_maintenance_margin
    # Liquidation: E(P) = 0.25 * total_initial_margin
    if net_exposure_per_pt != 0:
        margin_call_price = avg_entry_price - (account_capital - total_maintenance_margin) / net_exposure_per_pt
        liquidation_price = avg_entry_price - (account_capital - 0.25 * total_initial_margin) / net_exposure_per_pt
        pts_to_margin_call = abs(avg_entry_price - margin_call_price)
        pts_to_liquidation = abs(avg_entry_price - liquidation_price)
    else:
        margin_call_price = None
        liquidation_price = None
        pts_to_margin_call = None
        pts_to_liquidation = None

    initial_risk_ratio_pct = (
        (account_capital / total_initial_margin) * 100.0 if total_initial_margin > 0 else float("inf")
    )
    can_open_all = account_capital >= total_initial_margin

    ref_px = float(reference_price) if reference_price is not None else float(avg_entry_price)
    pnl_at_ref = sum(x["exposure_per_pt"] * (ref_px - x["price"]) for x in valid_legs)
    equity_at_ref = account_capital + pnl_at_ref
    risk_ratio_at_ref = (
        (equity_at_ref / total_initial_margin) * 100.0 if total_initial_margin > 0 else float("inf")
    )

    def _risk_badge(equity: float, risk_pct: float) -> tuple[str, str]:
        if risk_pct < 25.0:
            return "🔴 盤中強制砍倉 (<25%)", "#FF4D6D"
        if equity < total_maintenance_margin:
            return "🟠 盤後保證金追繳", "#FB923C"
        if risk_pct < 100.0:
            return "🟡 低於原始保證金警戒", "#FACC15"
        return "🟢 安全", "#00D4AA"

    # Direction-aware adverse stress test:
    # Long position -> simulate gap-down (-800/-1500/-2400/-3500)
    # Short position -> simulate adverse gap-up squeeze (+800/+1500/+2400/+3500)
    adverse_sign = -1.0 if net_exposure_per_pt >= 0 else 1.0
    stress_rows: list[dict[str, Any]] = []
    for move_pts in stress_drops:
        signed_move = adverse_sign * float(move_pts)
        sim_price = avg_entry_price + signed_move
        pnl = sum(x["exposure_per_pt"] * (sim_price - x["price"]) for x in valid_legs)
        equity = account_capital + pnl
        risk_pct = (equity / total_initial_margin) * 100.0 if total_initial_margin > 0 else float("inf")
        status_label, status_color = _risk_badge(equity, risk_pct)
        margin_deficit = max(0.0, total_initial_margin - equity) if equity < total_maintenance_margin else 0.0
        move_str = f"{signed_move:+,.0f}"
        stress_rows.append(
            {
                "跳空衝擊(點)": move_str,
                "模擬指數點位": round(sim_price, 1),
                "試算損益(元)": round(pnl, 0),
                "試算權益數(元)": round(equity, 0),
                "風險指標(%)": round(risk_pct, 2),
                "需補繳金額(元)": round(margin_deficit, 0),
                "風控燈號": status_label,
                "_color": status_color,
            }
        )

    net_direction = "淨多單" if net_exposure_per_pt > 0 else ("淨空單" if net_exposure_per_pt < 0 else "完全鎖倉")

    return {
        "valid": True,
        "legs": valid_legs,
        "total_qty": total_qty,
        "net_direction": net_direction,
        "net_exposure_per_pt": round(net_exposure_per_pt, 2),
        "avg_entry_price": round(avg_entry_price, 2),
        "total_notional": round(total_notional, 0),
        "actual_leverage": round(actual_leverage, 2),
        "total_initial_margin": round(total_initial_margin, 0),
        "total_maintenance_margin": round(total_maintenance_margin, 0),
        "can_open_all": can_open_all,
        "initial_risk_ratio_pct": round(initial_risk_ratio_pct, 2),
        "margin_call_price": round(margin_call_price, 1) if margin_call_price is not None else None,
        "liquidation_price": round(liquidation_price, 1) if liquidation_price is not None else None,
        "pts_to_margin_call": round(pts_to_margin_call, 1) if pts_to_margin_call is not None else None,
        "pts_to_liquidation": round(pts_to_liquidation, 1) if pts_to_liquidation is not None else None,
        "reference_price": round(ref_px, 2),
        "pnl_at_ref": round(pnl_at_ref, 0),
        "equity_at_ref": round(equity_at_ref, 0),
        "risk_ratio_at_ref": round(risk_ratio_at_ref, 2),
        "stress_df": pd.DataFrame(stress_rows),
    }


# ---------------------------------------------------------------------------
# 5. Master Cockpit Dataset Assembler
# ---------------------------------------------------------------------------

def build_master_cockpit_frame(
    dataset: Mapping[str, pd.DataFrame],
    cost_start_date: str | None = None,
) -> pd.DataFrame:
    """
    Combine TAIFEX institutional futures, TX/MTX/TMF daily quotes, TWSE TAIEX spot,
    TWSE institutional spot, TWSE margin balances, foreign dual cost lines,
    retail long/short ratios, and left-side dip safety score into a single daily DataFrame.
    """
    inst_fut = dataset.get("inst_fut", pd.DataFrame())
    fut_daily = dataset.get("fut_daily", pd.DataFrame())
    spot_daily = dataset.get("spot_daily", pd.DataFrame())
    inst_spot = dataset.get("inst_spot", pd.DataFrame())
    margin_daily = dataset.get("margin_daily", pd.DataFrame())

    tx_dual = calc_foreign_cost_dual(inst_fut, fut_daily, multiplier=200, cost_start_date=cost_start_date)
    if tx_dual.empty:
        return pd.DataFrame()

    master = tx_dual.copy()

    # Join MTX and TMF retail ratios
    mtx_df = calc_retail_long_short_ratio(inst_fut, fut_daily, "MTX")
    if not mtx_df.empty:
        master = pd.merge(master, mtx_df, on="trade_date", how="left")

    tmf_df = calc_retail_long_short_ratio(inst_fut, fut_daily, "TMF")
    if not tmf_df.empty:
        master = pd.merge(master, tmf_df, on="trade_date", how="left")

    # Join TWSE TAIEX spot + 20MA + bias
    if not spot_daily.empty:
        spot = spot_daily.sort_values("trade_date", ascending=True).copy()
        spot["taiex_ma20"] = spot["close"].rolling(window=20, min_periods=5).mean()
        spot["taiex_bias_20d_pct"] = ((spot["close"] - spot["taiex_ma20"]) / spot["taiex_ma20"] * 100.0).round(2)
        spot["trade_value_billion"] = (spot["trade_value"] / 1e8).round(2)
        spot = spot.rename(
            columns={
                "open": "taiex_open",
                "high": "taiex_high",
                "low": "taiex_low",
                "close": "taiex_close",
                "change_pts": "taiex_change_pts",
            }
        )
        master = pd.merge(
            master,
            spot[
                [
                    "trade_date",
                    "taiex_open",
                    "taiex_high",
                    "taiex_low",
                    "taiex_close",
                    "taiex_change_pts",
                    "trade_value_billion",
                    "taiex_ma20",
                    "taiex_bias_20d_pct",
                ]
            ],
            on="trade_date",
            how="left",
        )
    else:
        for col in ("taiex_close", "taiex_ma20", "taiex_bias_20d_pct", "trade_value_billion"):
            master[col] = np.nan

    # Positive/Negative Basis (期現貨正逆價差 = TX近月收盤價 - 加權指數收盤價)
    master["basis_pts"] = (master["front_close"] - master["taiex_close"]).round(2)

    # Join TWSE institutional spot (億元)
    if not inst_spot.empty:
        isp = inst_spot.copy()
        isp["spot_foreign_net_b"] = (isp["foreign_net"] / 1e8).round(2)
        isp["spot_trust_net_b"] = (isp["trust_net"] / 1e8).round(2)
        isp["spot_dealer_net_b"] = (isp["dealer_net"] / 1e8).round(2)
        isp["spot_total_net_b"] = (isp["total_net"] / 1e8).round(2)
        master = pd.merge(
            master,
            isp[["trade_date", "spot_foreign_net_b", "spot_trust_net_b", "spot_dealer_net_b", "spot_total_net_b"]],
            on="trade_date",
            how="left",
        )

    # Join TWSE margin balance (融資餘額億元 & 近 5 日清洗幅度)
    # Note: TWSE MI_MARGN publishes around 20:30~21:15 CST each evening.
    # Keep raw values for exact daily charts, AND forward-fill onto pending latest day with clear as_of date
    # so Dip Safety Score & KPIs NEVER display "N/A / 資料不足" between 15:40 and 21:15!
    if not margin_daily.empty:
        mg = margin_daily.sort_values("trade_date", ascending=True).copy()
        mg["margin_as_of_date"] = mg["trade_date"]
        mg["margin_balance_billion_raw"] = (mg["margin_balance_k"] / 1e5).round(2)
        mg["margin_change_billion_raw"] = (mg["margin_change_k"] / 1e5).round(2)
        mg["margin_balance_billion"] = mg["margin_balance_billion_raw"]
        mg["margin_change_billion"] = mg["margin_change_billion_raw"]
        mg["margin_5d_chg_pct"] = (
            (mg["margin_balance_k"] - mg["margin_balance_k"].shift(5))
            / mg["margin_balance_k"].shift(5)
            * 100.0
        ).round(2)
        mg["margin_5d_chg_billion"] = (
            (mg["margin_balance_k"] - mg["margin_balance_k"].shift(5)) / 1e5
        ).round(2)
        master = pd.merge(
            master,
            mg[
                [
                    "trade_date",
                    "margin_as_of_date",
                    "margin_balance_billion_raw",
                    "margin_change_billion_raw",
                    "margin_balance_billion",
                    "margin_change_billion",
                    "margin_5d_chg_pct",
                    "margin_5d_chg_billion",
                    "short_balance_units",
                ]
            ],
            on="trade_date",
            how="left",
        )
        master["margin_is_pending"] = master["margin_balance_billion_raw"].isna()
        for fcol in (
            "margin_as_of_date",
            "margin_balance_billion",
            "margin_change_billion",
            "margin_5d_chg_pct",
            "margin_5d_chg_billion",
        ):
            master[fcol] = master[fcol].ffill()
    else:
        master["margin_is_pending"] = True
        master["margin_as_of_date"] = None
        for col in (
            "margin_balance_billion_raw",
            "margin_change_billion_raw",
            "margin_balance_billion",
            "margin_change_billion",
            "margin_5d_chg_pct",
            "margin_5d_chg_billion",
        ):
            master[col] = np.nan

    # Ensure chronological sort (foreign_oi_3d_chg already computed on full history in calc_foreign_cost_dual)
    master = master.sort_values("trade_date", ascending=True).reset_index(drop=True)
    if "foreign_oi_3d_chg" not in master.columns:
        master["foreign_oi_3d_chg"] = master["net_oi"] - master["net_oi"].shift(3)

    # Compute daily Dip Safety Score (0~100)
    scores_total: list[float] = []
    scores_label: list[str] = []
    for r in master.itertuples():
        ev = evaluate_dip_safety_row(
            bias_pct=getattr(r, "taiex_bias_20d_pct", np.nan),
            margin_5d_pct=getattr(r, "margin_5d_chg_pct", np.nan),
            tmf_ratio_pct=getattr(r, "tmf_retail_ratio_pct", np.nan),
            foreign_oi_3d_chg=getattr(r, "foreign_oi_3d_chg", np.nan),
        )
        scores_total.append(ev["score_total"])
        scores_label.append(ev["signal_label"])

    master["dip_safety_score"] = scores_total
    master["dip_safety_label"] = scores_label

    return master
