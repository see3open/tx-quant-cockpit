"""Core quantitative analytics engine for TX Quant Cockpit.

Includes:
1. Foreign TX dual holding cost lines (Close-weighted vs TAIFEX real VWAP).
2. MTX & TMF retail long/short counter-indicators.
3. Foreign TXO Options CALL & PUT dual-axis (Contracts vs Value) divergence analytics.
4. Top-10 Large Traders (Specific vs Non-Specific Institutional) near/far month tracking.
5. Left-side dip safety score (0~100) + Unified Long vs Short Market Stance Engine (-100 ~ +100).
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd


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
            if abs(curr_oi) > abs(prev_oi):
                avg_cost = (abs(prev_oi) * avg_cost + abs(delta) * px) / abs(curr_oi)
            elif abs(curr_oi) < abs(prev_oi):
                closed_qty = abs(prev_oi) - abs(curr_oi)
                direction = 1 if prev_oi > 0 else -1
                realized_pnl += direction * (px - avg_cost) * closed_qty * multiplier
        else:
            direction = 1 if prev_oi > 0 else -1
            realized_pnl += direction * (px - avg_cost) * abs(prev_oi) * multiplier
            avg_cost = px if curr_oi != 0 else 0.0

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
    foreign institutional TX holding cost curves, preserving TX Full (night+day) OHLCV.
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

    # Pre-compute true 1-day, 3-day, and 5-day net OI changes on FULL history (never truncated!)
    merged["net_oi_change"] = (merged["net_oi"] - merged["net_oi"].shift(1).fillna(merged["net_oi"])).astype(int)
    merged["foreign_oi_3d_chg"] = merged["net_oi"] - merged["net_oi"].shift(3)
    merged["foreign_oi_5d_chg"] = merged["net_oi"] - merged["net_oi"].shift(5)

    merged["date"] = merged["trade_date"]
    merged["close"] = merged["front_close"].astype(float)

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

    # Non-truncating cost window: keep ALL trading days in `merged`, only anchor cumulative cost from `cost_start_date`
    if cost_start_date:
        cost_df = merged[merged["trade_date"] >= cost_start_date].copy().reset_index(drop=True)
        if cost_df.empty:
            cost_df = merged.copy().reset_index(drop=True)
    else:
        cost_df = merged.copy().reset_index(drop=True)

    prev_oi_series = cost_df["net_oi"].shift(1).fillna(0)
    delta_oi = cost_df["net_oi"] - prev_oi_series

    vwap_prices: list[float] = []
    for idx, r in cost_df.iterrows():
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
    cost_df["vwap_price"] = vwap_prices

    res_a = calc_foreign_cost(
        cost_df[["date", "net_oi", "close"]],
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

    res_b = calc_foreign_cost(
        cost_df[["date", "net_oi", "close", "vwap_price"]],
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

    merged = pd.merge(merged, cost_df[["trade_date", "vwap_price"]], on="trade_date", how="left")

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
            "foreign_oi_5d_chg",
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
# 3. 外資選擇權買賣權（CALL / PUT 口數 × 金額背離分析）
# ---------------------------------------------------------------------------

def calc_foreign_options_metrics(inst_opt_df: pd.DataFrame) -> pd.DataFrame:
    """
    Analyze Foreign Institutional TXO CALL & PUT contracts AND contract values (億元).
    Specifically detects the classic institutional divergence:
      - PUT Net OI < 0 (looks like Short Put / SP bullish floor)
      - YET PUT Net OI Value flips > 0 (buying expensive ATM Puts while selling cheap OTM Puts)
      - AND/OR single-day surge in Put Buy OI (大買賣權避險) -> Support loosening warning!
    """
    if inst_opt_df.empty:
        return pd.DataFrame()

    fopt = inst_opt_df[inst_opt_df["investor_code"] == "foreign"].copy()
    if fopt.empty:
        return pd.DataFrame()

    calls = (
        fopt[fopt["option_type"] == "CALL"]
        .sort_values("trade_date")
        .reset_index(drop=True)
    )
    puts = (
        fopt[fopt["option_type"] == "PUT"]
        .sort_values("trade_date")
        .reset_index(drop=True)
    )

    def _prep(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
        out = pd.DataFrame({"trade_date": df["trade_date"]})
        out[f"{prefix}_buy_oi"] = df["buy_oi"].astype(int)
        out[f"{prefix}_sell_oi"] = df["sell_oi"].astype(int)
        out[f"{prefix}_net_oi"] = df["net_oi"].astype(int)
        out[f"{prefix}_net_oi_chg"] = df["net_oi"].diff().fillna(0).astype(int)
        out[f"{prefix}_buy_oi_chg"] = df["buy_oi"].diff().fillna(0).astype(int)
        out[f"{prefix}_sell_oi_chg"] = df["sell_oi"].diff().fillna(0).astype(int)
        # TAIFEX net_oi_val is in 千元 -> divide by 1e5 to convert to 億元
        out[f"{prefix}_buy_val_b"] = (df["buy_oi_val"] / 1e5).round(2)
        out[f"{prefix}_sell_val_b"] = (df["sell_oi_val"] / 1e5).round(2)
        out[f"{prefix}_net_val_b"] = (df["net_oi_val"] / 1e5).round(2)
        out[f"{prefix}_net_val_chg_b"] = out[f"{prefix}_net_val_b"].diff().fillna(0.0).round(2)
        out[f"{prefix}_net_trade_vol"] = df["net_trade_vol"].astype(int)
        out[f"{prefix}_net_trade_val_b"] = (df["net_trade_val"] / 1e5).round(2)
        return out

    c_df = _prep(calls, "call") if not calls.empty else pd.DataFrame(columns=["trade_date"])
    p_df = _prep(puts, "put") if not puts.empty else pd.DataFrame(columns=["trade_date"])

    opt = pd.merge(c_df, p_df, on="trade_date", how="outer").sort_values("trade_date").reset_index(drop=True)
    if opt.empty:
        return opt

    # Consecutive net Short Put (SP) streak days (put_net_oi < 0)
    sp_streaks: list[int] = []
    streak = 0
    for v in opt.get("put_net_oi", pd.Series(dtype=float)):
        if pd.notna(v) and v < 0:
            streak += 1
        else:
            streak = 0
        sp_streaks.append(streak)
    opt["put_sp_streak"] = sp_streaks

    # Divergence & hedge flags (Phase 7: filter weekly/monthly expiry dual-sided wipeout)
    opt["put_sp_val_flip"] = (opt["put_net_oi"] < 0) & (opt["put_net_val_b"] > 0)
    opt["put_expiry_wipeout"] = (opt["put_buy_oi_chg"] <= -4000) & (opt["put_sell_oi_chg"] <= -4000)
    opt["put_hedge_unwind"] = (
        (opt["put_buy_oi_chg"] <= -4500)
        & (~opt["put_expiry_wipeout"])
        & (opt["put_net_oi_chg"] <= -2500)
    )
    opt["put_hedge_surge"] = (
        (opt["put_buy_oi_chg"] >= 4500)
        & (
            (opt["put_net_oi_chg"] >= 1500)
            | (opt["put_net_val_chg_b"] >= 0.25)
            | opt["put_sp_val_flip"]
        )
    )
    opt["call_val_retreat"] = (opt["call_net_oi"] > 0) & (
        (opt["call_net_val_b"] < 0) | (opt["call_net_val_chg_b"] <= -3.0)
    )
    # Net bullish options value (億元): Buy Call (+) minus Buy Put (+); Short Put negative val adds bullish (+)
    opt["opt_net_bull_val_b"] = (opt["call_net_val_b"] - opt["put_net_val_b"]).round(2)

    return opt


def calc_dealer_options_metrics(inst_opt_df: pd.DataFrame) -> pd.DataFrame:
    """
    Analyze Dealer (自營商／選擇權莊家) TXO CALL & PUT net OI and net contract value (億元).
    Useful to contrast whether market makers are positioning opposite to foreign institutions.
    """
    if inst_opt_df.empty:
        return pd.DataFrame()

    dopt = inst_opt_df[inst_opt_df["investor_code"] == "dealer"].copy()
    if dopt.empty:
        return pd.DataFrame()

    calls = dopt[dopt["option_type"] == "CALL"].sort_values("trade_date").reset_index(drop=True)
    puts = dopt[dopt["option_type"] == "PUT"].sort_values("trade_date").reset_index(drop=True)

    def _prep(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
        out = pd.DataFrame({"trade_date": df["trade_date"]})
        out[f"dealer_{prefix}_net_oi"] = df["net_oi"].astype(int)
        out[f"dealer_{prefix}_net_oi_chg"] = df["net_oi"].diff().fillna(0).astype(int)
        out[f"dealer_{prefix}_net_val_b"] = (df["net_oi_val"] / 1e5).round(2)
        out[f"dealer_{prefix}_net_val_chg_b"] = out[f"dealer_{prefix}_net_val_b"].diff().fillna(0.0).round(2)
        return out

    c_df = _prep(calls, "call") if not calls.empty else pd.DataFrame(columns=["trade_date"])
    p_df = _prep(puts, "put") if not puts.empty else pd.DataFrame(columns=["trade_date"])
    merged = pd.merge(c_df, p_df, on="trade_date", how="outer").sort_values("trade_date").reset_index(drop=True)
    if not merged.empty and "dealer_call_net_val_b" in merged.columns and "dealer_put_net_val_b" in merged.columns:
        merged["dealer_net_bull_val_b"] = (merged["dealer_call_net_val_b"] - merged["dealer_put_net_val_b"]).round(2)
    return merged


def build_options_diagnostic(row: Mapping[str, Any], prev_row: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Build crisp plain-language diagnostics for Foreign Options CALL/PUT (mirroring Image 1 & 2 logic)."""
    put_oi = row.get("put_net_oi")
    put_oi_chg = row.get("put_net_oi_chg")
    put_val = row.get("put_net_val_b")
    put_val_prev = prev_row.get("put_net_val_b") if prev_row is not None else None
    put_buy_chg = row.get("put_buy_oi_chg")
    sp_streak = int(row.get("put_sp_streak") or 0)

    call_oi = row.get("call_net_oi")
    call_oi_chg = row.get("call_net_oi_chg")
    call_val = row.get("call_net_val_b")
    call_val_chg = row.get("call_net_val_chg_b")

    if pd.isna(put_oi) or pd.isna(call_oi):
        return {
            "available": False,
            "headline": "選擇權籌碼尚未同步",
            "severity": "neutral",
            "bullets": ["請點擊左側「🔄 一鍵增量更新」補齊期交所三大法人選擇權買賣權日報。"],
        }

    put_oi_i = int(put_oi)
    put_oi_chg_i = int(put_oi_chg or 0)
    put_val_f = float(put_val or 0.0)
    put_val_chg_f = float(row.get("put_net_val_chg_b") or 0.0)
    put_buy_chg_i = int(put_buy_chg or 0)
    put_sell_chg_i = int(row.get("put_sell_oi_chg") or 0)
    call_oi_i = int(call_oi)
    call_oi_chg_i = int(call_oi_chg or 0)
    call_val_f = float(call_val or 0.0)
    call_val_chg_f = float(call_val_chg or 0.0)

    is_sp_flip = bool(row["put_sp_val_flip"]) if pd.notna(row.get("put_sp_val_flip")) else (put_oi_i < 0 and put_val_f > 0)
    is_expiry_wipeout = (
        bool(row["put_expiry_wipeout"])
        if pd.notna(row.get("put_expiry_wipeout"))
        else (put_buy_chg_i <= -4000 and put_sell_chg_i <= -4000)
    )
    is_hedge_unwind = (
        bool(row["put_hedge_unwind"])
        if pd.notna(row.get("put_hedge_unwind"))
        else ((put_buy_chg_i <= -4500) and (not is_expiry_wipeout) and (put_oi_chg_i <= -2500))
    )
    is_hedge_surge = (
        bool(row["put_hedge_surge"])
        if pd.notna(row.get("put_hedge_surge"))
        else ((put_buy_chg_i >= 4500) and ((put_oi_chg_i >= 1500) or (put_val_chg_f >= 0.25) or is_sp_flip))
    )

    bullets: list[str] = []
    severity = "neutral"

    # 1. Put contracts bullet (SP streak & momentum)
    if put_oi_i < 0:
        if sp_streak >= 2:
            pace = "加碼放緩" if -300 <= put_oi_chg_i <= 0 else ("持續加碼賣 Put" if put_oi_chg_i < -300 else "開始回補減碼")
            bullets.append(
                f"📌 **賣權口數**：連 {sp_streak} 天淨賣 Put（SP `{put_oi_i:+,}` 口），單日變化 `{put_oi_chg_i:+,}` 口（{pace}）。"
            )
        else:
            bullets.append(f"📌 **賣權口數**：轉為淨賣 Put（SP `{put_oi_i:+,}` 口，單日 `{put_oi_chg_i:+,}` 口），初見下檔收租動作。")
    else:
        bullets.append(
            f"📌 **賣權口數**：外資淨買進賣權（BP `{put_oi_i:+,}` 口，單日 `{put_oi_chg_i:+,}` 口），直接押注下檔防禦或看跌。"
        )

    # 2. Put value divergence bullet (the core Image 1 insight!)
    prev_val_txt = f"（前日 `{float(put_val_prev):+.2f}` 億）" if put_val_prev is not None and pd.notna(put_val_prev) else ""
    if put_oi_i < 0 and put_val_f > 0:
        severity = "warning"
        headline = "⚠️ 外資賣 Put 金額翻正・SP 承壓（留意支撐鬆動）"
        bullets.append(
            f"🔥 **口數 vs 金額背離**：口數看似淨賣 Put（`{put_oi_i:+,}` 口），但賣權淨金額卻翻正達 **`{put_val_f:+.2f}` 億**{prev_val_txt}！"
            "白話：外資是「賣便宜價外 Put＋買昂貴價平 Put 避險」，SP 部位承壓、下方支撐正在鬆動。"
        )
    elif put_oi_i < 0 and put_val_f <= -0.5:
        severity = "bullish"
        headline = "🟢 外資真金白銀賣 Put 守底（下檔有撐）"
        bullets.append(
            f"💰 **賣權金額確認**：賣權淨金額 **`{put_val_f:+.2f}` 億**{prev_val_txt} 與口數同向為負，代表外資真心賣 Put 築底、沒有翻正承壓現象。"
        )
    elif put_oi_i > 0 and put_val_f > 0:
        severity = "bearish"
        headline = "🔴 外資口數與金額同步買 Put（明確避險看空）"
        bullets.append(
            f"💰 **賣權金額確認**：賣權淨金額 **`{put_val_f:+.2f}` 億**{prev_val_txt}，口數與資金同步作多賣權，下檔防禦／看空力道強。"
        )
    else:
        headline = "🟡 外資賣權部位中性震盪"
        bullets.append(f"💰 **賣權金額**：賣權淨金額 `{put_val_f:+.2f}` 億{prev_val_txt}，尚未出現劇烈失衡。")

    # 3. Single-day Put Buy OI surge vs genuine hedge unwind vs expiry dual-sided wipeout
    if is_hedge_surge:
        severity = "warning" if severity != "bearish" else "bearish"
        bullets.append(
            f"🚨 **避險急買警訊**：外資單日大舉買進賣權未平倉 **`+{put_buy_chg_i:,}` 口**避險，顯示大資金對短線急殺仍有戒心，切勿輕信表面 SP 口數！"
        )
    elif is_expiry_wipeout:
        bullets.append(
            f"📌 **合約結算歸零過濾**：買進賣權（`{put_buy_chg_i:,}` 口）與賣出賣權（`{put_sell_chg_i:,}` 口）同步大減，屬週／月選到期自然結算，非避險退潮。"
        )
    elif is_hedge_unwind:
        bullets.append(f"✅ **避險退潮**：外資單日大減買進賣權 `{put_buy_chg_i:,}` 口，恐慌避險需求明顯降溫。")

    # 4. Call contracts & value check
    if call_oi_i > 0 and call_val_f > 0:
        if call_val_chg_f <= -3.0:
            bullets.append(
                f"📉 **買權 (CALL) 動能縮水**：雖仍持有淨買 Call `{call_oi_i:+,}` 口（單日 `{call_oi_chg_i:+,}`），但買權淨金額單日大縮 **`{call_val_chg_f:+.2f}` 億**至 `{call_val_f:+.2f}` 億，多方追價力道減弱。"
            )
        else:
            bullets.append(
                f"📈 **買權 (CALL) 支撐**：外資淨買 Call `{call_oi_i:+,}` 口（單日 `{call_oi_chg_i:+,}`），淨金額 **`{call_val_f:+.2f}` 億**（變化 `{call_val_chg_f:+.2f}` 億），仍留有向上攻擊籌碼。"
            )
    elif call_oi_i > 0 and call_val_f <= 0:
        severity = "bearish" if severity != "warning" else "warning"
        bullets.append(
            f"⚠️ **買權假多真壓**：CALL 淨口數雖為 `{call_oi_i:+,}` 口，但淨金額卻是 **`{call_val_f:+.2f}` 億**（實為賣價平 Call 壓天花板、買價外樂透），上方壓力沉重！"
        )
    else:
        severity = "bearish"
        bullets.append(
            f"🔴 **買權壓天花板**：外資淨賣 Call `{call_oi_i:+,}` 口（金額 `{call_val_f:+.2f}` 億），積極在上檔封蓋壓盤。"
        )

    return {
        "available": True,
        "headline": headline,
        "severity": severity,
        "bullets": bullets,
    }


# ---------------------------------------------------------------------------
# 4. 統一多空決策引擎：「現在這階段適合做多還是做空？」 (-100 ~ +100)
# ---------------------------------------------------------------------------

def _rolling_zscore(
    series: pd.Series,
    window: int = 60,
    min_periods: int = 15,
) -> pd.Series:
    """Strictly causal rolling Z-Score (uses only <= t observations, zero-division safe)."""
    s = series.astype(float)
    rm = s.rolling(window=window, min_periods=min_periods).mean()
    rs = s.rolling(window=window, min_periods=min_periods).std(ddof=0)
    z = np.where(
        rs > 1e-6,
        (s - rm) / rs,
        np.where(rm.notna(), 0.0, np.nan),
    )
    return pd.Series(z, index=series.index).round(2)


def _score_official_pillars(
    row: Mapping[str, Any],
    prev_row: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Shared debiased, strictly causal official-chip pillar scoring engine (P1~P5, max ±83).
    Called identically by BOTH real-time `evaluate_market_stance()` and historical
    `compute_historical_stance_backtest()` to guarantee 100% live-vs-backtest parity.

    Design (Zero Look-Ahead, Financial-Logic Debiasing):
      - P1 (±21): Relative 60d Z-Score (65% Three-Inst Total + 35% Foreign TX to cancel
                  structural ETF Trust long expansion) + 3d/5d momentum + Three-Inst Z60.
      - P2 (±24): Relative 60d Options Net Bull Value Z-Score + Daily Options Money Flow
                  + Symmetric Core Alpha Events (SP value flip / genuine SP floor /
                  Put buy surge or retreat / Call fake bull / Call value surge or retreat).
      - P3 (±12): Top-10 Specific Institutional Near-Month Net OI & Daily Change.
      - P4 (±14): Relative Contrarian Retail Z-Score (-retail_z60) + Symmetric Extreme
                  Guardrails (TMF > +40% knife-catching vs TMF < 0% capitulation).
      - P5 (±12): Foreign Spot Net + TAIEX 20MA Bias + 5d Margin Flush.
    """
    bull_reasons: list[str] = []
    bear_reasons: list[str] = []

    # --- Pillar 1: 外資大台月週期水位 (Z20)＋動能變化＋三大法人結構 (-21 ~ +21) ---
    net_oi = int(row["net_oi"])
    oi_3d = float(row.get("foreign_oi_3d_chg")) if pd.notna(row.get("foreign_oi_3d_chg")) else 0.0
    oi_5d = float(row.get("foreign_oi_5d_chg")) if pd.notna(row.get("foreign_oi_5d_chg")) else 0.0
    z60 = float(row.get("foreign_oi_z60")) if pd.notna(row.get("foreign_oi_z60")) else 0.0
    z20 = float(row.get("foreign_oi_z20")) if pd.notna(row.get("foreign_oi_z20")) else z60
    trust_oi = float(row.get("tx_trust_net_oi")) if pd.notna(row.get("tx_trust_net_oi")) else 0.0
    inst_tot = float(row.get("tx_inst_total_net_oi")) if pd.notna(row.get("tx_inst_total_net_oi")) else 0.0
    inst_z60_raw = row.get("inst_total_z60")
    inst_z60 = float(inst_z60_raw) if pd.notna(inst_z60_raw) else 0.0
    buf_vwap = float(row.get("buffer_pts_vwap")) if pd.notna(row.get("buffer_pts_vwap")) else 0.0

    # (a) 20-day TAIFEX monthly settlement-cycle Z-Score (-7 ~ +7): adapts to monthly ETF/rollover shifts
    p1_z = float(np.clip(z20 / 2.0 * 7.0, -7.0, 7.0))
    # (b) Short-term 3-day & 5-day foreign flow momentum (-8 ~ +8): pure flow without secular drift
    p1_mom = float(np.clip((oi_3d / 8000.0 * 5.0) + (oi_5d / 12000.0 * 3.0), -8.0, 8.0))
    # (c) Balanced Three-Institutional structure (-6 ~ +6): 50% directional level + 50% 60d relative shift
    p1_inst = float(np.clip((inst_tot / 15000.0 * 3.0) + (inst_z60 / 2.0 * 3.0), -6.0, 6.0))
    p1 = round(float(np.clip(p1_z + p1_mom + p1_inst, -21.0, 21.0)), 1)

    if z20 <= -1.2 or z60 <= -1.5:
        buf_desc = (
            f"空單已有 {buf_vwap:+,.0f} 點獲利緩衝"
            if buf_vwap >= 0
            else f"空單反陷 {buf_vwap:+,.0f} 點套牢壓力"
        )
        bear_reasons.append(
            f"外資大台淨空單達 {net_oi:,} 口（近月相對水位 Z20={z20:+.2f}／Z60={z60:+.2f}，{buf_desc}）"
        )
    elif z20 >= 1.2 or z60 >= 1.2:
        bull_reasons.append(
            f"外資大台相對近月週期明顯回補（Z20={z20:+.2f}，現為 {net_oi:+,} 口），空方壓盤力道減弱"
        )
    elif net_oi > 0:
        bull_reasons.append(f"外資大台淨多單 {net_oi:+,} 口，期貨主力站多方")

    if oi_3d >= 5000:
        bull_reasons.append(f"外資近 3 日大舉回補大台 {oi_3d:+,.0f} 口（近 5 日 {oi_5d:+,.0f} 口），短線回補動能強")
    elif oi_3d <= -5000:
        bear_reasons.append(f"外資近 3 日持續加空大台 {oi_3d:+,.0f} 口（近 5 日 {oi_5d:+,.0f} 口），壓盤意願偏高")

    if inst_tot >= 8000:
        bull_reasons.append(f"三大法人大台合計淨多 {inst_tot:+,.0f} 口（投信多單 {trust_oi:+,.0f} 口抵銷外資空單），整體機構偏多")
    elif inst_tot <= -8000:
        bear_reasons.append(f"三大法人大台合計淨空 {inst_tot:+,.0f} 口（投信 {trust_oi:+,.0f} 口仍不敵賣壓），整體機構偏空")

    p1_note = (
        f"外資 {net_oi:+,} 口（Z20={z20:+.2f}｜3日 {oi_3d:+,.0f}）｜三大合計 {inst_tot:+,.0f} 口（投信 {trust_oi:+,.0f}）"
    )

    # --- Pillar 2: 外資選擇權買賣權 CALL/PUT 相對水位 × 動能 × 背離事件 (-24 ~ +24) ---
    opt_diag = build_options_diagnostic(row, prev_row)
    p2 = 0.0
    p2_avail = bool(opt_diag["available"])
    if p2_avail:
        call_oi = int(row["call_net_oi"])
        call_val = float(row["call_net_val_b"])
        call_val_chg = float(row.get("call_net_val_chg_b") or 0.0)
        put_oi = int(row["put_net_oi"])
        put_oi_chg = int(row.get("put_net_oi_chg") or 0)
        put_val = float(row["put_net_val_b"])
        put_val_chg = float(row.get("put_net_val_chg_b") or 0.0)
        put_buy_chg = int(row.get("put_buy_oi_chg") or 0)
        put_sell_chg = int(row.get("put_sell_oi_chg") or 0)
        opt_z60 = float(row.get("opt_bull_val_z60")) if pd.notna(row.get("opt_bull_val_z60")) else 0.0
        opt_flow_chg = call_val_chg - put_val_chg

        is_sp_flip = bool(row["put_sp_val_flip"]) if pd.notna(row.get("put_sp_val_flip")) else (put_oi < 0 and put_val > 0)
        is_expiry_wipeout = (
            bool(row["put_expiry_wipeout"])
            if pd.notna(row.get("put_expiry_wipeout"))
            else (put_buy_chg <= -4000 and put_sell_chg <= -4000)
        )
        is_hedge_unwind = (
            bool(row["put_hedge_unwind"])
            if pd.notna(row.get("put_hedge_unwind"))
            else ((put_buy_chg <= -4500) and (not is_expiry_wipeout) and (put_oi_chg <= -2500))
        )
        is_hedge_surge = (
            bool(row["put_hedge_surge"])
            if pd.notna(row.get("put_hedge_surge"))
            else ((put_buy_chg >= 4500) and ((put_oi_chg >= 1500) or (put_val_chg >= 0.25) or is_sp_flip))
        )

        # (a) Debiased static level: 60d relative bullish/bearish options money (-12 ~ +12)
        p2 += float(np.clip(opt_z60 / 2.0 * 12.0, -12.0, 12.0))
        # (b) Daily net options money flow momentum (-6 ~ +6)
        p2 += float(np.clip(opt_flow_chg / 3.0 * 6.0, -6.0, 6.0))

        if opt_z60 >= 1.2:
            bull_reasons.append(
                f"外資選擇權淨多空資金相對近 60 日顯著偏多（Z60={opt_z60:+.2f}｜CALL {call_val:+.2f}億 / PUT {put_val:+.2f}億）"
            )
        elif opt_z60 <= -1.2:
            bear_reasons.append(
                f"外資選擇權淨多空資金相對近 60 日顯著偏空防禦（Z60={opt_z60:+.2f}｜CALL {call_val:+.2f}億 / PUT {put_val:+.2f}億）"
            )

        # (c) Symmetric Core Alpha Divergence & Hedge Events
        if put_oi < 0 and put_val > 0:
            # Classic SP Value Flip Trap! (e.g. 12/22: -2,852 contracts, +0.45B value)
            p2 -= min(8.0, 5.0 + put_val * 3.0)
            bear_reasons.append(
                f"⚠️ 外資賣 Put 金額翻正（口數 {put_oi:+,} 口但金額 {put_val:+.2f} 億），SP 部位承壓、下方支撐鬆動！"
            )
        elif put_oi < 0 and put_val <= -0.3:
            # Genuine Short Put bullish floor (symmetric positive alpha)
            p2 += min(7.0, 3.5 + abs(put_val) * 2.5)
            bull_reasons.append(f"外資真金白銀賣 Put（SP {put_oi:+,} 口 / 金額 {put_val:+.2f} 億），下檔支撐明確")

        if is_hedge_surge:
            p2 -= min(7.0, 3.5 + (put_buy_chg - 4500) / 1500.0)
            bear_reasons.append(f"🚨 外資單日急買賣權未平倉 +{put_buy_chg:,} 口避險，提防急殺測試支撐")
        elif is_hedge_unwind:
            p2 += min(7.0, 3.5 + (abs(put_buy_chg) - 4500) / 1500.0)
            bull_reasons.append(f"外資單日大減賣權避險 {put_buy_chg:,} 口，恐慌情緒降溫")

        if call_oi > 0 and call_val <= 0:
            p2 -= 5.5
            bear_reasons.append(f"外資 CALL 口數正 ({call_oi:+,}) 但金額負 ({call_val:+.2f} 億)，實為賣價平 Call 壓天花板")
        elif call_oi > 0 and call_val > 0:
            if call_val_chg <= -3.0:
                p2 -= min(5.0, abs(call_val_chg) * 0.7)
                bear_reasons.append(f"外資買權 (CALL) 淨金額單日驟縮 {call_val_chg:+.2f} 億，追價多頭撤退")
            elif call_val_chg >= 3.0:
                p2 += min(5.0, call_val_chg * 0.7)
                bull_reasons.append(f"外資買權 (CALL) 淨金額單日大增 {call_val_chg:+.2f} 億，積極押注上攻動能")

        p2 = round(float(np.clip(p2, -24.0, 24.0)), 1)
        p2_note = f"{opt_diag['headline']}（淨多空金額 Z60={opt_z60:+.2f}｜單日淨流 {opt_flow_chg:+.2f} 億）"
    else:
        p2_note = "選擇權資料尚未載入"

    # --- Pillar 3: 台指期十大交易人（特定法人近月） (-12 ~ +12) ---
    spec_near = row.get("spec_near_net")
    spec_near_chg = row.get("spec_near_chg")
    p3 = 0.0
    p3_avail = bool(pd.notna(spec_near))
    if p3_avail:
        sn = int(spec_near)
        snc = int(spec_near_chg or 0)
        p3 += float(np.clip(sn / 15000.0 * 8.0, -8.0, 8.0))
        p3 += float(np.clip(snc / 3000.0 * 4.0, -4.0, 4.0))
        p3 = round(float(np.clip(p3, -12.0, 12.0)), 1)
        if sn >= 5000 and snc >= 0:
            bull_reasons.append(f"十大特定法人近月維持淨多單 {sn:+,} 口（日增 {snc:+,}），內外資大戶仍有撐盤部位")
        elif sn >= 3000 and snc < -1000:
            bear_reasons.append(f"十大特定法人近月雖為淨多 {sn:+,} 口，但單日減碼 {snc:+,} 口，多單鬆動")
        elif sn < -3000:
            bear_reasons.append(f"十大特定法人近月轉為淨空單 {sn:+,} 口，大戶偏空表態")
        p3_note = f"特定法人近月 {sn:+,} 口（日變動 {snc:+,}）｜前十大合計 {int(row.get('top10_near_net') or 0):+,} 口"
    else:
        p3_note = "十大交易人資料尚未載入"

    # --- Pillar 4: 散戶反指標（微台 TMF + 小台 MTX 相對水位 Z60 + 極端保護） (-14 ~ +14) ---
    tmf_r = float(row["tmf_retail_ratio_pct"]) if pd.notna(row.get("tmf_retail_ratio_pct")) else 0.0
    mtx_r = float(row["mtx_retail_ratio_pct"]) if pd.notna(row.get("mtx_retail_ratio_pct")) else 0.0
    combo_retail = (
        float(row["combo_retail_pct"])
        if pd.notna(row.get("combo_retail_pct"))
        else (tmf_r * 0.65 + mtx_r * 0.35)
    )
    retail_z60 = float(row.get("retail_z60")) if pd.notna(row.get("retail_z60")) else 0.0

    # (a) Debiased relative contrarian Z-score (-10 ~ +10): normal mild retail long (~+15%~+20%) scores ~0
    p4_z = float(np.clip(-retail_z60 / 2.0 * 10.0, -10.0, 10.0))
    # (b) Symmetric absolute extreme guardrails (-4 ~ +4): aligned with Tab 3 thresholds (>+40% vs <0%)
    if tmf_r > 40.0:
        p4_ext = -min(4.0, 1.5 + (tmf_r - 40.0) / 10.0 * 2.5)
    elif tmf_r < 0.0:
        p4_ext = min(4.0, 1.5 + abs(tmf_r) / 10.0 * 2.5)
    else:
        p4_ext = 0.0
    p4 = round(float(np.clip(p4_z + p4_ext, -14.0, 14.0)), 1)

    if tmf_r > 40.0 or retail_z60 >= 1.2:
        bear_reasons.append(f"散戶多空比顯著偏熱（微台 {tmf_r:+.1f}%｜綜合相對近 60 日 Z={retail_z60:+.2f}），反指標不利追多")
    elif tmf_r < 0.0 or retail_z60 <= -1.2:
        bull_reasons.append(f"散戶恐慌撤退／翻空（微台 {tmf_r:+.1f}%｜綜合相對近 60 日 Z={retail_z60:+.2f}），散戶反指標有利多方")
    p4_status = (
        "散戶過熱接刀・不利多方"
        if (tmf_r > 40.0 or retail_z60 >= 1.0)
        else ("散戶退潮翻空・有利反彈" if (tmf_r < 0.0 or retail_z60 <= -1.0) else "散戶籌碼常態中性")
    )
    p4_note = f"微台 {tmf_r:+.1f}% / 小台 {mtx_r:+.1f}%（相對 60 日 Z={retail_z60:+.2f}｜{p4_status}）"

    # --- Pillar 5: 現貨法人、月線位階與融資清洗 (-12 ~ +12) ---
    spot_f = float(row["spot_foreign_net_b"]) if pd.notna(row.get("spot_foreign_net_b")) else 0.0
    bias_20 = float(row["taiex_bias_20d_pct"]) if pd.notna(row.get("taiex_bias_20d_pct")) else 0.0
    mg_5d = float(row["margin_5d_chg_pct"]) if pd.notna(row.get("margin_5d_chg_pct")) else 0.0

    p5 = 0.0
    p5 += float(np.clip(spot_f / 200.0 * 6.0, -6.0, 6.0))
    if bias_20 >= 0:
        p5 += min(3.0, bias_20 * 0.6)
    elif bias_20 <= -7.0:
        p5 += 2.0
    else:
        p5 += max(-3.0, bias_20 * 0.5)
    if mg_5d <= -3.0:
        p5 += min(3.0, abs(mg_5d) * 0.5)
    elif mg_5d > 1.5:
        p5 -= min(3.0, mg_5d * 0.6)
    p5 = round(float(np.clip(p5, -12.0, 12.0)), 1)

    if spot_f <= -100:
        bear_reasons.append(f"外資現貨大幅提款賣超 {spot_f:+.1f} 億元，權值股承壓")
    elif spot_f >= 100:
        bull_reasons.append(f"外資現貨大舉回補買超 {spot_f:+.1f} 億元，推升大盤動能")
    p5_note = f"外資現貨 {spot_f:+.1f} 億｜月線乖離 {bias_20:+.1f}%｜融資5日 {mg_5d:+.2f}%"

    pillars = [
        {"key": "p1", "name": "外資大台月週期水位 (Z20)＋動能＋三大結構", "score": p1, "max_abs": 21, "note": p1_note, "available": True},
        {"key": "p2", "name": "外資選擇權買賣權（相對水位×動能×背離）", "score": p2, "max_abs": 24, "note": p2_note, "available": p2_avail},
        {"key": "p3", "name": "台指期十大交易人（特定法人）", "score": p3, "max_abs": 12, "note": p3_note, "available": p3_avail},
        {"key": "p4", "name": "散戶反指標（微台＋小台 Z60＋極端護欄）", "score": p4, "max_abs": 14, "note": p4_note, "available": True},
        {"key": "p5", "name": "外資現貨、月線與融資清洗", "score": p5, "max_abs": 12, "note": p5_note, "available": True},
    ]

    return {
        "p1": p1,
        "p2": p2,
        "p3": p3,
        "p4": p4,
        "p5": p5,
        "pillars": pillars,
        "bull_reasons": bull_reasons,
        "bear_reasons": bear_reasons,
        "options_diag": opt_diag,
    }


def evaluate_market_stance(
    master_df: pd.DataFrame,
    live_tx_quote: Mapping[str, Any] | None = None,
    macro_bundle: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Synthesize all 6 official pillars into a single unambiguous Long vs Short verdict (-100 ~ +100):
      1. 外資大台與三大法人相對水位 (Z60)＋動能 (-21 ~ +21)
      2. 外資選擇權買賣權 CALL/PUT（相對水位×動能×口數金額背離） (-24 ~ +24)
      3. 台指期十大交易人（特定法人近月） (-12 ~ +12)
      4. 散戶反指標（微台＋小台 Z60＋極端保護） (-14 ~ +14)
      5. 現貨法人、月線乖離與融資清洗 (-12 ~ +12)
      6. 即時台指夜盤＋美股盤前 LIVE＋重磅總經數據 (-17 ~ +17)
    Plus 20MA Market Regime Context (`regime_context`) for tactical execution discipline.
    """
    if master_df.empty:
        return {
            "score": 0.0,
            "action": "觀望",
            "verdict_title": "尚無資料",
            "verdict_color": "#94A3B8",
            "summary_plain": "請先同步官方資料。",
            "pillars": [],
            "bull_reasons": [],
            "bear_reasons": [],
            "options_diag": {"available": False, "headline": "", "severity": "neutral", "bullets": []},
            "regime_context": {
                "above_ma20": True,
                "tx_ma20": 0.0,
                "ref_price": 0.0,
                "bias_20d_pct": 0.0,
                "regime_label": "⏸️ 尚無資料",
                "tactical_guardrail": "請先同步官方資料。",
                "guardrail_level": "neutral",
                "guardrail_tone": "neutral",
            },
        }

    row = master_df.iloc[-1]
    prev_row = master_df.iloc[-2] if len(master_df) >= 2 else None

    official = _score_official_pillars(row, prev_row)
    p1 = official["p1"]
    p2 = official["p2"]
    p3 = official["p3"]
    p4 = official["p4"]
    p5 = official["p5"]
    opt_diag = official["options_diag"]
    bull_reasons = list(official["bull_reasons"])
    bear_reasons = list(official["bear_reasons"])

    # --- Pillar 6: 即時台指夜盤＋美股盤前 LIVE＋全球重磅總經數據（PCE/CPI/非農/FOMC） (-17 ~ +17) ---
    p6 = 0.0
    p6_parts: list[str] = []
    if live_tx_quote and live_tx_quote.get("ok") and live_tx_quote.get("active"):
        act = live_tx_quote["active"]
        diff_pct = float(act.get("diff_pct") or 0.0)
        p6 += float(np.clip(diff_pct / 1.5 * 5.0, -5.0, 5.0))
        p6_parts.append(f"{live_tx_quote.get('active_label', '即時')} {float(act.get('diff') or 0):+.0f}點({diff_pct:+.2f}%)")
        if diff_pct >= 0.7:
            bull_reasons.append(f"期交所即時報價強漲 {float(act.get('diff') or 0):+.0f} 點（{diff_pct:+.2f}%），短線動能偏多")
        elif diff_pct <= -0.7:
            bear_reasons.append(f"期交所即時報價走弱 {float(act.get('diff') or 0):+.0f} 點（{diff_pct:+.2f}%），短線賣壓延續")

    macro_cal = None
    if macro_bundle:
        tech_list = macro_bundle.get("tech_quotes") or []
        tech_map = {
            q["symbol"]: q
            for q in tech_list
            if q.get("ok") and (q.get("effective_change_pct") is not None or q.get("change_pct") is not None)
        }
        if tech_map:
            tech_avg = float(macro_bundle.get("tech_avg_pct") or 0.0)
            session_tag = str(macro_bundle.get("tech_session_label") or "美股")
            p6 += float(np.clip(tech_avg / 2.2 * 6.0, -6.0, 6.0))
            snippets = []
            for sym in ("SOXX", "NVDA", "TSM", "AMD", "MU", "ANT"):
                if sym in tech_map:
                    eff_p = tech_map[sym].get("effective_change_pct")
                    if eff_p is None:
                        eff_p = tech_map[sym].get("change_pct")
                    snippets.append(f"{sym} {float(eff_p):+.1f}%")
            p6_parts.append(f"{session_tag} 7股均值 {tech_avg:+.2f}%（{' / '.join(snippets[:3])}）")
            if tech_avg <= -2.0:
                bear_reasons.append(
                    f"🚨 {session_tag}美股科技股重挫（均值 {tech_avg:+.2f}%：{' / '.join(snippets[:4])}），嚴防向下跳空衝擊！"
                )
            elif tech_avg >= 2.0:
                bull_reasons.append(
                    f"🚀 {session_tag}美股科技股強彈（均值 {tech_avg:+.2f}%：{' / '.join(snippets[:4])}），強力助攻台指！"
                )

        # Global Economic Calendar Surprise & Imminent Event Impact (-6 ~ +6)
        macro_cal = macro_bundle.get("calendar") or {}
        if macro_cal.get("ok"):
            cal_score = float(macro_cal.get("impact_score") or 0.0)
            p6 += float(np.clip(cal_score, -6.0, 6.0))
            recent_ev = macro_cal.get("recent_released") or []
            imminent_ev = macro_cal.get("imminent_24h") or []
            if recent_ev:
                ev_tags = [f"{e['zh_name'].replace('美國', '')} {e['actual_str']}(預{e['forecast_str']})" for e in recent_ev[:3]]
                p6_parts.append(f"重磅數據 {cal_score:+.1f}（{' / '.join(ev_tags)}）")
                if cal_score <= -1.5:
                    bear_reasons.insert(
                        0,
                        f"🔥 剛公布重磅總經偏空／偏鷹（{'、'.join(ev_tags)}），壓抑降息預期並施壓美股與台指！",
                    )
                elif cal_score >= 1.5:
                    bull_reasons.insert(
                        0,
                        f"🌟 剛公布重磅總經偏多／偏鴿（{'、'.join(ev_tags)}），有助緩和利率壓力、提振多方！",
                    )
            if imminent_ev:
                imm_top = imminent_ev[0]
                p6_parts.append(f"⏰ {imm_top['dt_tw_short']} {imm_top['zh_name']}")
                if imm_top.get("tier") == "S":
                    bear_reasons.append(
                        f"⏰ 重大事件警戒：{imm_top['dt_tw_short']} 將公布【{imm_top['zh_name']}】，數據前後慎防雙巴劇烈洗盤！"
                    )

    p6 = round(float(np.clip(p6, -17.0, 17.0)), 1)
    p6_note = " ｜ ".join(p6_parts) if p6_parts else "即時美股／夜盤／總經日曆載入中"

    total_score = round(float(np.clip(p1 + p2 + p3 + p4 + p5 + p6, -100.0, 100.0)), 1)

    if total_score >= 30:
        action = "適合做多"
        verdict_title = "📈 現階段結論：適合做多（多方優勢明確）"
        verdict_color = "#FF5370"
        summary_plain = "期貨、選擇權與國際盤多方訊號共振，外資偏多且下檔支撐穩固，順勢以拉回找買點為主。"
    elif total_score >= 12:
        action = "偏多操作"
        verdict_title = "📈 現階段結論：偏多操作（低接為主、不追高）"
        verdict_color = "#FB7185"
        summary_plain = "整體籌碼略偏多方，但仍有部分壓力因子未完全消除，建議逢回測支撐分批偏多，避免急漲追高。"
    elif total_score > -12:
        action = "區間觀望"
        verdict_title = "⏸️ 現階段結論：區間震盪・觀望為主（多空互打）"
        verdict_color = "#F59E0B"
        summary_plain = "多空訊號分歧（例如大戶多單與外資空單／選擇權避險互相拉扯），此時硬押單邊容易兩面巴臉，建議等突破或跌破再順勢出手。"
    elif total_score > -30:
        action = "偏空操作"
        verdict_title = "📉 現階段結論：偏空操作（逢反彈偏空・切勿盲目接刀）"
        verdict_color = "#00D4AA"
        summary_plain = "空方籌碼佔優（包含外資大台空單或選擇權避險訊號），反彈容易遇到上檔壓盤，操作以反彈偏空或空手觀望為宜，不要輕易接刀做多。"
    else:
        action = "適合做空"
        verdict_title = "📉 現階段結論：適合做空（空方強勢控盤・嚴防急殺）"
        verdict_color = "#10B981"
        summary_plain = "期貨、選擇權買賣權與現貨資金全面偏空，外資空單架構完整且避險升溫，順勢以逢反彈做空為主，嚴禁逆勢抄底。"

    pillars = [
        {"name": p["name"], "score": p["score"], "max_abs": p["max_abs"], "note": p["note"]}
        for p in official["pillars"]
    ] + [
        {"name": "即時台指夜盤＋美股 LIVE＋重磅總經數據", "score": p6, "max_abs": 17, "note": p6_note},
    ]

    # --- 20MA Market Regime Context & Tactical Guardrail (Phase 6 Step 3) ---
    live_act = live_tx_quote.get("active") if (live_tx_quote and live_tx_quote.get("ok")) else None
    ref_px = (
        float(live_act["last"])
        if (live_act and live_act.get("last") is not None)
        else float(row.get("all_close") if pd.notna(row.get("all_close")) else row["front_close"])
    )
    if pd.notna(row.get("tx_ma20")):
        tx_ma20_val = float(row["tx_ma20"])
    else:
        close_col = "all_close" if "all_close" in master_df.columns else "front_close"
        tx_ma20_val = float(master_df[close_col].astype(float).tail(20).mean())
    tx_bias_20_pct = round(((ref_px - tx_ma20_val) / tx_ma20_val) * 100.0, 2) if tx_ma20_val > 0 else 0.0
    above_ma20 = bool(ref_px >= tx_ma20_val)
    regime_label = "📈 多頭結構（站上月線）" if above_ma20 else "📉 空頭結構（跌破月線）"

    is_bull_action = action in ("適合做多", "偏多操作")
    is_bear_action = action in ("適合做空", "偏空操作")
    if above_ma20 and is_bull_action:
        tactical_guardrail = "順勢主升共振：歷史回測顯示多頭段偏多訊號 3D～5D 勝率與期望值最佳，拉回守支撐可積極偏多。"
        guardrail_level = "positive"
        guardrail_tone = "bull"
    elif above_ma20 and is_bear_action:
        tactical_guardrail = "高檔過熱警戒：偏空訊號於月線之上僅適合 1D 短線避險或減碼多單，不宜重倉抱長空。"
        guardrail_level = "warning"
        guardrail_tone = "warn"
    elif (not above_ma20) and is_bear_action:
        tactical_guardrail = "⚠️ 月線下方防追空警戒：歷史回測顯示跌破月線後急跌追空極易遭空頭暴力反彈軋臉，嚴禁殺低追空，僅待反彈逼近 R1／月線再伺機偏空！"
        guardrail_level = "danger"
        guardrail_tone = "danger"
    elif (not above_ma20) and is_bull_action:
        tactical_guardrail = "⚠️ 月線下方逃命波風險高：250 日歷史回測顯示跌破 20MA 出現偏多訊號極易接刀（1D 期望為負），建議僅視為「空單獲利了結／觀望訊號」，切勿重倉抄底，等價格重新站穩 20MA 再進場偏多！"
        guardrail_level = "danger"
        guardrail_tone = "danger"
    else:
        tactical_guardrail = "多空拉鋸區間：等待有效站穩 R1 或帶量跌破 S1 再順勢跟進。"
        guardrail_level = "neutral"
        guardrail_tone = "neutral"

    regime_context = {
        "above_ma20": above_ma20,
        "tx_ma20": round(tx_ma20_val, 1),
        "ref_price": round(ref_px, 1),
        "bias_20d_pct": tx_bias_20_pct,
        "regime_label": regime_label,
        "tactical_guardrail": tactical_guardrail,
        "guardrail_level": guardrail_level,
        "guardrail_tone": guardrail_tone,
    }

    return {
        "score": total_score,
        "action": action,
        "verdict_title": verdict_title,
        "verdict_color": verdict_color,
        "summary_plain": summary_plain,
        "pillars": pillars,
        "bull_reasons": bull_reasons[:6],
        "bear_reasons": bear_reasons[:6],
        "options_diag": opt_diag,
        "macro_calendar": macro_cal,
        "regime_context": regime_context,
    }


# ---------------------------------------------------------------------------
# 4A-2. 量化多空評分歷史回測與勝率驗證（嚴格無未來函數 No Look-Ahead Bias）
# ---------------------------------------------------------------------------

def compute_historical_stance_backtest(master_df: pd.DataFrame) -> dict[str, Any]:
    """
    Evaluate historical P1~P5 official-chip stance scores day-by-day strictly using data
    available up to day `t` (zero look-ahead bias), sharing the exact `_score_official_pillars()`
    engine as real-time `evaluate_market_stance()`, dynamically normalized to -100 ~ +100.

    Computes:
      1. 1D / 3D / 5D win rate, avg market pts, avg win pts, avg loss pts,
         Payoff Ratio, Profit Factor, and Expectancy for Bullish (>=+12) / Bearish (<=-12).
      2. Market Environment Regime Split: Above TX 20MA (Bull) vs Below TX 20MA (Bear).
      3. Fine-Grained Score Bucket Table (>=+20, +12~+20, -12~+12, -25~-12, <=-25).
      4. Strict In-Sample (IS, first 60%) vs Out-of-Sample Blind Test (OOS, last 40%) split.
      5. Five-Pillar 250-Day Distribution Health Table (mean, median, std, P10, P90).
      6. Theoretical 1D Strategy Cumulative Points curve vs TX Buy & Hold curve.
    """
    if master_df.empty or len(master_df) < 15:
        return {"available": False}

    df = master_df.sort_values("trade_date", ascending=True).reset_index(drop=True)
    # Strictly causal TX 20-day moving average (matches build_master_cockpit_frame)
    close_col = "all_close" if "all_close" in df.columns else "front_close"
    if "tx_ma20" in df.columns and df["tx_ma20"].notna().sum() >= 10:
        tx_ma20 = df["tx_ma20"].astype(float)
    else:
        tx_ma20 = df[close_col].astype(float).rolling(window=20, min_periods=10).mean()

    rows: list[dict[str, Any]] = []
    warmup = min(10, max(5, len(df) // 6))
    for i in range(warmup, len(df)):
        curr_row = df.iloc[i]
        prev_row = df.iloc[i - 1] if i >= 1 else None
        official = _score_official_pillars(curr_row, prev_row)

        # Dynamically normalize by available pillar max_abs (handles dates before options/large_traders)
        raw_p1_p5 = 0.0
        avail_max = 0.0
        for p in official["pillars"]:
            if not p.get("available", True):
                continue
            raw_p1_p5 += float(p["score"])
            avail_max += float(p["max_abs"])
        if avail_max <= 0:
            avail_max = 83.0
        hist_score = round(float(np.clip(raw_p1_p5 / avail_max * 100.0, -100.0, 100.0)), 1)

        close_px = float(curr_row["front_close"])
        all_px = float(curr_row[close_col]) if pd.notna(curr_row[close_col]) else close_px
        ma20_px = float(tx_ma20.iloc[i]) if pd.notna(tx_ma20.iloc[i]) else all_px
        regime = "bull_regime" if all_px >= ma20_px else "bear_regime"

        rows.append(
            {
                "trade_date": str(curr_row["trade_date"]),
                "front_close": close_px,
                "tx_ma20": round(ma20_px, 1),
                "regime": regime,
                "p1": float(official["p1"]),
                "p2": float(official["p2"]),
                "p3": float(official["p3"]),
                "p4": float(official["p4"]),
                "p5": float(official["p5"]),
                "hist_score": hist_score,
            }
        )

    hist_df = pd.DataFrame(rows)
    if hist_df.empty:
        return {"available": False}

    for h in (1, 3, 5):
        fwd_close = hist_df["front_close"].shift(-h)
        hist_df[f"ret_{h}d_pts"] = (fwd_close - hist_df["front_close"]).round(1)
        hist_df[f"ret_{h}d_pct"] = ((fwd_close - hist_df["front_close"]) / hist_df["front_close"] * 100.0).round(2)

    # Theoretical 1D Strategy vs Buy & Hold cumulative points (aligned on signal date t, capturing t -> t+1)
    hist_df["position"] = np.where(
        hist_df["hist_score"] >= 12.0,
        1,
        np.where(hist_df["hist_score"] <= -12.0, -1, 0),
    )
    hist_df["strat_1d_pts"] = (hist_df["position"] * hist_df["ret_1d_pts"]).fillna(0.0).round(1)
    hist_df["bh_1d_pts"] = hist_df["ret_1d_pts"].fillna(0.0).round(1)
    hist_df["cum_strategy_pts"] = hist_df["strat_1d_pts"].cumsum().round(1)
    hist_df["cum_buy_hold_pts"] = hist_df["bh_1d_pts"].cumsum().round(1)

    def _calc_dir_metrics(dir_pts: pd.Series) -> dict[str, Any]:
        n_val = int(len(dir_pts))
        if n_val == 0:
            return {
                "n": 0,
                "win_rate": None,
                "avg_win": None,
                "avg_loss": None,
                "payoff_ratio": None,
                "profit_factor": None,
                "expectancy": None,
            }
        wins = dir_pts[dir_pts > 0]
        losses = dir_pts[dir_pts < 0]
        win_rate = round(len(wins) / n_val * 100.0, 1)
        avg_win = round(float(wins.mean()), 1) if len(wins) > 0 else 0.0
        avg_loss = round(float(losses.mean()), 1) if len(losses) > 0 else 0.0
        gross_win = float(wins.sum()) if len(wins) > 0 else 0.0
        gross_loss = abs(float(losses.sum())) if len(losses) > 0 else 0.0
        payoff = round(avg_win / abs(avg_loss), 2) if avg_loss < 0 else (99.0 if avg_win > 0 else None)
        pf = round(gross_win / gross_loss, 2) if gross_loss > 0 else (99.0 if gross_win > 0 else None)
        expectancy = round(float(dir_pts.mean()), 1)
        return {
            "n": n_val,
            "win_rate": win_rate,
            "avg_win": avg_win,
            "avg_loss": avg_loss,
            "payoff_ratio": payoff,
            "profit_factor": pf,
            "expectancy": expectancy,
        }

    def _summarize(sub_frame: pd.DataFrame, side: str) -> dict[str, Any]:
        cnt = int(len(sub_frame))
        out: dict[str, Any] = {"count": cnt}
        for h in (1, 3, 5):
            valid = sub_frame.dropna(subset=[f"ret_{h}d_pts"])
            if valid.empty:
                out[f"n_{h}d"] = 0
                out[f"win_rate_{h}d"] = None
                out[f"avg_pts_{h}d"] = None
                out[f"avg_pct_{h}d"] = None
                out[f"avg_win_{h}d"] = None
                out[f"avg_loss_{h}d"] = None
                out[f"payoff_{h}d"] = None
                out[f"profit_factor_{h}d"] = None
                out[f"expectancy_{h}d"] = None
            else:
                pts = valid[f"ret_{h}d_pts"].astype(float)
                pcts = valid[f"ret_{h}d_pct"].astype(float)
                dir_pts = pts if side != "bear" else -pts
                dm = _calc_dir_metrics(dir_pts)
                out[f"n_{h}d"] = dm["n"]
                out[f"win_rate_{h}d"] = dm["win_rate"]
                out[f"avg_pts_{h}d"] = round(float(pts.mean()), 1)
                out[f"avg_pct_{h}d"] = round(float(pcts.mean()), 2)
                out[f"avg_win_{h}d"] = dm["avg_win"]
                out[f"avg_loss_{h}d"] = dm["avg_loss"]
                out[f"payoff_{h}d"] = dm["payoff_ratio"]
                out[f"profit_factor_{h}d"] = dm["profit_factor"]
                out[f"expectancy_{h}d"] = dm["expectancy"]
        return out

    bull_mask = hist_df["hist_score"] >= 12.0
    bear_mask = hist_df["hist_score"] <= -12.0
    neut_mask = (~bull_mask) & (~bear_mask)

    bull_stats = _summarize(hist_df[bull_mask], "bull")
    bear_stats = _summarize(hist_df[bear_mask], "bear")
    neut_stats = _summarize(hist_df[neut_mask], "neutral")
    neut_valid_1d = hist_df[neut_mask].dropna(subset=["ret_1d_pts"])
    neut_stats["avg_abs_1d_pts"] = (
        round(float(neut_valid_1d["ret_1d_pts"].abs().mean()), 1) if not neut_valid_1d.empty else None
    )

    # Combined Active-Signal Strategy Summary (all days where position != 0 & ret_1d_pts valid)
    active_1d = hist_df[(hist_df["position"] != 0) & hist_df["ret_1d_pts"].notna()]
    active_dm = _calc_dir_metrics(active_1d["strat_1d_pts"].astype(float))
    cum_s = hist_df["cum_strategy_pts"]
    running_peak = cum_s.cummax()
    max_dd = round(float((cum_s - running_peak).min()), 1) if not cum_s.empty else 0.0
    strategy_summary = {
        "total_trades": active_dm["n"],
        "win_rate_1d": active_dm["win_rate"],
        "avg_win_1d": active_dm["avg_win"],
        "avg_loss_1d": active_dm["avg_loss"],
        "payoff_1d": active_dm["payoff_ratio"],
        "profit_factor_1d": active_dm["profit_factor"],
        "expectancy_1d": active_dm["expectancy"],
        "cum_strategy_pts": float(cum_s.iloc[-1]) if not cum_s.empty else 0.0,
        "cum_buy_hold_pts": float(hist_df["cum_buy_hold_pts"].iloc[-1]) if not hist_df.empty else 0.0,
        "max_drawdown_pts": max_dd,
    }

    # Market Environment Regime Split (Above TX 20MA vs Below TX 20MA)
    above_df = hist_df[hist_df["regime"] == "bull_regime"]
    below_df = hist_df[hist_df["regime"] == "bear_regime"]
    regime_split = {
        "above_ma20": {
            "total_days": int(len(above_df)),
            "bullish": _summarize(above_df[above_df["hist_score"] >= 12.0], "bull"),
            "bearish": _summarize(above_df[above_df["hist_score"] <= -12.0], "bear"),
        },
        "below_ma20": {
            "total_days": int(len(below_df)),
            "bullish": _summarize(below_df[below_df["hist_score"] >= 12.0], "bull"),
            "bearish": _summarize(below_df[below_df["hist_score"] <= -12.0], "bear"),
        },
    }

    # Phase 6 Step 4.1: Fine-Grained Score Buckets Table
    total_n = max(1, len(hist_df))
    bucket_specs = [
        ("ge_20", "🔥 強多共振 (>= +20)", "bull", hist_df["hist_score"] >= 20.0),
        ("12_to_20", "📈 溫和偏多 (+12 ~ +20)", "bull", (hist_df["hist_score"] >= 12.0) & (hist_df["hist_score"] < 20.0)),
        ("neutral", "⏸️ 區間觀望 (-12 ~ +12)", "neutral", (hist_df["hist_score"] > -12.0) & (hist_df["hist_score"] < 12.0)),
        ("neg25_to_neg12", "📉 溫和偏空 (-25 ~ -12)", "bear", (hist_df["hist_score"] <= -12.0) & (hist_df["hist_score"] > -25.0)),
        ("le_neg25", "🔻 強空極端 (<= -25)", "bear", hist_df["hist_score"] <= -25.0),
    ]
    score_buckets: list[dict[str, Any]] = []
    for b_key, b_label, b_side, b_mask in bucket_specs:
        b_sub = hist_df[b_mask]
        b_stat = _summarize(b_sub, b_side)
        score_buckets.append(
            {
                "key": b_key,
                "label": b_label,
                "side": b_side,
                "pct_days": round(len(b_sub) / total_n * 100.0, 1),
                **b_stat,
            }
        )

    # Phase 6 Step 4.2: Strict In-Sample (IS, first 60%) vs Out-of-Sample Blind Test (OOS, last 40%)
    split_idx = max(1, int(len(hist_df) * 0.6))
    is_df = hist_df.iloc[:split_idx]
    oos_df = hist_df.iloc[split_idx:]

    def _summarize_period(sub_p: pd.DataFrame, p_label: str) -> dict[str, Any]:
        if sub_p.empty:
            return {"label": p_label, "total_days": 0}
        act_p = sub_p[(sub_p["position"] != 0) & sub_p["ret_1d_pts"].notna()]
        act_p_dm = _calc_dir_metrics(act_p["strat_1d_pts"].astype(float))
        return {
            "label": p_label,
            "start_date": str(sub_p["trade_date"].iloc[0]),
            "end_date": str(sub_p["trade_date"].iloc[-1]),
            "total_days": int(len(sub_p)),
            "score_mean": round(float(sub_p["hist_score"].mean()), 2),
            "score_median": round(float(sub_p["hist_score"].median()), 2),
            "score_std": round(float(sub_p["hist_score"].std(ddof=0)), 2),
            "bullish": _summarize(sub_p[sub_p["hist_score"] >= 12.0], "bull"),
            "neutral": _summarize(sub_p[(sub_p["hist_score"] > -12.0) & (sub_p["hist_score"] < 12.0)], "neutral"),
            "bearish": _summarize(sub_p[sub_p["hist_score"] <= -12.0], "bear"),
            "extreme_bear": _summarize(sub_p[sub_p["hist_score"] <= -25.0], "bear"),
            "strategy_1d": {
                **act_p_dm,
                "cum_strategy_pts": round(float(sub_p["strat_1d_pts"].sum()), 1),
                "cum_buy_hold_pts": round(float(sub_p["bh_1d_pts"].sum()), 1),
            },
        }

    is_oos_split = {
        "is": _summarize_period(is_df, "樣本內 IS（前 60% 基準觀察）"),
        "oos": _summarize_period(oos_df, "樣本外 OOS（後 40% 嚴格盲測）"),
    }

    # Phase 6 Step 4.3: Five-Pillar Distribution Health Table
    pillar_specs = [
        ("p1", "P1 外資大台月週期水位 (Z20+動能+三大)", 21),
        ("p2", "P2 外資選擇權買賣權 (Z60+動能+背離)", 24),
        ("p3", "P3 台指期十大特定法人", 12),
        ("p4", "P4 散戶反指標 (Z60+極端護欄)", 14),
        ("p5", "P5 現貨法人、月線與融資清洗", 12),
        ("hist_score", "總分 hist_score（P1~P5 歸一化）", 100),
    ]
    pillar_health: list[dict[str, Any]] = []
    for col_k, col_lbl, max_a in pillar_specs:
        s_vals = hist_df[col_k].dropna().astype(float)
        if s_vals.empty:
            continue
        mean_v = round(float(s_vals.mean()), 2)
        med_v = round(float(s_vals.median()), 2)
        std_v = round(float(s_vals.std(ddof=0)), 2)
        p10_v = round(float(np.percentile(s_vals, 10)), 2)
        p90_v = round(float(np.percentile(s_vals, 90)), 2)
        thresh_ok = 6.0 if col_k == "hist_score" else max_a * 0.22
        thresh_warn = 12.0 if col_k == "hist_score" else max_a * 0.35
        if abs(med_v) <= thresh_ok and abs(mean_v) <= thresh_ok:
            status_lbl = "🟢 結構均衡"
        elif abs(med_v) <= thresh_warn and abs(mean_v) <= thresh_warn:
            status_lbl = "🟡 輕微偏斜"
        else:
            status_lbl = "🔴 顯著偏移"
        pillar_health.append(
            {
                "key": col_k,
                "name": col_lbl,
                "max_abs": max_a,
                "mean": mean_v,
                "median": med_v,
                "std": std_v,
                "p10": p10_v,
                "p90": p90_v,
                "status": status_lbl,
            }
        )

    return {
        "available": True,
        "total_days": int(len(hist_df)),
        "start_date": str(hist_df["trade_date"].iloc[0]),
        "end_date": str(hist_df["trade_date"].iloc[-1]),
        "bullish": bull_stats,
        "bearish": bear_stats,
        "neutral": neut_stats,
        "strategy_summary": strategy_summary,
        "regime_split": regime_split,
        "score_buckets": score_buckets,
        "is_oos_split": is_oos_split,
        "pillar_health": pillar_health,
        "history_df": hist_df,
    }


# ---------------------------------------------------------------------------
# 4B. 全維度「強力支撐點位」與「強力壓力（難突破天花板）」預估引擎
# ---------------------------------------------------------------------------

def _cluster_price_zones(
    candidates: list[dict[str, Any]],
    merge_tolerance: float = 190.0,
) -> list[dict[str, Any]]:
    """Merge overlapping support/resistance candidates into confluence zones."""
    if not candidates:
        return []
    ordered = sorted(candidates, key=lambda x: x["price"])
    clusters: list[list[dict[str, Any]]] = [[ordered[0]]]
    for item in ordered[1:]:
        cluster_center = sum(c["price"] * c["weight"] for c in clusters[-1]) / sum(c["weight"] for c in clusters[-1])
        if abs(item["price"] - cluster_center) <= merge_tolerance:
            clusters[-1].append(item)
        else:
            clusters.append([item])

    zones: list[dict[str, Any]] = []
    for cl in clusters:
        tot_w = sum(c["weight"] for c in cl)
        w_price = sum(c["price"] * c["weight"] for c in cl) / tot_w
        # Snap to nearest 10 pts for clean trading levels
        snapped = round(w_price / 10.0) * 10.0
        reasons = []
        for c in sorted(cl, key=lambda x: -x["weight"]):
            if c["reason"] not in reasons:
                reasons.append(c["reason"])
        is_opt_wall = any(c.get("is_opt_wall") for c in cl)
        stars = "★★★ 極強鐵板" if tot_w >= 5.0 else ("★★ 強區間" if tot_w >= 2.8 else "★ 短線參考")
        zones.append(
            {
                "price": snapped,
                "weight": round(tot_w, 2),
                "strength": stars,
                "is_opt_wall": is_opt_wall,
                "reasons": reasons[:3],
                "reason_text": " ＋ ".join(reasons[:3]),
            }
        )
    return zones


def calc_txo_wall_metrics(opt_oi_walls_df: pd.DataFrame | None) -> dict[str, Any]:
    """
    Compute TXO Put/Call OI Ratios (Near-2-Expiries & All Contracts) and Near-Expiry Max Pain Strike
    directly from `taifex_opt_oi_walls` at zero extra API cost.
    """
    if opt_oi_walls_df is None or opt_oi_walls_df.empty:
        return {
            "available": False,
            "wall_date": "",
            "use_near_oi": False,
            "pc_oi_ratio_near_pct": None,
            "pc_oi_ratio_all_pct": None,
            "pc_sentiment": "無資料",
            "max_pain_strike": None,
        }

    wall_date = str(opt_oi_walls_df["trade_date"].max())
    w_latest = opt_oi_walls_df[opt_oi_walls_df["trade_date"] == wall_date].copy()
    if w_latest.empty:
        return {
            "available": False,
            "wall_date": wall_date,
            "use_near_oi": False,
            "pc_oi_ratio_near_pct": None,
            "pc_oi_ratio_all_pct": None,
            "pc_sentiment": "無資料",
            "max_pain_strike": None,
        }

    call_near = int(w_latest.loc[w_latest["option_type"] == "CALL", "near_oi"].sum())
    put_near = int(w_latest.loc[w_latest["option_type"] == "PUT", "near_oi"].sum())
    call_all = int(w_latest.loc[w_latest["option_type"] == "CALL", "oi"].sum())
    put_all = int(w_latest.loc[w_latest["option_type"] == "PUT", "oi"].sum())

    use_near = (call_near + put_near) > 0
    pc_near = round((put_near / call_near) * 100.0, 1) if call_near > 0 else None
    pc_all = round((put_all / call_all) * 100.0, 1) if call_all > 0 else None

    primary_pc = pc_near if pc_near is not None else pc_all
    if primary_pc is None:
        pc_sent = "中性均衡"
    elif primary_pc >= 120.0:
        pc_sent = "偏多支撐（賣 Put 積極 >120%）"
    elif primary_pc <= 90.0:
        pc_sent = "偏空壓抑（賣 Call 積極 <90%）"
    else:
        pc_sent = "多空均衡（90%~120%）"

    # Compute Max Pain using near_oi (fallback to oi if near_oi empty)
    oi_col = "near_oi" if use_near else "oi"
    w_nz = w_latest[w_latest[oi_col] > 0]
    max_pain_strike: int | None = None
    if not w_nz.empty:
        strikes = sorted(int(s) for s in w_nz["strike"].unique())
        calls_arr = w_nz[w_nz["option_type"] == "CALL"][["strike", oi_col]].to_numpy(dtype=float)
        puts_arr = w_nz[w_nz["option_type"] == "PUT"][["strike", oi_col]].to_numpy(dtype=float)
        best_s = strikes[0]
        best_pain = float("inf")
        for s in strikes:
            c_pain = float(np.sum(np.maximum(0.0, s - calls_arr[:, 0]) * calls_arr[:, 1])) if len(calls_arr) else 0.0
            p_pain = float(np.sum(np.maximum(0.0, puts_arr[:, 0] - s) * puts_arr[:, 1])) if len(puts_arr) else 0.0
            tot_pain = c_pain + p_pain
            if tot_pain < best_pain:
                best_pain = tot_pain
                best_s = s
        max_pain_strike = int(best_s)

    return {
        "available": True,
        "wall_date": wall_date,
        "use_near_oi": use_near,
        "pc_oi_ratio_near_pct": pc_near,
        "pc_oi_ratio_all_pct": pc_all,
        "pc_sentiment": pc_sent,
        "max_pain_strike": max_pain_strike,
        "call_near_total": call_near,
        "put_near_total": put_near,
        "call_all_total": call_all,
        "put_all_total": put_all,
    }


def estimate_key_support_resistance(
    master_df: pd.DataFrame,
    opt_oi_walls_df: pd.DataFrame | None = None,
    live_tx_quote: Mapping[str, Any] | None = None,
    macro_bundle: Mapping[str, Any] | None = None,
    wall_mode: str = "near",
) -> dict[str, Any]:
    """
    Synthesize TXO CALL/PUT Strike Max OI Walls (prioritizing near-2-expiry `near_oi` battlefield),
    Foreign VWAP Cost, TX Full MAs (5/10/20/60), TX Full Swing High/Low, Classic Pivot Points,
    and Live US Tech effective move to estimate R2 / R1 / S1 / S2 + P/C Ratio + Max Pain.
    """
    if master_df.empty:
        return {"available": False}

    df = master_df.sort_values("trade_date", ascending=True).reset_index(drop=True)
    latest = df.iloc[-1]
    live_active = live_tx_quote.get("active") if (live_tx_quote and live_tx_quote.get("ok")) else None
    ref_px = float(live_active["last"]) if live_active else float(latest["all_close"])
    day_close = float(latest["front_close"])

    # Technical levels from TX Full (all_high / all_low / all_close) — always computed on FULL non-truncated history!
    closes = df["all_close"].astype(float)
    ma5 = float(closes.tail(5).mean())
    ma10 = float(closes.tail(10).mean())
    ma20 = float(closes.tail(20).mean()) if len(closes) >= 10 else ma10
    ma60 = float(closes.tail(60).mean()) if len(closes) >= 30 else ma20

    high_5d = float(df["all_high"].tail(5).max())
    low_5d = float(df["all_low"].tail(5).min())
    high_20d = float(df["all_high"].tail(20).max())
    low_20d = float(df["all_low"].tail(20).min())
    low_60d = float(df["all_low"].tail(60).min())

    # Classic Pivot Points from latest full session
    h1 = float(latest["all_high"])
    l1 = float(latest["all_low"])
    c1 = float(latest["all_close"])
    pivot = (h1 + l1 + c1) / 3.0
    piv_r1 = 2.0 * pivot - l1
    piv_s1 = 2.0 * pivot - h1
    piv_r2 = pivot + (h1 - l1)
    piv_s2 = pivot - (h1 - l1)

    res_candidates: list[dict[str, Any]] = []
    sup_candidates: list[dict[str, Any]] = []

    def _add_candidate(px: float, weight: float, reason: str, is_opt_wall: bool = False) -> None:
        if px is None or np.isnan(px) or px <= 0:
            return
        if px > ref_px + 70.0 and px <= ref_px + 6000.0:
            res_candidates.append({"price": float(px), "weight": weight, "reason": reason, "is_opt_wall": is_opt_wall})
        elif px < ref_px - 70.0 and px >= ref_px - 6000.0:
            sup_candidates.append({"price": float(px), "weight": weight, "reason": reason, "is_opt_wall": is_opt_wall})

    # 1. TXO Strike Max OI Walls — prioritize near-2-expiry `near_oi` battlefield (fallback to `oi`)
    wall_metrics = calc_txo_wall_metrics(opt_oi_walls_df)
    top_call_walls: list[dict[str, Any]] = []
    top_put_walls: list[dict[str, Any]] = []
    wall_chart_df = pd.DataFrame()
    wall_date = wall_metrics.get("wall_date", "")
    use_near_for_walls = bool(wall_mode == "near" and wall_metrics.get("use_near_oi"))
    oi_col = "near_oi" if use_near_for_walls else "oi"

    if opt_oi_walls_df is not None and not opt_oi_walls_df.empty and wall_date:
        w_latest = opt_oi_walls_df[opt_oi_walls_df["trade_date"] == wall_date].copy()
        wall_chart_df = w_latest[
            (w_latest["strike"] >= ref_px - 4200) & (w_latest["strike"] <= ref_px + 4800)
        ].copy()

        # Resistance CALL walls above current price (sorted by near_oi first when available)
        calls_above = w_latest[
            (w_latest["option_type"] == "CALL") & (w_latest["strike"] > ref_px + 80) & (w_latest[oi_col] > 0)
        ].sort_values(oi_col, ascending=False)
        for rank, r in enumerate(calls_above.head(5).itertuples()):
            w_val = 4.6 if rank == 0 else (3.6 if rank == 1 else 2.6)
            lbl = (
                f"選擇權近月 CALL 壓力牆 (近月 {int(r.near_oi):,}口 / 總 {int(r.oi):,}口)"
                if use_near_for_walls
                else f"選擇權 CALL 壓力牆 ({int(r.oi):,}口)"
            )
            _add_candidate(float(r.strike), w_val, lbl, is_opt_wall=True)
            top_call_walls.append({"strike": int(r.strike), "oi": int(r.oi), "near_oi": int(r.near_oi)})

        # Support PUT walls below current price (sorted by near_oi first when available)
        puts_below = w_latest[
            (w_latest["option_type"] == "PUT") & (w_latest["strike"] < ref_px - 80) & (w_latest[oi_col] > 0)
        ].sort_values(oi_col, ascending=False)
        for rank, r in enumerate(puts_below.head(5).itertuples()):
            w_val = 4.6 if rank == 0 else (3.6 if rank == 1 else 2.6)
            lbl = (
                f"選擇權近月 PUT 支撐地板 (近月 {int(r.near_oi):,}口 / 總 {int(r.oi):,}口)"
                if use_near_for_walls
                else f"選擇權 PUT 支撐地板 ({int(r.oi):,}口)"
            )
            _add_candidate(float(r.strike), w_val, lbl, is_opt_wall=True)
            top_put_walls.append({"strike": int(r.strike), "oi": int(r.oi), "near_oi": int(r.near_oi)})

    # 2. Foreign VWAP holding cost line (handle NaN cleanly)
    vwap_cost = float(latest["avg_cost_vwap"]) if pd.notna(latest.get("avg_cost_vwap")) else np.nan
    if pd.notna(vwap_cost):
        if int(latest["net_oi"]) < -20000 and vwap_cost > ref_px + 100:
            _add_candidate(vwap_cost, 3.8, f"外資大台空單 VWAP 成本線 ({vwap_cost:,.0f})")
        elif int(latest["net_oi"]) > 10000 and vwap_cost < ref_px - 100:
            _add_candidate(vwap_cost, 3.8, f"外資大台多單 VWAP 成本線 ({vwap_cost:,.0f})")

    # 3. Moving Averages & Swing Highs/Lows & Pivots
    _add_candidate(ma5, 1.8, f"5 日均線 ({ma5:,.0f})")
    _add_candidate(ma10, 2.0, f"10 日均線 ({ma10:,.0f})")
    _add_candidate(ma20, 2.7, f"20 日月線 ({ma20:,.0f})")
    _add_candidate(ma60, 2.5, f"60 日季線 ({ma60:,.0f})")
    _add_candidate(high_5d, 2.3, f"近 5 日全盤高點 ({high_5d:,.0f})")
    _add_candidate(low_5d, 2.3, f"近 5 日全盤低點 ({low_5d:,.0f})")
    _add_candidate(high_20d, 3.0, f"近 20 日波段高點 ({high_20d:,.0f})")
    _add_candidate(low_20d, 3.0, f"近 20 日波段低點 ({low_20d:,.0f})")
    _add_candidate(low_60d, 3.2, f"近 60 日鐵板前低 ({low_60d:,.0f})")
    _add_candidate(piv_r1, 1.6, f"樞紐第一壓力 R1 ({piv_r1:,.0f})")
    _add_candidate(piv_r2, 1.9, f"樞紐第二壓力 R2 ({piv_r2:,.0f})")
    _add_candidate(piv_s1, 1.6, f"樞紐第一支撐 S1 ({piv_s1:,.0f})")
    _add_candidate(piv_s2, 1.9, f"樞紐第二支撐 S2 ({piv_s2:,.0f})")

    res_zones = _cluster_price_zones(res_candidates, merge_tolerance=190.0)
    sup_zones = _cluster_price_zones(sup_candidates, merge_tolerance=190.0)

    # Pick R1 (near resistance within +1,800) and R2 (hard ceiling above R1 + 400)
    r1_pool = [z for z in res_zones if ref_px + 80 <= z["price"] <= ref_px + 1800]
    r1 = max(r1_pool, key=lambda z: z["weight"] - (z["price"] - ref_px) / 2500.0) if r1_pool else (
        res_zones[0] if res_zones else {"price": round((ref_px + 500) / 10) * 10, "weight": 1.5, "strength": "★ 參考", "reasons": ["整數關卡"], "reason_text": "整數關卡"}
    )
    r2_pool = [z for z in res_zones if z["price"] >= r1["price"] + 450]
    r2 = max(r2_pool, key=lambda z: z["weight"] + (1.2 if z.get("is_opt_wall") else 0.0)) if r2_pool else (
        {"price": round((r1["price"] + 1000) / 10) * 10, "weight": 2.0, "strength": "★★ 強區間", "reasons": ["外資成本／波段高壓區"], "reason_text": "外資成本／波段高壓區"}
    )

    # Pick S1 (near support within -1,200) and S2 (hard floor below S1 - 450)
    s1_pool = [z for z in sup_zones if ref_px - 1200 <= z["price"] <= ref_px - 80]
    s1 = max(s1_pool, key=lambda z: z["weight"] - (ref_px - z["price"]) / 2500.0) if s1_pool else (
        sup_zones[-1] if sup_zones else {"price": round((ref_px - 500) / 10) * 10, "weight": 1.5, "strength": "★ 參考", "reasons": ["整數關卡"], "reason_text": "整數關卡"}
    )
    s2_pool = [z for z in sup_zones if z["price"] <= s1["price"] - 450]
    s2 = max(s2_pool, key=lambda z: z["weight"] + (1.2 if z.get("is_opt_wall") else 0.0)) if s2_pool else (
        {"price": round((s1["price"] - 1000) / 10) * 10, "weight": 2.0, "strength": "★★ 強區間", "reasons": ["波段前低防守區"], "reason_text": "波段前低防守區"}
    )

    is_sp_trap = bool(latest.get("put_sp_val_flip")) if pd.notna(latest.get("put_sp_val_flip")) else False

    def _enrich(zone: dict[str, Any], role: str) -> dict[str, Any]:
        px = float(zone["price"])
        dist = round(px - ref_px, 0)
        dist_pct = round((dist / ref_px) * 100.0, 2) if ref_px else 0.0
        extra_warn = ""
        if role == "S1" and is_sp_trap:
            extra_warn = "（⚠️ 外資賣 Put 金額翻正，若帶量跌破恐加速下測強力地板！）"
        elif role == "R2":
            extra_warn = "（多指標與莊家天花板共振，沒有外資大回補極難一次站上）"
        return {
            **zone,
            "dist_pts": dist,
            "dist_pct": dist_pct,
            "plain_note": f"{zone['reason_text']}{extra_warn}",
        }

    # Live US Pre-Market implied opening shock estimate
    premarket_implied_px = None
    premarket_implied_pts = None
    if macro_bundle and macro_bundle.get("tech_avg_pct") is not None:
        tech_avg = float(macro_bundle["tech_avg_pct"])
        # Empirical Taiwan TX beta vs US semi/AI tech basket (~0.55 conservative)
        implied_pts = round(day_close * (tech_avg / 100.0) * 0.55, 0)
        premarket_implied_pts = implied_pts
        premarket_implied_px = round((day_close + implied_pts) / 10.0) * 10.0

    return {
        "available": True,
        "ref_price": round(ref_px, 1),
        "wall_date": wall_date,
        "wall_mode_used": "near" if use_near_for_walls else "all",
        "R2": _enrich(r2, "R2"),
        "R1": _enrich(r1, "R1"),
        "S1": _enrich(s1, "S1"),
        "S2": _enrich(s2, "S2"),
        "ma5": round(ma5, 1),
        "ma20": round(ma20, 1),
        "ma60": round(ma60, 1),
        "premarket_implied_px": premarket_implied_px,
        "premarket_implied_pts": premarket_implied_pts,
        "pc_oi_ratio_near_pct": wall_metrics.get("pc_oi_ratio_near_pct"),
        "pc_oi_ratio_all_pct": wall_metrics.get("pc_oi_ratio_all_pct"),
        "pc_sentiment": wall_metrics.get("pc_sentiment", ""),
        "max_pain_strike": wall_metrics.get("max_pain_strike"),
        "top_call_walls": top_call_walls[:4],
        "top_put_walls": top_put_walls[:4],
        "wall_chart_df": wall_chart_df,
    }


# ---------------------------------------------------------------------------
# 5. Master Cockpit Dataset Assembler
# ---------------------------------------------------------------------------

def build_master_cockpit_frame(
    dataset: Mapping[str, pd.DataFrame],
    cost_start_date: str | None = None,
) -> pd.DataFrame:
    """
    Combine TAIFEX institutional futures, TX/MTX/TMF daily quotes (Full & Day),
    Foreign TXO Options CALL/PUT, Top-10 Large Traders, TWSE TAIEX spot,
    TWSE institutional spot, and TWSE margin balances into one daily DataFrame.
    """
    inst_fut = dataset.get("inst_fut", pd.DataFrame())
    inst_opt = dataset.get("inst_opt", pd.DataFrame())
    large_traders = dataset.get("large_traders", pd.DataFrame())
    fut_daily = dataset.get("fut_daily", pd.DataFrame())
    spot_daily = dataset.get("spot_daily", pd.DataFrame())
    inst_spot = dataset.get("inst_spot", pd.DataFrame())
    margin_daily = dataset.get("margin_daily", pd.DataFrame())

    tx_dual = calc_foreign_cost_dual(inst_fut, fut_daily, multiplier=200, cost_start_date=cost_start_date)
    if tx_dual.empty:
        return pd.DataFrame()

    master = tx_dual.copy()

    # Join TX Trust / Dealer / Three-Institutional Total Net OI (eliminates chronic foreign-short bias)
    if not inst_fut.empty:
        tx_all_inst = inst_fut[inst_fut["product_code"] == "TX"]
        if not tx_all_inst.empty:
            tx_piv = (
                tx_all_inst.pivot_table(
                    index="trade_date",
                    columns="investor_code",
                    values="net_oi",
                    aggfunc="sum",
                    fill_value=0,
                )
                .reset_index()
                .sort_values("trade_date", ascending=True)
            )
            for col in ("foreign", "trust", "dealer"):
                if col not in tx_piv.columns:
                    tx_piv[col] = 0
            tx_piv["tx_trust_net_oi"] = tx_piv["trust"].astype(int)
            tx_piv["tx_dealer_net_oi"] = tx_piv["dealer"].astype(int)
            tx_piv["tx_inst_total_net_oi"] = (tx_piv["foreign"] + tx_piv["trust"] + tx_piv["dealer"]).astype(int)
            tx_piv["tx_trust_net_chg"] = tx_piv["tx_trust_net_oi"].diff().fillna(0).astype(int)
            tx_piv["tx_dealer_net_chg"] = tx_piv["tx_dealer_net_oi"].diff().fillna(0).astype(int)
            tx_piv["tx_inst_total_net_chg"] = tx_piv["tx_inst_total_net_oi"].diff().fillna(0).astype(int)
            master = pd.merge(
                master,
                tx_piv[
                    [
                        "trade_date",
                        "tx_trust_net_oi",
                        "tx_dealer_net_oi",
                        "tx_inst_total_net_oi",
                        "tx_trust_net_chg",
                        "tx_dealer_net_chg",
                        "tx_inst_total_net_chg",
                    ]
                ],
                on="trade_date",
                how="left",
            )

    # Join Foreign TXO Options CALL & PUT analytics + Dealer (莊家) Options analytics
    opt_df = calc_foreign_options_metrics(inst_opt)
    if not opt_df.empty:
        master = pd.merge(master, opt_df, on="trade_date", how="left")

    dealer_opt_df = calc_dealer_options_metrics(inst_opt)
    if not dealer_opt_df.empty:
        master = pd.merge(master, dealer_opt_df, on="trade_date", how="left")

    # Join Top-10 Large Traders (with daily change)
    if not large_traders.empty:
        lt = large_traders.sort_values("trade_date", ascending=True).copy()
        lt["top10_near_chg"] = lt["top10_near_net"].diff().fillna(0).astype(int)
        lt["spec_near_chg"] = lt["spec_near_net"].diff().fillna(0).astype(int)
        lt["nonspec_near_chg"] = lt["nonspec_near_net"].diff().fillna(0).astype(int)
        lt["top10_all_chg"] = lt["top10_all_net"].diff().fillna(0).astype(int)
        lt["spec_all_chg"] = lt["spec_all_net"].diff().fillna(0).astype(int)
        lt["nonspec_all_chg"] = lt["nonspec_all_net"].diff().fillna(0).astype(int)
        lt["top10_far_chg"] = lt["top10_far_net"].diff().fillna(0).astype(int)
        lt["spec_far_chg"] = lt["spec_far_net"].diff().fillna(0).astype(int)
        lt["nonspec_far_chg"] = lt["nonspec_far_net"].diff().fillna(0).astype(int)
        master = pd.merge(master, lt, on="trade_date", how="left")

    # Join MTX and TMF retail ratios (and daily foreign MTX/TMF changes)
    mtx_df = calc_retail_long_short_ratio(inst_fut, fut_daily, "MTX")
    if not mtx_df.empty:
        mtx_df["mtx_foreign_net_chg"] = mtx_df["mtx_foreign_net_oi"].diff().fillna(0).astype(int)
        master = pd.merge(master, mtx_df, on="trade_date", how="left")

    tmf_df = calc_retail_long_short_ratio(inst_fut, fut_daily, "TMF")
    if not tmf_df.empty:
        tmf_df["tmf_foreign_net_chg"] = tmf_df["tmf_foreign_net_oi"].diff().fillna(0).astype(int)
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

    # Join TWSE margin balance (forward-filled onto pending latest day before ~21:00 CST)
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

    master = master.sort_values("trade_date", ascending=True).reset_index(drop=True).copy()
    if "foreign_oi_3d_chg" not in master.columns:
        master["foreign_oi_3d_chg"] = master["net_oi"] - master["net_oi"].shift(3)
    if "foreign_oi_5d_chg" not in master.columns:
        master["foreign_oi_5d_chg"] = master["net_oi"] - master["net_oi"].shift(5)

    # Strictly causal rolling Z-Scores & relative baseline features (Phase 6 Step 2, zero look-ahead)
    derived_cols: dict[str, Any] = {}
    derived_cols["foreign_oi_z60"] = _rolling_zscore(master["net_oi"], window=60, min_periods=10)
    derived_cols["foreign_oi_z20"] = _rolling_zscore(master["net_oi"], window=20, min_periods=10)

    if "tx_inst_total_net_oi" in master.columns:
        derived_cols["inst_total_z60"] = _rolling_zscore(master["tx_inst_total_net_oi"], window=60, min_periods=15)
        derived_cols["tx_inst_total_3d_chg"] = master["tx_inst_total_net_oi"] - master["tx_inst_total_net_oi"].shift(3)
        derived_cols["tx_inst_total_5d_chg"] = master["tx_inst_total_net_oi"] - master["tx_inst_total_net_oi"].shift(5)
    else:
        derived_cols["inst_total_z60"] = np.nan
        derived_cols["tx_inst_total_3d_chg"] = np.nan
        derived_cols["tx_inst_total_5d_chg"] = np.nan

    if "opt_net_bull_val_b" in master.columns:
        derived_cols["opt_bull_val_z60"] = _rolling_zscore(master["opt_net_bull_val_b"], window=60, min_periods=15)
    else:
        derived_cols["opt_bull_val_z60"] = np.nan
    if "call_net_val_chg_b" in master.columns and "put_net_val_chg_b" in master.columns:
        derived_cols["opt_bull_val_chg_b"] = (
            master["call_net_val_chg_b"].fillna(0.0) - master["put_net_val_chg_b"].fillna(0.0)
        ).round(2)
    else:
        derived_cols["opt_bull_val_chg_b"] = np.nan

    # Retail combined counter-indicator & causal 60d rolling Z-Score
    tmf_s = (
        master["tmf_retail_ratio_pct"].astype(float)
        if "tmf_retail_ratio_pct" in master.columns
        else pd.Series(np.nan, index=master.index)
    )
    mtx_s = (
        master["mtx_retail_ratio_pct"].astype(float)
        if "mtx_retail_ratio_pct" in master.columns
        else pd.Series(np.nan, index=master.index)
    )
    both_na = tmf_s.isna() & mtx_s.isna()
    combo_retail_s = pd.Series(
        np.where(
            both_na,
            np.nan,
            tmf_s.fillna(mtx_s).fillna(0.0) * 0.65 + mtx_s.fillna(tmf_s).fillna(0.0) * 0.35,
        ),
        index=master.index,
    ).round(2)
    derived_cols["combo_retail_pct"] = combo_retail_s
    derived_cols["retail_z60"] = _rolling_zscore(combo_retail_s, window=60, min_periods=15)

    # Causal TX Full 20-day Moving Average & regime flag (used for both scoring context & tactical guardrail)
    tx_close_s = master["all_close"].astype(float)
    tx_ma20_s = tx_close_s.rolling(window=20, min_periods=10).mean().round(2)
    derived_cols["tx_ma20"] = tx_ma20_s
    derived_cols["tx_bias_20d_pct"] = np.where(
        tx_ma20_s > 0,
        (tx_close_s - tx_ma20_s) / tx_ma20_s * 100.0,
        np.nan,
    ).round(2)
    derived_cols["above_tx_ma20"] = tx_close_s >= tx_ma20_s.fillna(tx_close_s)

    # Foreign total TX-equivalent Net OI = TX + MTX/4 + TMF/20
    mtx_f = master["mtx_foreign_net_oi"].fillna(0.0).astype(float) if "mtx_foreign_net_oi" in master.columns else 0.0
    tmf_f = master["tmf_foreign_net_oi"].fillna(0.0).astype(float) if "tmf_foreign_net_oi" in master.columns else 0.0
    derived_cols["foreign_tx_equiv_oi"] = (master["net_oi"].astype(float) + mtx_f / 4.0 + tmf_f / 20.0).round(0).astype(int)

    # Front vs Next contract rollover spread & automatic monthly settlement/rollover day flag
    derived_cols["roll_spread_pts"] = (master["next_close"].astype(float) - master["front_close"].astype(float)).round(1)
    derived_cols["is_rollover_day"] = (
        master["front_month"].shift(-1).notna() & (master["front_month"] != master["front_month"].shift(-1))
    )

    master = pd.concat([master, pd.DataFrame(derived_cols, index=master.index)], axis=1)
    return master
