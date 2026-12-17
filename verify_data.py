"""Acceptance verification script for TX Quant Cockpit."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.analytics import (
    DEFAULT_MARGIN_SPECS,
    build_master_cockpit_frame,
    calc_foreign_cost,
    calc_pyramid_risk,
    evaluate_dip_safety_row,
)
from core.db import DEFAULT_DB_PATH, get_db_summary, load_cockpit_dataset

TARGET_DATE = "2026-12-15"
EXPECTED_FOREIGN_TX_NET_OI = -93429


def main() -> int:
    print("=== TX Quant Cockpit 強制驗收腳本 ===")
    summary = get_db_summary(DEFAULT_DB_PATH)
    assert summary.get("exists"), f"找不到資料庫：{DEFAULT_DB_PATH}"
    print(f"資料庫大小：{summary['db_size_kb']} KB")
    for tbl in ("taifex_inst_fut", "taifex_fut_daily", "twse_spot_daily", "twse_inst_spot", "twse_margin_daily"):
        info = summary[tbl]
        print(f"  - {tbl:20s}: {info['rows']:5d} 筆 | {info['days']:3d} 交易日 ({info['min_date']} ~ {info['max_date']})")

    dataset = load_cockpit_dataset(DEFAULT_DB_PATH)
    master = build_master_cockpit_frame(dataset)
    assert not master.empty, "Master dataset is empty!"

    # 1. At least 60 trading days covering up to 2026-12-15
    n_days = len(master)
    print(f"\n[檢查 1] 有效整合交易日數：{n_days} 天 ({master['trade_date'].iloc[0]} ~ {master['trade_date'].iloc[-1]})")
    assert n_days >= 60, f"交易日數不足 60 天，目前僅 {n_days} 天"
    assert TARGET_DATE in set(master["trade_date"]), f"缺少目標日期 {TARGET_DATE}"

    # 2. Exact check: 2026/12/15 foreign TX net OI == -93,429
    row_target = master[master["trade_date"] == TARGET_DATE].iloc[0]
    actual_net_oi = int(row_target["net_oi"])
    print(f"[檢查 2] {TARGET_DATE} 外資臺股期貨未平倉淨口數 = {actual_net_oi:,} (預期 {EXPECTED_FOREIGN_TX_NET_OI:,})")
    assert actual_net_oi == EXPECTED_FOREIGN_TX_NET_OI, (
        f"外資未平倉淨口數不符！實際={actual_net_oi}, 預期={EXPECTED_FOREIGN_TX_NET_OI}"
    )

    # 3. Verify core analytics columns & standalone calc_foreign_cost match
    check_df = master[["trade_date", "net_oi", "front_close"]].rename(
        columns={"trade_date": "date", "front_close": "close"}
    )
    ref_cost = calc_foreign_cost(check_df, price_col="close", multiplier=200)
    ref_target = ref_cost[ref_cost["date"] == TARGET_DATE].iloc[0]
    assert float(ref_target["avg_cost"]) == float(row_target["avg_cost_close"]), "Version A cost mismatch!"

    print(f"\n[檢查 3] {TARGET_DATE} 量化核心指標核對：")
    print(f"  • 台指近月 ({row_target['front_month']}) 收盤：{row_target['front_close']:,.0f} | 次月 ({row_target['next_month']}) 收盤：{row_target['next_close']:,.0f}")
    print(f"  • 加權指數收盤：{row_target['taiex_close']:,.2f} | 正逆價差：{row_target['basis_pts']:+.2f} 點")
    print(f"  • 外資成本(版本A 收盤加權)：{row_target['avg_cost_close']:,.2f} | 緩衝：{row_target['buffer_pts_close']:+.2f} 點 | 未實現：{row_target['unrealized_billion_close']:+.2f} 億 | 已實現：{row_target['realized_billion_close']:+.2f} 億")
    print(f"  • 外資成本(版本B 真實VWAP)：{row_target['avg_cost_vwap']:,.2f} | 緩衝：{row_target['buffer_pts_vwap']:+.2f} 點 | 未實現：{row_target['unrealized_billion_vwap']:+.2f} 億 | 已實現：{row_target['realized_billion_vwap']:+.2f} 億")
    print(f"  • 微台(TMF)散戶多空比：{row_target['tmf_retail_ratio_pct']:+.2f}% (散戶淨口數 {int(row_target['tmf_retail_net_oi']):+,} / 全市場OI {int(row_target['tmf_total_oi']):,})")
    print(f"  • 小台(MTX)散戶多空比：{row_target['mtx_retail_ratio_pct']:+.2f}% (散戶淨口數 {int(row_target['mtx_retail_net_oi']):+,} / 全市場OI {int(row_target['mtx_total_oi']):,})")
    print(f"  • 大盤融資餘額：{row_target['margin_balance_billion']:,.2f} 億 (近5日 {row_target['margin_5d_chg_pct']:+.2f}%)")

    ev = evaluate_dip_safety_row(
        bias_pct=row_target["taiex_bias_20d_pct"],
        margin_5d_pct=row_target["margin_5d_chg_pct"],
        tmf_ratio_pct=row_target["tmf_retail_ratio_pct"],
        foreign_oi_3d_chg=row_target["foreign_oi_3d_chg"],
    )
    print(f"  • 左側抄底安全評分：{ev['score_total']:.1f} / 100 ({ev['signal_label']})")
    for b in ev["breakdown"]:
        print(f"      - {b['factor']}: {b['raw_value']} -> {b['score']}/{b['max_score']} ({b['note']})")

    # 4. Verify Pyramid Margin & Liquidation Stress Calculator
    sample_orders = [
        {"contract": "TMF", "price": 35300, "qty": 2, "direction": "多"},
        {"contract": "TMF", "price": 34300, "qty": 3, "direction": "多"},
        {"contract": "TMF", "price": 33500, "qty": 5, "direction": "多"},
    ]
    risk = calc_pyramid_risk(
        account_capital=1_000_000,
        orders=sample_orders,
        margin_specs=DEFAULT_MARGIN_SPECS,
        reference_price=float(row_target["front_close"]),
    )
    assert risk["valid"], "Pyramid risk calc failed!"
    print(f"\n[檢查 4] 金字塔風控計算機試算 (100萬資金 / 10口微台 35300/34300/33500)：")
    print(f"  • 綜合均價：{risk['avg_entry_price']:,.2f} | 名目價值：{risk['total_notional']:,.0f} | 實際槓桿：{risk['actual_leverage']:.2f}x")
    print(f"  • 盤後追繳點位：{risk['margin_call_price']:,.1f} | 盤中25%砍倉點位：{risk['liquidation_price']:,.1f}")
    assert risk["liquidation_price"] < risk["margin_call_price"] < risk["avg_entry_price"]

    print("\n✅ 所有強制驗收項目全數通過！")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
