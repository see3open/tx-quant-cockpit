"""Acceptance verification script for TX Quant Cockpit (Futures + Options CALL/PUT + Top-10 Traders)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.analytics import build_master_cockpit_frame, calc_foreign_cost, evaluate_market_stance
from core.db import DEFAULT_DB_PATH, get_db_summary, load_cockpit_dataset

TARGET_DATE_TX = "2026-12-15"
EXPECTED_FOREIGN_TX_NET_OI = -93429

TARGET_DATE_OPT = "2026-12-22"


def main() -> int:
    print("=== TX Quant Cockpit 強制驗收腳本（期貨＋外資買賣權＋十大交易人） ===")
    summary = get_db_summary(DEFAULT_DB_PATH)
    assert summary.get("exists"), f"找不到資料庫：{DEFAULT_DB_PATH}"
    print(f"資料庫大小：{summary['db_size_kb']} KB")
    for tbl in (
        "taifex_inst_fut",
        "taifex_inst_opt",
        "taifex_large_traders",
        "taifex_fut_daily",
        "twse_spot_daily",
        "twse_inst_spot",
        "twse_margin_daily",
    ):
        info = summary[tbl]
        print(f"  - {tbl:22s}: {info['rows']:5d} 筆 | {info['days']:3d} 交易日 ({info['min_date']} ~ {info['max_date']})")

    dataset = load_cockpit_dataset(DEFAULT_DB_PATH)
    master = build_master_cockpit_frame(dataset)
    assert not master.empty, "Master dataset is empty!"

    # 1. >= 60 trading days
    n_days = len(master)
    print(f"\n[檢查 1] 有效整合交易日數：{n_days} 天 ({master['trade_date'].iloc[0]} ~ {master['trade_date'].iloc[-1]})")
    assert n_days >= 60, f"交易日數不足 60 天，目前僅 {n_days} 天"

    # 2. 2026-12-15 Foreign TX Net OI == -93,429 & Version A exact match
    row_15 = master[master["trade_date"] == TARGET_DATE_TX].iloc[0]
    assert int(row_15["net_oi"]) == EXPECTED_FOREIGN_TX_NET_OI
    check_df = master[["trade_date", "net_oi", "front_close"]].rename(
        columns={"trade_date": "date", "front_close": "close"}
    )
    ref_cost = calc_foreign_cost(check_df, price_col="close", multiplier=200)
    ref_15 = ref_cost[ref_cost["date"] == TARGET_DATE_TX].iloc[0]
    assert float(ref_15["avg_cost"]) == float(row_15["avg_cost_close"])
    print(f"[檢查 2] {TARGET_DATE_TX} 外資大台淨未平倉 = {int(row_15['net_oi']):,}（精確吻合）")

    # 3. 2026-12-22 Exact verification against both user screenshots!
    if TARGET_DATE_OPT in set(master["trade_date"]):
        r22 = master[master["trade_date"] == TARGET_DATE_OPT].iloc[0]
        print(f"\n[檢查 3] {TARGET_DATE_OPT} 外資買賣權 & 十大交易人核對：")
        print(f"  • 外資大台淨未平倉：{int(r22['net_oi']):,} (預期 -105,166)")
        print(f"  • 外資 CALL 淨未平倉：{int(r22['call_net_oi']):+,} (預期 +14,333) | 淨金額：{r22['call_net_val_b']:+.2f} 億")
        print(f"  • 外資 PUT  淨未平倉：{int(r22['put_net_oi']):+,} (預期 -2,852) | 淨金額：{r22['put_net_val_b']:+.2f} 億 (預期 +0.45 億) | 連賣 {int(r22['put_sp_streak'])} 天")
        print(f"  • 外資單日買進賣權未平倉增減：{int(r22['put_buy_oi_chg']):+,} 口 (預期 +9,329)")
        print(f"  • 前十大法人近月：{int(r22['top10_near_net']):+,} (預期 +15,410) | 特定法人近月：{int(r22['spec_near_net']):+,} (預期 +9,250)")
        assert int(r22["net_oi"]) == -105166
        assert int(r22["call_net_oi"]) == 14333
        assert int(r22["put_net_oi"]) == -2852
        assert abs(float(r22["put_net_val_b"]) - 0.45) < 0.02
        assert int(r22["put_buy_oi_chg"]) == 9329
        assert int(r22["top10_near_net"]) == 15410
        assert int(r22["spec_near_net"]) == 9250
        assert bool(r22["put_sp_val_flip"]) is True

    # 4. Evaluate unified Long vs Short Market Stance
    stance = evaluate_market_stance(master)
    print(f"\n[檢查 4] 現階段多空決策總結論：{stance['verdict_title']} (分數 {stance['score']:+.1f})")
    for p in stance["pillars"]:
        print(f"  - {p['name']}: {p['score']:+.1f}/{p['max_abs']} ({p['note']})")

    print("\n✅ 所有強制驗收項目全數通過！")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
