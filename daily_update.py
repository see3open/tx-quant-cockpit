"""Standalone CLI for daily incremental updates, optional Gemini AI brief, and Telegram push.

Usage:
    python daily_update.py
    python daily_update.py --days 60 --ai-brief --checkpoint
    python daily_update.py --telegram
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import requests

# Ensure workspace root is importable when invoked from any cwd
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.ai_analyst import DEFAULT_GEMINI_MODEL, generate_daily_ai_brief, resolve_gemini_api_key
from core.analytics import build_master_cockpit_frame, evaluate_dip_safety_row
from core.db import DEFAULT_DB_PATH, checkpoint_db, load_cockpit_dataset, save_ai_brief
from core.fetcher import sync_market_data


def _fmt(val, fmt: str = ",.2f", fallback: str = "待公布") -> str:
    if val is None or pd.isna(val):
        return fallback
    return f"{float(val):{fmt}}"


def format_daily_report(master_df) -> str:
    """Build a concise Chinese daily cockpit brief from the latest trading day."""
    if master_df.empty:
        return "[TX Quant Cockpit] 尚無可用市場資料。"

    row = master_df.iloc[-1]
    ev = evaluate_dip_safety_row(
        bias_pct=row.get("taiex_bias_20d_pct"),
        margin_5d_pct=row.get("margin_5d_chg_pct"),
        tmf_ratio_pct=row.get("tmf_retail_ratio_pct"),
        foreign_oi_3d_chg=row.get("foreign_oi_3d_chg"),
    )

    mg_bal = _fmt(row.get("margin_balance_billion"), ",.2f", "待公布")
    mg_chg = _fmt(row.get("margin_change_billion"), "+.2f", "-")
    mg_5d = _fmt(row.get("margin_5d_chg_pct"), "+.2f", "-")
    mg_date_note = f" (截至{row.get('margin_as_of_date')})" if row.get("margin_is_pending") else ""

    lines = [
        f"📊 TX Quant Cockpit 日報 ({row['trade_date']})",
        "━━━━━━━━━━━━━━━━━━━━",
        f"• 台指期全 ({row['front_month']})：開 {_fmt(row.get('all_open'), ',.0f')} / 高 {_fmt(row.get('all_high'), ',.0f')} / 低 {_fmt(row.get('all_low'), ',.0f')} / 收 {_fmt(row['front_close'], ',.0f')} (全量 {int(row.get('all_volume') or 0):,})",
        f"• 加權指數：{_fmt(row['taiex_close'])} | 正逆價差：{_fmt(row['basis_pts'], '+.2f')} 點",
        f"• 外資大台淨未平倉：{int(row['net_oi']):+,} 口 (單日 {int(row['net_oi_change']):+,} / 近3日 {_fmt(row.get('foreign_oi_3d_chg'), '+,.0f')})",
        f"• 外資成本(收盤加權)：{_fmt(row['avg_cost_close'])} (緩衝 {_fmt(row['buffer_pts_close'], '+.1f')} 點 | 未實現 {_fmt(row['unrealized_billion_close'], '+.2f')} 億)",
        f"• 外資成本(真實VWAP)：{_fmt(row['avg_cost_vwap'])} (緩衝 {_fmt(row['buffer_pts_vwap'], '+.1f')} 點 | 未實現 {_fmt(row['unrealized_billion_vwap'], '+.2f')} 億)",
        f"• 微台(TMF)散戶多空比：{_fmt(row['tmf_retail_ratio_pct'], '+.2f')}% ({int(row['tmf_retail_net_oi']):+,} 口 / 總OI {int(row['tmf_total_oi']):,})",
        f"• 小台(MTX)散戶多空比：{_fmt(row['mtx_retail_ratio_pct'], '+.2f')}% ({int(row['mtx_retail_net_oi']):+,} 口 / 總OI {int(row['mtx_total_oi']):,})",
        f"• 融資餘額{mg_date_note}：{mg_bal} 億元 (單日 {mg_chg} 億 | 近5日清洗 {mg_5d}%)",
        f"• 左側抄底安全評分：{ev['score_total']:.1f} / 100【{ev['signal_label']}】",
    ]
    return "\n".join(lines)


def send_telegram_message(text: str, bot_token: str, chat_id: str) -> bool:
    """Send text alert via Telegram Bot API."""
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    resp = requests.post(
        url,
        json={"chat_id": chat_id, "text": text, "disable_web_page_preview": True},
        timeout=20,
    )
    resp.raise_for_status()
    data = resp.json()
    return bool(data.get("ok"))


def main() -> int:
    parser = argparse.ArgumentParser(description="TX Quant Cockpit 每日官方資料增量更新與推播")
    parser.add_argument("--days", type=int, default=60, help="最少涵蓋交易日數（預設 60）")
    parser.add_argument("--end-date", type=str, default=None, help="結束日期 YYYY-MM-DD（預設今天）")
    parser.add_argument("--db", type=str, default=str(DEFAULT_DB_PATH), help="SQLite 資料庫路徑")
    parser.add_argument("--ai-brief", action="store_true", help="同步後使用 Gemini API 預生成當日 AI 戰報並寫入快取")
    parser.add_argument("--ai-model", type=str, default=DEFAULT_GEMINI_MODEL, help="Gemini 模型名稱")
    parser.add_argument("--checkpoint", action="store_true", help="結束前執行 SQLite WAL checkpoint（適合 Git 自動提交）")
    parser.add_argument("--telegram", action="store_true", help="更新完成後推播至 Telegram")
    parser.add_argument("--bot-token", type=str, default=os.getenv("TELEGRAM_BOT_TOKEN", ""), help="Telegram Bot Token")
    parser.add_argument("--chat-id", type=str, default=os.getenv("TELEGRAM_CHAT_ID", ""), help="Telegram Chat ID")
    args = parser.parse_args()

    end_dt = date.fromisoformat(args.end_date) if args.end_date else date.today()
    print(f"[{datetime.now().strftime('%H:%M:%S')}] 開始執行增量更新（目標 >= {args.days} 交易日，截至 {end_dt}）...")

    stats = sync_market_data(
        target_trading_days=args.days,
        end_dt=end_dt,
        db_path=args.db,
        progress_cb=lambda m: print(f"  {m}", flush=True),
    )

    if stats.get("errors"):
        print("\n[警示] 同步過程中出現以下非致命訊息：")
        for err in stats["errors"]:
            print(f"  - {err}")

    dataset = load_cockpit_dataset(args.db)
    master = build_master_cockpit_frame(dataset)
    report = format_daily_report(master)
    print("\n" + report + "\n")

    if args.ai_brief and not master.empty:
        api_key = resolve_gemini_api_key()
        if not api_key:
            print("[AI 戰報略過] 未設定 GEMINI_API_KEY。")
        else:
            try:
                print(f"[Gemini] 優先使用 {DEFAULT_GEMINI_MODEL} + 即時美股/新聞/台指夜盤 產生當日 AI 盤後戰報...")
                latest = master.iloc[-1]
                ev = evaluate_dip_safety_row(
                    bias_pct=latest.get("taiex_bias_20d_pct"),
                    margin_5d_pct=latest.get("margin_5d_chg_pct"),
                    tmf_ratio_pct=latest.get("tmf_retail_ratio_pct"),
                    foreign_oi_3d_chg=latest.get("foreign_oi_3d_chg"),
                )
                ai_res = generate_daily_ai_brief(
                    master,
                    ev,
                    api_key=api_key,
                )
                save_ai_brief(
                    trade_date=ai_res["trade_date"],
                    model=ai_res["model"],
                    markdown=ai_res["markdown"],
                    queries_json=ai_res["queries_json"],
                    sources_json=ai_res["sources_json"],
                    interaction_id=ai_res["interaction_id"],
                    db_path=args.db,
                )
                print(f"[Gemini] AI 戰報已寫入快取（引用 {len(ai_res['sources'])} 筆來源）。")
            except Exception as exc:  # noqa: BLE001
                print(f"[Gemini 警示] AI 戰報生成失敗（不影響主資料同步）：{exc}")

    if args.checkpoint:
        checkpoint_db(args.db)
        print("[SQLite] WAL checkpoint 完成。")

    if args.telegram:
        if not args.bot_token or not args.chat_id:
            print("[Telegram 略過] 請設定環境變數 TELEGRAM_BOT_TOKEN 與 TELEGRAM_CHAT_ID，或透過參數傳入。")
        else:
            ok = send_telegram_message(report, args.bot_token, args.chat_id)
            print(f"[Telegram] 推播{'成功' if ok else '失敗'}。")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
