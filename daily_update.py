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

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.ai_analyst import DEFAULT_GEMINI_MODEL, generate_daily_ai_brief, resolve_gemini_api_key
from core.analytics import build_master_cockpit_frame, estimate_key_support_resistance, evaluate_market_stance
from core.db import DEFAULT_DB_PATH, checkpoint_db, load_cockpit_dataset, save_ai_brief
from core.fetcher import TZ_TAIPEI, fetch_taifex_live_tx_quote, sync_market_data
from core.us_market import fetch_live_macro_bundle


def _fmt(val, fmt: str = ",.2f", fallback: str = "—") -> str:
    if val is None or pd.isna(val):
        return fallback
    return f"{float(val):{fmt}}"


def _fmt_i(val, signed: bool = False, fallback: str = "N/A") -> str:
    if val is None or pd.isna(val):
        return fallback
    return f"{int(round(float(val))):+,}" if signed else f"{int(round(float(val))):,}"


def format_daily_report(master_df, stance: dict) -> str:
    """Build a concise Chinese daily Long/Short verdict brief."""
    if master_df.empty:
        return "[TX Quant Cockpit] 尚無可用市場資料。"

    row = master_df.iloc[-1]
    mg_bal = _fmt(row.get("margin_balance_billion"), ",.2f", "待公布")
    mg_chg = _fmt(row.get("margin_change_billion"), "+.2f", "-")
    mg_5d = _fmt(row.get("margin_5d_chg_pct"), "+.2f", "-")
    mg_date_note = f" (截至{row.get('margin_as_of_date')})" if row.get("margin_is_pending") else ""

    lines = [
        f"📊 TX Quant Cockpit 多空決策日報 ({row['trade_date']})",
        "━━━━━━━━━━━━━━━━━━━━",
        f"🎯 {stance['verdict_title']}（綜合分數 {stance['score']:+.1f} / ±100）",
        f"• 台指期全 ({row['front_month']})：開 {_fmt(row.get('all_open'), ',.0f')} / 高 {_fmt(row.get('all_high'), ',.0f')} / 低 {_fmt(row.get('all_low'), ',.0f')} / 收 {_fmt(row['front_close'], ',.0f')} (全量 {int(row.get('all_volume') or 0):,})",
        f"• 外資大台淨未平倉：{_fmt_i(row['net_oi'], True)} 口 (單日 {_fmt_i(row['net_oi_change'], True)} | VWAP成本 {_fmt(row['avg_cost_vwap'])})",
        f"• 外資選擇權 CALL：{_fmt_i(row.get('call_net_oi'), True)} 口 (日 {_fmt_i(row.get('call_net_oi_chg'), True)} | 淨金額 {_fmt(row.get('call_net_val_b'), '+.2f')} 億)",
        f"• 外資選擇權 PUT ：{_fmt_i(row.get('put_net_oi'), True)} 口 (日 {_fmt_i(row.get('put_net_oi_chg'), True)} | 淨金額 {_fmt(row.get('put_net_val_b'), '+.2f')} 億 | 買Put增 {_fmt_i(row.get('put_buy_oi_chg'), True)} 口)",
        f"• 選擇權診斷：{stance.get('options_diag', {}).get('headline', '-')}",
        f"• 十大特定法人近月：{_fmt_i(row.get('spec_near_net'), True)} 口 (日 {_fmt_i(row.get('spec_near_chg'), True)}) | 前十大全月：{_fmt_i(row.get('top10_all_net'), True)}",
        f"• 微台散戶多空比：{_fmt(row.get('tmf_retail_ratio_pct'), '+.2f')}% | 小台：{_fmt(row.get('mtx_retail_ratio_pct'), '+.2f')}%",
        f"• 融資餘額{mg_date_note}：{mg_bal} 億元 (單日 {mg_chg} 億 | 近5日清洗 {mg_5d}%)",
    ]
    return "\n".join(lines)


def send_telegram_message(text: str, bot_token: str, chat_id: str) -> bool:
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    resp = requests.post(
        url,
        json={"chat_id": chat_id, "text": text, "disable_web_page_preview": True},
        timeout=20,
    )
    resp.raise_for_status()
    return bool(resp.json().get("ok"))


def main() -> int:
    parser = argparse.ArgumentParser(description="TX Quant Cockpit 每日官方資料增量更新與多空戰報")
    parser.add_argument("--days", type=int, default=60, help="最少涵蓋交易日數（預設 60）")
    parser.add_argument("--end-date", type=str, default=None, help="結束日期 YYYY-MM-DD（預設今天）")
    parser.add_argument("--db", type=str, default=str(DEFAULT_DB_PATH), help="SQLite 資料庫路徑")
    parser.add_argument("--ai-brief", action="store_true", help="同步後使用 Gemini 4 Neon 預生成當日多空 AI 戰報")
    parser.add_argument("--checkpoint", action="store_true", help="結束前執行 SQLite WAL checkpoint")
    parser.add_argument("--telegram", action="store_true", help="更新完成後推播至 Telegram")
    parser.add_argument("--bot-token", type=str, default=os.getenv("TELEGRAM_BOT_TOKEN", ""), help="Telegram Bot Token")
    parser.add_argument("--chat-id", type=str, default=os.getenv("TELEGRAM_CHAT_ID", ""), help="Telegram Chat ID")
    args = parser.parse_args()

    now_tw = datetime.now(tz=TZ_TAIPEI)
    end_dt = date.fromisoformat(args.end_date) if args.end_date else now_tw.date()
    print(f"[{now_tw.strftime('%H:%M:%S')}] 開始執行增量更新（目標 >= {args.days} 交易日，截至 {end_dt}）...")

    stats = sync_market_data(
        target_trading_days=args.days,
        end_dt=end_dt,
        db_path=args.db,
        progress_cb=lambda m: print(f"  {m}", flush=True),
    )

    if stats.get("pending_today_notice"):
        print(f"\n[當日更新狀態] {stats['pending_today_notice']}")

    if stats.get("errors"):
        print("\n[警示] 同步過程中出現以下非致命訊息：")
        for err in stats["errors"]:
            print(f"  - {err}")

    dataset = load_cockpit_dataset(args.db)
    master = build_master_cockpit_frame(dataset)
    live_tx = fetch_taifex_live_tx_quote()
    if live_tx.get("ok") and live_tx.get("active"):
        act = live_tx["active"]
        print(
            f"[即時報價] {live_tx.get('active_label')} {act.get('name')} = {act.get('last'):,.0f} "
            f"({act.get('diff'):+,.0f} / {act.get('diff_pct'):+.2f}%)｜來源：{live_tx.get('source', '-')}"
        )
    else:
        print("[即時報價] 暫無即時台指期報價（沿用最新收盤價）。")
    macro = fetch_live_macro_bundle()
    stance = evaluate_market_stance(master, live_tx_quote=live_tx, macro_bundle=macro)
    sr_levels = estimate_key_support_resistance(
        master,
        opt_oi_walls_df=dataset.get("opt_oi_walls"),
        live_tx_quote=live_tx,
        macro_bundle=macro,
    )

    report = format_daily_report(master, stance)
    cal = macro.get("calendar") or {}
    if cal.get("ok"):
        report += f"\n• 📅 重磅總經雷達：{cal.get('headline_alert', '')}"
    if sr_levels.get("available"):
        report += (
            f"\n• 🧱 強力壓力(難突破 R2)：{sr_levels['R2']['price']:,.0f} ({sr_levels['R2']['dist_pts']:+,.0f}點)"
            f" | 短壓 R1：{sr_levels['R1']['price']:,.0f}"
            f"\n• 🛡️ 短撐 S1：{sr_levels['S1']['price']:,.0f}"
            f" | 強力支撐(地板 S2)：{sr_levels['S2']['price']:,.0f} ({sr_levels['S2']['dist_pts']:+,.0f}點)"
        )
    print("\n" + report + "\n")

    if args.ai_brief and not master.empty:
        api_key = resolve_gemini_api_key()
        if not api_key:
            print("[AI 戰報略過] 未設定 GEMINI_API_KEY。")
        else:
            try:
                print(f"[Gemini] 優先使用 {DEFAULT_GEMINI_MODEL} + 全球總經日曆(PCE/CPI/非農) + 買賣權 + LIVE美股盤前 + 支撐壓力 產生多空戰報...")
                ai_res = generate_daily_ai_brief(
                    master,
                    stance,
                    api_key=api_key,
                    macro_bundle=macro,
                    live_tx_quote=live_tx,
                    sr_levels=sr_levels,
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
                print(f"[Gemini] AI 多空戰報已寫入快取（{ai_res['model']}，引用 {len(ai_res['sources'])} 筆來源）。")
            except Exception as exc:  # noqa: BLE001
                print(f"[Gemini 警示] AI 戰報生成失敗（不影響主資料同步）：{exc}")

    if args.checkpoint:
        checkpoint_db(args.db)
        print("[SQLite] WAL checkpoint 完成。")

    if args.telegram:
        if not args.bot_token or not args.chat_id:
            print("[Telegram 略過] 請設定環境變數 TELEGRAM_BOT_TOKEN 與 TELEGRAM_CHAT_ID。")
        else:
            ok = send_telegram_message(report, args.bot_token, args.chat_id)
            print(f"[Telegram] 推播{'成功' if ok else '失敗'}。")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
