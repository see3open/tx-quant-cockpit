"""SQLite persistence layer for TX Quant Cockpit (data/taifex.db)."""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "taifex.db"
TZ_TAIPEI = timezone(timedelta(hours=8))


def get_connection(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection with WAL mode and foreign keys enabled."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def init_db(db_path: str | Path = DEFAULT_DB_PATH) -> Path:
    """Create all tables and indexes if they do not yet exist."""
    path = Path(db_path)
    with get_connection(path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS taifex_inst_fut (
                trade_date TEXT NOT NULL,
                product_code TEXT NOT NULL,
                product_name TEXT NOT NULL,
                investor_code TEXT NOT NULL,
                investor_name TEXT NOT NULL,
                long_trade_vol INTEGER NOT NULL,
                long_trade_val INTEGER NOT NULL,
                short_trade_vol INTEGER NOT NULL,
                short_trade_val INTEGER NOT NULL,
                net_trade_vol INTEGER NOT NULL,
                net_trade_val INTEGER NOT NULL,
                long_oi INTEGER NOT NULL,
                long_oi_val INTEGER NOT NULL,
                short_oi INTEGER NOT NULL,
                short_oi_val INTEGER NOT NULL,
                net_oi INTEGER NOT NULL,
                net_oi_val INTEGER NOT NULL,
                PRIMARY KEY (trade_date, product_code, investor_code)
            );

            CREATE INDEX IF NOT EXISTS idx_inst_fut_prod_date
                ON taifex_inst_fut (product_code, trade_date);

            CREATE TABLE IF NOT EXISTS taifex_fut_contracts (
                trade_date TEXT NOT NULL,
                contract TEXT NOT NULL,
                contract_month TEXT NOT NULL,
                open REAL,
                high REAL,
                low REAL,
                close REAL,
                settle REAL,
                volume INTEGER NOT NULL DEFAULT 0,
                oi INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (trade_date, contract, contract_month)
            );

            CREATE INDEX IF NOT EXISTS idx_fut_contracts_date
                ON taifex_fut_contracts (contract, trade_date);

            CREATE TABLE IF NOT EXISTS taifex_fut_daily (
                trade_date TEXT NOT NULL,
                contract TEXT NOT NULL,
                front_month TEXT,
                front_open REAL,
                front_high REAL,
                front_low REAL,
                front_close REAL,
                front_settle REAL,
                front_volume INTEGER NOT NULL DEFAULT 0,
                front_oi INTEGER NOT NULL DEFAULT 0,
                next_month TEXT,
                next_open REAL,
                next_high REAL,
                next_low REAL,
                next_close REAL,
                next_settle REAL,
                next_volume INTEGER NOT NULL DEFAULT 0,
                next_oi INTEGER NOT NULL DEFAULT 0,
                total_volume INTEGER NOT NULL DEFAULT 0,
                total_oi INTEGER NOT NULL DEFAULT 0,
                night_open REAL,
                night_high REAL,
                night_low REAL,
                night_close REAL,
                night_volume INTEGER NOT NULL DEFAULT 0,
                all_open REAL,
                all_high REAL,
                all_low REAL,
                all_close REAL,
                all_volume INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (trade_date, contract)
            );

            CREATE INDEX IF NOT EXISTS idx_fut_daily_contract_date
                ON taifex_fut_daily (contract, trade_date);

            CREATE TABLE IF NOT EXISTS twse_spot_daily (
                trade_date TEXT PRIMARY KEY,
                open REAL,
                high REAL,
                low REAL,
                close REAL,
                change_pts REAL,
                trade_volume INTEGER,
                trade_value REAL
            );

            CREATE TABLE IF NOT EXISTS twse_inst_spot (
                trade_date TEXT PRIMARY KEY,
                foreign_buy REAL,
                foreign_sell REAL,
                foreign_net REAL,
                trust_buy REAL,
                trust_sell REAL,
                trust_net REAL,
                dealer_self_net REAL,
                dealer_hedge_net REAL,
                dealer_net REAL,
                total_net REAL
            );

            CREATE TABLE IF NOT EXISTS twse_margin_daily (
                trade_date TEXT PRIMARY KEY,
                margin_buy_units INTEGER,
                margin_sell_units INTEGER,
                margin_cash_repay_units INTEGER,
                margin_prev_units INTEGER,
                margin_balance_units INTEGER,
                short_buy_units INTEGER,
                short_sell_units INTEGER,
                short_repay_units INTEGER,
                short_prev_units INTEGER,
                short_balance_units INTEGER,
                margin_buy_k REAL,
                margin_sell_k REAL,
                margin_repay_k REAL,
                margin_prev_k REAL,
                margin_balance_k REAL,
                margin_change_k REAL
            );

            CREATE TABLE IF NOT EXISTS taifex_inst_opt (
                trade_date TEXT NOT NULL,
                option_type TEXT NOT NULL,
                investor_code TEXT NOT NULL,
                investor_name TEXT NOT NULL,
                buy_trade_vol INTEGER NOT NULL,
                buy_trade_val INTEGER NOT NULL,
                sell_trade_vol INTEGER NOT NULL,
                sell_trade_val INTEGER NOT NULL,
                net_trade_vol INTEGER NOT NULL,
                net_trade_val INTEGER NOT NULL,
                buy_oi INTEGER NOT NULL,
                buy_oi_val INTEGER NOT NULL,
                sell_oi INTEGER NOT NULL,
                sell_oi_val INTEGER NOT NULL,
                net_oi INTEGER NOT NULL,
                net_oi_val INTEGER NOT NULL,
                PRIMARY KEY (trade_date, option_type, investor_code)
            );

            CREATE INDEX IF NOT EXISTS idx_inst_opt_type_date
                ON taifex_inst_opt (option_type, investor_code, trade_date);

            CREATE TABLE IF NOT EXISTS taifex_large_traders (
                trade_date TEXT PRIMARY KEY,
                near_month TEXT,
                top10_near_net INTEGER NOT NULL DEFAULT 0,
                spec_near_net INTEGER NOT NULL DEFAULT 0,
                nonspec_near_net INTEGER NOT NULL DEFAULT 0,
                top10_all_net INTEGER NOT NULL DEFAULT 0,
                spec_all_net INTEGER NOT NULL DEFAULT 0,
                nonspec_all_net INTEGER NOT NULL DEFAULT 0,
                top10_far_net INTEGER NOT NULL DEFAULT 0,
                spec_far_net INTEGER NOT NULL DEFAULT 0,
                nonspec_far_net INTEGER NOT NULL DEFAULT 0,
                market_oi_all INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS taifex_opt_oi_walls (
                trade_date TEXT NOT NULL,
                option_type TEXT NOT NULL,
                strike INTEGER NOT NULL,
                oi INTEGER NOT NULL DEFAULT 0,
                near_oi INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (trade_date, option_type, strike)
            );

            CREATE INDEX IF NOT EXISTS idx_opt_oi_walls_date
                ON taifex_opt_oi_walls (trade_date, option_type);

            CREATE TABLE IF NOT EXISTS sync_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS ai_brief_cache (
                trade_date TEXT PRIMARY KEY,
                model TEXT NOT NULL,
                markdown TEXT NOT NULL,
                queries_json TEXT NOT NULL DEFAULT '[]',
                sources_json TEXT NOT NULL DEFAULT '[]',
                interaction_id TEXT,
                created_at TEXT NOT NULL
            );
            """
        )
        # Smooth schema migration for existing taifex.db files: add TX Full (night+day) columns if absent
        existing_cols = {row[1] for row in conn.execute("PRAGMA table_info(taifex_fut_daily)").fetchall()}
        migrations = [
            ("night_open", "REAL"),
            ("night_high", "REAL"),
            ("night_low", "REAL"),
            ("night_close", "REAL"),
            ("night_volume", "INTEGER NOT NULL DEFAULT 0"),
            ("all_open", "REAL"),
            ("all_high", "REAL"),
            ("all_low", "REAL"),
            ("all_close", "REAL"),
            ("all_volume", "INTEGER NOT NULL DEFAULT 0"),
        ]
        for col_name, col_def in migrations:
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE taifex_fut_daily ADD COLUMN {col_name} {col_def};")
    return path


def _upsert_rows(
    db_path: str | Path,
    table: str,
    columns: Sequence[str],
    rows: Iterable[Mapping[str, object]],
) -> int:
    rows_list = list(rows)
    if not rows_list:
        return 0
    placeholders = ", ".join(["?"] * len(columns))
    col_sql = ", ".join(columns)
    sql = f"INSERT OR REPLACE INTO {table} ({col_sql}) VALUES ({placeholders})"
    values = [tuple(r.get(c) for c in columns) for r in rows_list]
    with get_connection(db_path) as conn:
        conn.executemany(sql, values)
    return len(values)


def upsert_taifex_inst_fut(rows: Iterable[Mapping[str, object]], db_path: str | Path = DEFAULT_DB_PATH) -> int:
    cols = [
        "trade_date",
        "product_code",
        "product_name",
        "investor_code",
        "investor_name",
        "long_trade_vol",
        "long_trade_val",
        "short_trade_vol",
        "short_trade_val",
        "net_trade_vol",
        "net_trade_val",
        "long_oi",
        "long_oi_val",
        "short_oi",
        "short_oi_val",
        "net_oi",
        "net_oi_val",
    ]
    return _upsert_rows(db_path, "taifex_inst_fut", cols, rows)


def upsert_taifex_inst_opt(rows: Iterable[Mapping[str, object]], db_path: str | Path = DEFAULT_DB_PATH) -> int:
    cols = [
        "trade_date",
        "option_type",
        "investor_code",
        "investor_name",
        "buy_trade_vol",
        "buy_trade_val",
        "sell_trade_vol",
        "sell_trade_val",
        "net_trade_vol",
        "net_trade_val",
        "buy_oi",
        "buy_oi_val",
        "sell_oi",
        "sell_oi_val",
        "net_oi",
        "net_oi_val",
    ]
    return _upsert_rows(db_path, "taifex_inst_opt", cols, rows)


def upsert_taifex_opt_oi_walls(rows: Iterable[Mapping[str, object]], db_path: str | Path = DEFAULT_DB_PATH) -> int:
    rows_list = list(rows)
    if not rows_list:
        return 0
    dates = sorted({str(r["trade_date"]) for r in rows_list})
    with get_connection(db_path) as conn:
        for d in dates:
            conn.execute("DELETE FROM taifex_opt_oi_walls WHERE trade_date = ?", (d,))
        conn.executemany(
            "INSERT INTO taifex_opt_oi_walls (trade_date, option_type, strike, oi, near_oi) VALUES (?, ?, ?, ?, ?)",
            [(r["trade_date"], r["option_type"], int(r["strike"]), int(r["oi"]), int(r.get("near_oi", 0))) for r in rows_list],
        )
    return len(rows_list)


def upsert_taifex_large_traders(rows: Iterable[Mapping[str, object]], db_path: str | Path = DEFAULT_DB_PATH) -> int:
    cols = [
        "trade_date",
        "near_month",
        "top10_near_net",
        "spec_near_net",
        "nonspec_near_net",
        "top10_all_net",
        "spec_all_net",
        "nonspec_all_net",
        "top10_far_net",
        "spec_far_net",
        "nonspec_far_net",
        "market_oi_all",
    ]
    return _upsert_rows(db_path, "taifex_large_traders", cols, rows)


def upsert_taifex_fut_contracts(rows: Iterable[Mapping[str, object]], db_path: str | Path = DEFAULT_DB_PATH) -> int:
    cols = [
        "trade_date",
        "contract",
        "contract_month",
        "open",
        "high",
        "low",
        "close",
        "settle",
        "volume",
        "oi",
    ]
    return _upsert_rows(db_path, "taifex_fut_contracts", cols, rows)


def upsert_taifex_fut_daily(rows: Iterable[Mapping[str, object]], db_path: str | Path = DEFAULT_DB_PATH) -> int:
    cols = [
        "trade_date",
        "contract",
        "front_month",
        "front_open",
        "front_high",
        "front_low",
        "front_close",
        "front_settle",
        "front_volume",
        "front_oi",
        "next_month",
        "next_open",
        "next_high",
        "next_low",
        "next_close",
        "next_settle",
        "next_volume",
        "next_oi",
        "total_volume",
        "total_oi",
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
    ]
    return _upsert_rows(db_path, "taifex_fut_daily", cols, rows)


def upsert_twse_spot_daily(rows: Iterable[Mapping[str, object]], db_path: str | Path = DEFAULT_DB_PATH) -> int:
    rows_list = list(rows)
    if not rows_list:
        return 0
    sql = """
        INSERT INTO twse_spot_daily (
            trade_date, open, high, low, close, change_pts, trade_volume, trade_value
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(trade_date) DO UPDATE SET
            open = COALESCE(excluded.open, twse_spot_daily.open),
            high = COALESCE(excluded.high, twse_spot_daily.high),
            low = COALESCE(excluded.low, twse_spot_daily.low),
            close = COALESCE(excluded.close, twse_spot_daily.close),
            change_pts = COALESCE(excluded.change_pts, twse_spot_daily.change_pts),
            trade_volume = COALESCE(excluded.trade_volume, twse_spot_daily.trade_volume),
            trade_value = COALESCE(excluded.trade_value, twse_spot_daily.trade_value)
    """
    values = [
        (
            r.get("trade_date"),
            r.get("open"),
            r.get("high"),
            r.get("low"),
            r.get("close"),
            r.get("change_pts"),
            r.get("trade_volume"),
            r.get("trade_value"),
        )
        for r in rows_list
    ]
    with get_connection(db_path) as conn:
        conn.executemany(sql, values)
    return len(values)


def upsert_twse_inst_spot(rows: Iterable[Mapping[str, object]], db_path: str | Path = DEFAULT_DB_PATH) -> int:
    cols = [
        "trade_date",
        "foreign_buy",
        "foreign_sell",
        "foreign_net",
        "trust_buy",
        "trust_sell",
        "trust_net",
        "dealer_self_net",
        "dealer_hedge_net",
        "dealer_net",
        "total_net",
    ]
    return _upsert_rows(db_path, "twse_inst_spot", cols, rows)


def upsert_twse_margin_daily(rows: Iterable[Mapping[str, object]], db_path: str | Path = DEFAULT_DB_PATH) -> int:
    cols = [
        "trade_date",
        "margin_buy_units",
        "margin_sell_units",
        "margin_cash_repay_units",
        "margin_prev_units",
        "margin_balance_units",
        "short_buy_units",
        "short_sell_units",
        "short_repay_units",
        "short_prev_units",
        "short_balance_units",
        "margin_buy_k",
        "margin_sell_k",
        "margin_repay_k",
        "margin_prev_k",
        "margin_balance_k",
        "margin_change_k",
    ]
    return _upsert_rows(db_path, "twse_margin_daily", cols, rows)


def set_sync_meta(key: str, value: str, db_path: str | Path = DEFAULT_DB_PATH) -> None:
    now_str = datetime.now(tz=TZ_TAIPEI).strftime("%Y-%m-%d %H:%M:%S")
    with get_connection(db_path) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO sync_meta (key, value, updated_at) VALUES (?, ?, ?)",
            (key, value, now_str),
        )


def get_sync_meta(key: str, db_path: str | Path = DEFAULT_DB_PATH) -> tuple[str | None, str | None]:
    if not Path(db_path).exists():
        return None, None
    with get_connection(db_path) as conn:
        cur = conn.execute("SELECT value, updated_at FROM sync_meta WHERE key = ?", (key,))
        row = cur.fetchone()
    return (row[0], row[1]) if row else (None, None)


def save_ai_brief(
    trade_date: str,
    model: str,
    markdown: str,
    queries_json: str = "[]",
    sources_json: str = "[]",
    interaction_id: str | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    """Persist generated daily AI brief in SQLite so web loads instantly."""
    init_db(db_path)
    now_str = datetime.now(tz=TZ_TAIPEI).strftime("%Y-%m-%d %H:%M:%S")
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO ai_brief_cache (
                trade_date, model, markdown, queries_json, sources_json, interaction_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (trade_date, model, markdown, queries_json, sources_json, interaction_id, now_str),
        )


def get_latest_ai_brief(
    trade_date: str | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, object] | None:
    """Load cached AI brief for a given trade_date or the most recent available."""
    if not Path(db_path).exists():
        return None
    init_db(db_path)
    with get_connection(db_path) as conn:
        if trade_date:
            cur = conn.execute(
                """
                SELECT trade_date, model, markdown, queries_json, sources_json, interaction_id, created_at
                FROM ai_brief_cache WHERE trade_date = ?
                """,
                (trade_date,),
            )
        else:
            cur = conn.execute(
                """
                SELECT trade_date, model, markdown, queries_json, sources_json, interaction_id, created_at
                FROM ai_brief_cache ORDER BY trade_date DESC, created_at DESC LIMIT 1
                """
            )
        row = cur.fetchone()
    if not row:
        return None
    return {
        "trade_date": row[0],
        "model": row[1],
        "markdown": row[2],
        "queries_json": row[3],
        "sources_json": row[4],
        "interaction_id": row[5],
        "created_at": row[6],
    }


def checkpoint_db(db_path: str | Path = DEFAULT_DB_PATH) -> None:
    """Flush SQLite WAL journal into main DB file cleanly before Git commits."""
    if not Path(db_path).exists():
        return
    with sqlite3.connect(str(db_path), timeout=30.0) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        try:
            conn.execute("PRAGMA journal_mode=DELETE;")
        except sqlite3.OperationalError:
            # Another reader (e.g. local Streamlit) is active; WAL checkpoint already flushed writes
            pass


def get_existing_dates(table: str, where_clause: str = "", params: Sequence[object] = (), db_path: str | Path = DEFAULT_DB_PATH) -> set[str]:
    """Return all trade_date strings stored in the given table."""
    allowed_tables = {
        "taifex_inst_fut",
        "taifex_inst_opt",
        "taifex_opt_oi_walls",
        "taifex_large_traders",
        "taifex_fut_daily",
        "taifex_fut_contracts",
        "twse_spot_daily",
        "twse_inst_spot",
        "twse_margin_daily",
    }
    if table not in allowed_tables:
        raise ValueError(f"Unsupported table: {table}")
    if not Path(db_path).exists():
        return set()
    sql = f"SELECT DISTINCT trade_date FROM {table}"
    if where_clause:
        sql += f" WHERE {where_clause}"
    with get_connection(db_path) as conn:
        cur = conn.execute(sql, params)
        return {row[0] for row in cur.fetchall()}


def get_latest_date(table: str = "taifex_inst_fut", db_path: str | Path = DEFAULT_DB_PATH) -> str | None:
    dates = get_existing_dates(table, db_path=db_path)
    return max(dates) if dates else None


def load_table_df(table: str, db_path: str | Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    allowed_tables = {
        "taifex_inst_fut",
        "taifex_inst_opt",
        "taifex_opt_oi_walls",
        "taifex_large_traders",
        "taifex_fut_daily",
        "taifex_fut_contracts",
        "twse_spot_daily",
        "twse_inst_spot",
        "twse_margin_daily",
    }
    if table not in allowed_tables:
        raise ValueError(f"Unsupported table: {table}")
    if not Path(db_path).exists():
        return pd.DataFrame()
    with get_connection(db_path) as conn:
        return pd.read_sql_query(f"SELECT * FROM {table} ORDER BY trade_date ASC", conn)


def load_cockpit_dataset(db_path: str | Path = DEFAULT_DB_PATH) -> dict[str, pd.DataFrame]:
    """Load all tables needed for analytics and dashboard rendering."""
    init_db(db_path)
    return {
        "inst_fut": load_table_df("taifex_inst_fut", db_path),
        "inst_opt": load_table_df("taifex_inst_opt", db_path),
        "opt_oi_walls": load_table_df("taifex_opt_oi_walls", db_path),
        "large_traders": load_table_df("taifex_large_traders", db_path),
        "fut_daily": load_table_df("taifex_fut_daily", db_path),
        "fut_contracts": load_table_df("taifex_fut_contracts", db_path),
        "spot_daily": load_table_df("twse_spot_daily", db_path),
        "inst_spot": load_table_df("twse_inst_spot", db_path),
        "margin_daily": load_table_df("twse_margin_daily", db_path),
    }


def get_db_summary(db_path: str | Path = DEFAULT_DB_PATH) -> dict[str, object]:
    """Return quick row counts and date coverage per table."""
    if not Path(db_path).exists():
        return {"exists": False}
    tables = [
        "taifex_inst_fut",
        "taifex_inst_opt",
        "taifex_large_traders",
        "taifex_fut_daily",
        "twse_spot_daily",
        "twse_inst_spot",
        "twse_margin_daily",
    ]
    summary: dict[str, object] = {"exists": True, "db_size_kb": round(os.path.getsize(db_path) / 1024, 1)}
    with get_connection(db_path) as conn:
        for t in tables:
            cur = conn.execute(
                f"SELECT COUNT(*), COUNT(DISTINCT trade_date), MIN(trade_date), MAX(trade_date) FROM {t}"
            )
            rows, days, min_d, max_d = cur.fetchone()
            summary[t] = {"rows": rows, "days": days, "min_date": min_d, "max_date": max_d}
    last_val, last_at = get_sync_meta("last_sync", db_path)
    summary["last_sync"] = last_val
    summary["last_sync_at"] = last_at
    return summary
