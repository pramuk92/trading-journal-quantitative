import io
import os
import re
import tempfile
from datetime import datetime, timezone
from typing import Tuple

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import streamlit as st

try:
    from fpdf import FPDF

    FPDF_AVAILABLE = True
except ModuleNotFoundError:
    FPDF = None
    FPDF_AVAILABLE = False

st.set_page_config(page_title="FX Basket Journal & 1-Page PDF", layout="wide")

REVISED_7_PAIRS = {
    "USD/CHF",
    "USD/JPY",
    "USD/CAD",
    "GBP/USD",
    "EUR/USD",
    "EUR/CHF",
    "AUD/USD",
}

CASHFLOW_TOKENS = (
    "TRANSFER",
    "DEPOSIT",
    "WITHDRAW",
    "WITHDRAWAL",
    "FUNDING",
    "SUBACCOUNT",
    "SUB_ACCOUNT",
    "ACCOUNT_TRANSFER",
)


def normalize_pair(raw: str) -> str:
    s = str(raw).upper().replace("-", "/").replace("_", "").strip()
    if "/" not in s and len(s) == 6:
        return f"{s[:3]}/{s[3:]}"
    return s


def normalize_exit_reason(raw: str, net_pnl: float = 0.0) -> str:
    s = re.sub(r"[^A-Z]+", "_", str(raw).upper()).strip("_")
    if "TAKE_PROFIT" in s:
        return "TAKE_PROFIT"
    if "STOP_LOSS" in s:
        return "STOP_LOSS"
    if "CLOSEOUT" in s:
        return "CLOSEOUT"
    if "MANUAL" in s:
        return "MANUAL_CLOSE"
    if s in {"", "NAN", "NONE", "ORDER_FILL", "MARKET_ORDER", "TRADE"}:
        if net_pnl >= 9.5:
            return "TAKE_PROFIT"
        if net_pnl <= -9.5:
            return "STOP_LOSS"
        return "MANUAL_CLOSE"
    return s


def _read_csv_flexible(uploaded_bytes: bytes) -> pd.DataFrame:
    text = uploaded_bytes.decode("utf-8-sig", errors="replace")
    lines = text.splitlines()

    header_idx = 0
    header_tokens = ("time", "date", "instrument", "pair", "symbol", "pl", "p&l", "pnl", "profit")
    for i, line in enumerate(lines[:15]):
        low = line.lower()
        if sum(tok in low for tok in header_tokens) >= 2 and ("," in line or ";" in line or "\t" in line):
            header_idx = i
            break

    sliced = "\n".join(lines[header_idx:])
    return pd.read_csv(io.StringIO(sliced), sep=None, engine="python")


def _clean_num(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype(str)
        .str.replace(r"[$,\s]", "", regex=True)
        .str.replace(r"^\((.*)\)$", r"-\1", regex=True)
    )
    return pd.to_numeric(cleaned, errors="coerce")


def classify_cashflow_rows(out: pd.DataFrame) -> pd.Series:
    tx = out["tx_type"].astype(str).str.upper()
    pair = out["pair"].astype(str).str.upper()
    reason = out["exit_reason"].astype(str).str.upper()

    is_cash_tx = pd.Series(False, index=out.index)
    for tok in CASHFLOW_TOKENS:
        is_cash_tx = is_cash_tx | tx.str.contains(tok, na=False) | reason.str.contains(tok, na=False)

    no_fx_pair = ~pair.str.match(r"^[A-Z]{3}/[A-Z]{3}$", na=False)
    return is_cash_tx | (no_fx_pair & tx.ne(""))


def parse_oanda_csv(
    uploaded_bytes: bytes,
    starting_balance: float,
    drop_zero_pl: bool = True,
    dedupe_trades: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    df = _read_csv_flexible(uploaded_bytes)
    df.columns = [str(c).strip() for c in df.columns]
    cols = {re.sub(r"[^a-z0-9]+", "_", c.lower()).strip("_"): c for c in df.columns}

    def pick(*candidates):
        for cand in candidates:
            key = re.sub(r"[^a-z0-9]+", "_", cand.lower()).strip("_")
            if key in cols:
                return cols[key]
        for cand in candidates:
            key = re.sub(r"[^a-z0-9]+", "_", cand.lower()).strip("_")
            for k, orig in cols.items():
                if key in k:
                    return orig
        return None

    c_time = pick("close_time", "time", "timestamp", "transaction_time", "transaction_date", "date", "date_utc")
    c_inst = pick("instrument", "pair", "symbol", "currency_pair", "market", "contract")
    c_units = pick("units", "size", "quantity", "volume", "amount")
    c_dir = pick("direction", "side", "dir")
    c_pl = pick("net_pnl", "net_p_l", "realized_pl", "realized_p_l", "realized_pnl", "profit_loss", "pl", "p_l", "pnl")
    c_fee = pick("conv_fee", "conversion_fee", "financing", "commission", "swap", "fees", "fee", "account_transfer")
    c_reason = pick("exit_reason", "reason", "close_reason")
    c_tx_type = pick("type", "tx_type", "transaction_type")
    c_trade_id = pick("trade_id", "ticket", "closing_trade_id", "id", "transaction_id")

    missing = [name for name, col in [("time/date", c_time), ("instrument/pair", c_inst), ("pl/net_pnl", c_pl)] if not col]
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}. Found: {list(df.columns)}")

    raw_rows = len(df)
    out = pd.DataFrame()
    out["close_time"] = pd.to_datetime(df[c_time], utc=True, errors="coerce")
    out["pair"] = df[c_inst].apply(normalize_pair)
    out["raw_units"] = _clean_num(df[c_units]).fillna(0.0) if c_units else 0.0

    if c_dir:
        d_norm = df[c_dir].astype(str).str.strip().str.lower()
        out["direction"] = np.where(d_norm.str.startswith("s"), "Sell", "Buy")
    else:
        out["direction"] = np.where(out["raw_units"] < 0, "Sell", "Buy")

    gross_pl = _clean_num(df[c_pl])
    conv_fee = _clean_num(df[c_fee]).fillna(0.0) if c_fee else pd.Series(0.0, index=df.index)
    out["conv_fee"] = conv_fee
    # OANDA realized P&L exports already reflect fees/financing; keep net_pnl as-is.
    out["net_pnl"] = gross_pl

    out["tx_type"] = df[c_tx_type].astype(str).str.strip() if c_tx_type else ""
    reason_src = df[c_reason] if c_reason else pd.Series("", index=df.index)
    out["exit_reason"] = [normalize_exit_reason(r, pnl) for r, pnl in zip(reason_src, out["net_pnl"].fillna(0.0))]
    out["trade_id"] = df[c_trade_id].astype(str).str.strip() if c_trade_id else ""

    out = out.dropna(subset=["close_time", "net_pnl"]).copy()

    is_cash = classify_cashflow_rows(out)
    cashflow_df = out[is_cash].sort_values("close_time").reset_index(drop=True)
    trades_df = out[~is_cash].copy()

    zero_dropped = 0
    if drop_zero_pl:
        keep_mask = trades_df["net_pnl"].abs() > 1e-9
        zero_dropped = int((~keep_mask).sum())
        trades_df = trades_df[keep_mask].copy()

    deduped_dropped = 0
    if dedupe_trades and c_trade_id:
        valid_ids = trades_df["trade_id"].isin({"", "nan", "None"})
        before = len(trades_df)
        with_id = trades_df[~valid_ids].drop_duplicates(subset=["trade_id", "pair", "close_time", "net_pnl"], keep="last")
        trades_df = pd.concat([with_id, trades_df[valid_ids]], ignore_index=True)
        deduped_dropped = before - len(trades_df)

    trades_df = trades_df.sort_values("close_time").reset_index(drop=True)
    if trades_df.empty:
        raise ValueError("0 realized closing rows remained after filtering.")

    trades_df["trade_num"] = np.arange(1, len(trades_df) + 1)
    trades_df["cum_pnl"] = trades_df["net_pnl"].cumsum()
    trades_df["equity_curve"] = starting_balance + trades_df["cum_pnl"]
    trades_df["peak_equity"] = trades_df["equity_curve"].cummax()
    trades_df["drawdown"] = trades_df["equity_curve"] - trades_df["peak_equity"]
    trades_df["basket"] = np.where(trades_df["pair"].isin(REVISED_7_PAIRS), "Revised 7", "Excluded")
    trades_df["batch_key"] = trades_df["close_time"].dt.floor("24h")
    is_bracket = trades_df["exit_reason"].isin(["TAKE_PROFIT", "STOP_LOSS"])
    trades_df["bracket_drag"] = np.where(is_bracket, trades_df["net_pnl"].abs() - 10.0, np.nan)

    # Align cash-flow deltas onto trade sequence for the Cash Balance curve.
    cf_series = pd.Series(0.0, index=trades_df.index)
    if not cashflow_df.empty:
        cf_map = cashflow_df.groupby(cashflow_df["close_time"].dt.floor("24h"))["net_pnl"].sum()
        first_idx = trades_df.groupby("batch_key").head(1)
        for batch_ts, amt in cf_map.items():
            matched = first_idx[first_idx["batch_key"] == batch_ts].index
            if len(matched):
                cf_series.loc[matched[0]] += amt
            else:
                cf_series.iloc[-1] += amt

    trades_df["cum_cashflow"] = cf_series.cumsum()
    trades_df["cash_balance"] = trades_df["equity_curve"] + trades_df["cum_cashflow"]

    meta = {
        "raw_rows": raw_rows,
        "cashflow_rows": len(cashflow_df),
        "net_cashflow": float(cashflow_df["net_pnl"].sum()) if not cashflow_df.empty else 0.0,
        "zero_dropped": zero_dropped,
        "deduped_dropped": deduped_dropped,
        "final_trades": len(trades_df),
    }
    return trades_df, cashflow_df, meta


def compute_metrics(df: pd.DataFrame, starting_balance: float, net_cashflow: float) -> dict:
    wins = df[df["net_pnl"] > 0]
    losses = df[df["net_pnl"] < 0]
    gross_win = wins["net_pnl"].sum()
    gross_loss = losses["net_pnl"].abs().sum()
    pf = (gross_win / gross_loss) if gross_loss > 0 else np.inf
    trading_pnl = float(df["net_pnl"].sum())
    ending_equity = starting_balance + trading_pnl
    ending_cash = ending_equity + net_cashflow
    return {
        "trades": len(df),
        "win_rate": (len(wins) / len(df) * 100.0) if len(df) else 0.0,
        "trading_pnl": trading_pnl,
        "ending_equity": ending_equity,
        "ending_cash": ending_cash,
        "net_cashflow": net_cashflow,
        "profit_factor": float(pf),
        "max_dd": float(df["drawdown"].min()) if len(df) else 0.0,
        "conv_fees": float(df["conv_fee"].sum()),
    }


def block_bootstrap_dd(df: pd.DataFrame, n_sims: int = 1000, seed: int = 42) -> Tuple[float, float]:
    batches = [g["net_pnl"].to_numpy() for _, g in df.groupby("batch_key")]
    if len(batches) < 3:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    dds = []
    for _ in range(n_sims):
        seq = np.concatenate([batches[i] for i in rng.integers(0, len(batches), size=len(batches))])
        cum = np.cumsum(seq)
        dds.append((cum - np.maximum.accumulate(cum)).min())
    return float(np.percentile(dds, 50)), float(np.percentile(dds, 5))


def make_two_curve_chart(df: pd.DataFrame) -> bytes:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.2, 4.2), dpi=180, sharex=True, gridspec_kw={"height_ratios": [2.4, 1]})
    ax1.plot(df["trade_num"], df["equity_curve"], color="#0f766e", lw=1.9, label="Trading Equity ($)")
    ax1.plot(df["trade_num"], df["cash_balance"], color="#2563eb", lw=1.5, ls="--", label="Cash Balance w/ Transfers ($)")
    ax1.set_ylabel("USD ($)", fontsize=8.5)
    ax1.set_title("Trading Equity vs. Cash Balance (Transfers & Withdrawals Isolated)", fontsize=10, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.grid(alpha=0.25)

    ax2.fill_between(df["trade_num"], df["drawdown"], 0, color="#fda4af", alpha=0.65, label="Trading Drawdown ($)")
    ax2.axhline(0, color="#475569", lw=0.8, ls="--")
    ax2.set_ylabel("DD ($)", fontsize=8.5)
    ax2.set_xlabel("Closed Trade #", fontsize=8.5)
    ax2.grid(alpha=0.25)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def _build_one_page_fpdf2(
    df: pd.DataFrame,
    metrics: dict,
    basket_df: pd.DataFrame,
    pair_df: pd.DataFrame,
    boot_med: float,
    boot_p95: float,
    curve_png: bytes,
) -> bytes:
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_margins(10, 10, 10)
    pdf.set_auto_page_break(auto=False)
    pdf.add_page()

    period = f"{df['close_time'].min():%Y-%m-%d} to {df['close_time'].max():%Y-%m-%d}"
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 6.5, "FX Strategy Summary (1-Page, No Trade Ledger)", ln=True)
    pdf.set_font("Helvetica", "", 8)
    pdf.cell(0, 4.5, f"Period: {period} | Closed Trades: {metrics['trades']} | Fees: ${metrics['conv_fees']:.2f}", ln=True)

    pdf.set_font("Helvetica", "B", 8)
    pdf.multi_cell(
        0,
        4.5,
        f"Trading P&L: ${metrics['trading_pnl']:+.2f} | Equity: ${metrics['ending_equity']:.2f} | "
        f"Cash Bal (incl. transfers): ${metrics['ending_cash']:.2f} (Net CF: ${metrics['net_cashflow']:+.2f}) | "
        f"Win%: {metrics['win_rate']:.1f}% | PF: {metrics['profit_factor']:.2f} | Max DD: ${metrics['max_dd']:.2f}",
    )
    pdf.ln(1.5)

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp.write(curve_png)
        img_path = tmp.name
    try:
        pdf.image(img_path, w=190, h=86)
    finally:
        if os.path.exists(img_path):
            os.remove(img_path)
    pdf.ln(2)

    # Basket split
    pdf.set_font("Helvetica", "B", 9)
    pdf.cell(0, 5, "Basket Cohort Split", ln=True)
    pdf.set_font("Helvetica", "", 7.8)
    for b_name, row in basket_df.iterrows():
        pdf.cell(
            0,
            4.2,
            f"  {b_name:<10}: N={int(row['trades']):>3} | Win={row['win_pct']:>5.1f}% | "
            f"Net=${row['net_pnl']:>7.2f} | Avg=${row['avg_pnl']:>5.2f}",
            ln=True,
        )
    pdf.ln(1.5)

    # Top 5 & Bottom 5 pairs
    top5 = pair_df.head(5)
    bot5 = pair_df.tail(5).iloc[::-1]
    pdf.set_font("Helvetica", "B", 9)
    pdf.cell(0, 5, "Top 5 & Bottom 5 Pairs (Net P&L)", ln=True)
    pdf.set_font("Helvetica", "", 7.5)
    for label, block in [("TOP", top5), ("BOT", bot5)]:
        for p_name, row in block.iterrows():
            pdf.cell(
                0,
                4.0,
                f"  [{label}] {p_name:<8} | N={int(row['trades']):>2} | Win={row['win_pct']:>5.1f}% | Net=${row['net_pnl']:>7.2f}",
                ln=True,
            )
    pdf.ln(2)

    pdf.set_font("Helvetica", "B", 8.5)
    pdf.multi_cell(
        0,
        4.3,
        f"Batch Bootstrap DD (1,000 runs): Median ${boot_med:.2f} | P95 ${boot_p95:.2f}. "
        "Plan: Hold flat ~$10 risk/trade on Revised 7; skim 25-50% of net gains quarterly above buffer for HYSA & Sec. 988 taxes.",
    )

    out = pdf.output(dest="S")
    return out.encode("latin-1") if isinstance(out, str) else bytes(out)


def _build_one_page_matplotlib_fallback(
    df: pd.DataFrame,
    metrics: dict,
    basket_df: pd.DataFrame,
    pair_df: pd.DataFrame,
    boot_med: float,
    boot_p95: float,
    curve_png: bytes,
) -> bytes:
    buf = io.BytesIO()
    period = f"{df['close_time'].min():%Y-%m-%d} to {df['close_time'].max():%Y-%m-%d}"
    with PdfPages(buf) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.05, 0.96, "FX Strategy Summary (1-Page, No Trade Ledger)", fontsize=13, fontweight="bold")
        fig.text(
            0.05,
            0.935,
            f"Period: {period} | Trades: {metrics['trades']} | P&L: ${metrics['trading_pnl']:+.2f} | "
            f"Equity: ${metrics['ending_equity']:.2f} | Cash: ${metrics['ending_cash']:.2f} | "
            f"Win%: {metrics['win_rate']:.1f}% | PF: {metrics['profit_factor']:.2f} | DD: ${metrics['max_dd']:.2f}",
            fontsize=8,
        )
        ax = fig.add_axes([0.05, 0.54, 0.90, 0.36])
        ax.imshow(plt.imread(io.BytesIO(curve_png)))
        ax.axis("off")

        lines = ["Basket Cohorts:"] + [
            f"  {k:<10} N={int(v['trades']):>3}  Win={v['win_pct']:>5.1f}%  Net=${v['net_pnl']:>7.2f}"
            for k, v in basket_df.iterrows()
        ]
        lines += ["", "Top 5 / Bottom 5 Pairs:"]
        for lbl, blk in [("TOP", pair_df.head(5)), ("BOT", pair_df.tail(5).iloc[::-1])]:
            for k, v in blk.iterrows():
                lines.append(f"  [{lbl}] {k:<8} N={int(v['trades']):>2}  Win={v['win_pct']:>5.1f}%  Net=${v['net_pnl']:>7.2f}")
        lines += ["", f"Bootstrap DD: Med ${boot_med:.2f} / P95 ${boot_p95:.2f} | Skim 25-50% quarterly above buffer."]
        fig.text(0.05, 0.48, "\n".join(lines), fontsize=8.5, family="monospace", va="top")
        pdf.savefig(fig)
        plt.close(fig)
    return buf.getvalue()


st.title("FX Basket Journal — Two-Curve 1-Page Summary")

with st.sidebar:
    starting_balance = st.number_input("Starting Balance (USD)", value=5000.0, step=100.0)
    manual_cashflow_adj = st.number_input("Manual Transfer / Withdrawal Adj. (USD)", value=0.0, step=50.0)
    drop_zero_pl = st.checkbox("Drop zero-P&L rows", value=True)
    dedupe_trades = st.checkbox("Deduplicate trade ID + P&L", value=False)
    n_sims = st.slider("Bootstrap batch runs", 200, 3000, 1000, step=200)

uploaded = st.file_uploader("Upload OANDA CSV export", type=["csv"])
if not uploaded:
    st.info("Upload your OANDA CSV to view both curves and export a 1-page PDF.")
    st.stop()

try:
    df, cashflow_df, meta = parse_oanda_csv(uploaded.getvalue(), starting_balance, drop_zero_pl, dedupe_trades)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

total_cf = meta["net_cashflow"] + float(manual_cashflow_adj)
if manual_cashflow_adj != 0.0:
    df = df.copy()
    df["cash_balance"] = df["cash_balance"] + float(manual_cashflow_adj)

metrics = compute_metrics(df, starting_balance, total_cf)
k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Trading P&L", f"${metrics['trading_pnl']:+.2f}")
k2.metric("Equity Curve", f"${metrics['ending_equity']:.2f}")
k3.metric("Cash Balance", f"${metrics['ending_cash']:.2f}")
k4.metric("Win Rate", f"{metrics['win_rate']:.1f}%")
k5.metric("Profit Factor", f"{metrics['profit_factor']:.2f}")
k6.metric("Max DD", f"${metrics['max_dd']:.2f}")

curve_png = make_two_curve_chart(df)
st.image(curve_png, use_container_width=True)

basket_df = (
    df.groupby("basket")
    .agg(trades=("net_pnl", "count"), win_pct=("net_pnl", lambda s: (s > 0).mean() * 100.0), net_pnl=("net_pnl", "sum"), avg_pnl=("net_pnl", "mean"))
    .sort_values("net_pnl", ascending=False)
)
pair_df = (
    df.groupby("pair")
    .agg(trades=("net_pnl", "count"), win_pct=("net_pnl", lambda s: (s > 0).mean() * 100.0), net_pnl=("net_pnl", "sum"), avg_pnl=("net_pnl", "mean"))
    .sort_values("net_pnl", ascending=False)
)

boot_med, boot_p95 = block_bootstrap_dd(df, n_sims=n_sims)
st.caption(f"Isolated cash-flow rows: {meta['cashflow_rows']} (${meta['net_cashflow']:+.2f}) | Bootstrap DD: Med ${boot_med:.2f}, P95 ${boot_p95:.2f}")

c_left, c_right = st.columns(2)
c_left.dataframe(basket_df, use_container_width=True)
c_right.dataframe(pair_df, use_container_width=True)

if FPDF_AVAILABLE:
    pdf_bytes = _build_one_page_fpdf2(df, metrics, basket_df, pair_df, boot_med, boot_p95, curve_png)
    engine_label = "fpdf2 (1-page)"
else:
    pdf_bytes = _build_one_page_matplotlib_fallback(df, metrics, basket_df, pair_df, boot_med, boot_p95, curve_png)
    engine_label = "matplotlib fallback (1-page)"

st.download_button(
    label=f"Download 1-Page Summary PDF ({engine_label})",
    data=pdf_bytes,
    file_name=f"fx_summary_1p_{datetime.now(timezone.utc):%Y%m%d}.pdf",
    mime="application/pdf",
)
