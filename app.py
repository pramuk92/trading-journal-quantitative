import io
import re
from datetime import datetime
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from fpdf import FPDF

st.set_page_config(page_title="FX Basket Journal & PDF Export", layout="wide")

REVISED_7_PAIRS = {
    "USD/CHF",
    "USD/JPY",
    "USD/CAD",
    "GBP/USD",
    "EUR/USD",
    "EUR/CHF",
    "AUD/USD",
}

USD_SIGN = {
    "USD/CHF": 1,
    "USD/JPY": 1,
    "USD/CAD": 1,
    "GBP/USD": -1,
    "EUR/USD": -1,
    "AUD/USD": -1,
}


def normalize_pair(raw: str) -> str:
    s = str(raw).upper().replace("-", "/").replace("_", "").strip()
    if "/" not in s and len(s) == 6:
        return f"{s[:3]}/{s[3:]}"
    return s


def normalize_exit_reason(raw: str) -> str:
    s = re.sub(r"[^A-Z]+", "_", str(raw).upper()).strip("_")
    if "TAKE_PROFIT" in s:
        return "TAKE_PROFIT"
    if "STOP_LOSS" in s:
        return "STOP_LOSS"
    if "CLOSEOUT" in s:
        return "CLOSEOUT"
    if "MANUAL" in s:
        return "MANUAL_CLOSE"
    return s or "OTHER"


def parse_oanda_csv(uploaded_bytes: bytes, starting_balance: float) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(uploaded_bytes))
    cols = {c.lower().strip(): c for c in df.columns}

    def pick(*candidates):
        for cand in candidates:
            if cand in cols:
                return cols[cand]
        return None

    c_time = pick("time", "timestamp", "close_time", "transaction_time", "date")
    c_inst = pick("instrument", "pair", "symbol")
    c_units = pick("units", "size", "quantity")
    c_pl = pick("pl", "realized_pl", "net_pnl", "pnl", "profit_loss")
    c_fee = pick("financing", "commission", "conv_fee", "conversion_fee", "account_transfer")
    c_reason = pick("reason", "exit_reason", "type")

    if not c_time or not c_inst or not c_pl:
        raise ValueError(
            "CSV must include time, instrument/pair, and pl/net_pnl columns. "
            f"Found: {list(df.columns)}"
        )

    out = pd.DataFrame()
    out["close_time"] = pd.to_datetime(df[c_time], utc=True, errors="coerce")
    out["pair"] = df[c_inst].apply(normalize_pair)
    out["units"] = pd.to_numeric(df[c_units], errors="coerce").fillna(0.0) if c_units else 0.0
    out["direction"] = np.where(out["units"] >= 0, "Buy", "Sell")
    out["abs_units"] = out["units"].abs()

    gross_pl = pd.to_numeric(df[c_pl], errors="coerce")
    conv_fee = pd.to_numeric(df[c_fee], errors="coerce").fillna(0.0) if c_fee else 0.0

    # Keep net_pnl distinct so zero-commission trades never double-subtract fees
    if "net_pnl" in cols or "net p&l" in cols:
        out["conv_fee"] = conv_fee
        out["net_pnl"] = gross_pl
    else:
        out["conv_fee"] = conv_fee
        out["net_pnl"] = gross_pl + conv_fee

    if c_reason:
        out["exit_reason"] = df[c_reason].apply(normalize_exit_reason)
    else:
        out["exit_reason"] = np.where(
            out["net_pnl"] >= 9.5,
            "TAKE_PROFIT",
            np.where(out["net_pnl"] <= -9.5, "STOP_LOSS", "MANUAL_CLOSE"),
        )

    out = out.dropna(subset=["close_time", "net_pnl"]).sort_values("close_time").reset_index(drop=True)
    out["trade_num"] = np.arange(1, len(out) + 1)
    out["cum_pnl"] = out["net_pnl"].cumsum()
    out["balance"] = starting_balance + out["cum_pnl"]
    out["peak_pnl"] = out["cum_pnl"].cummax()
    out["drawdown"] = out["cum_pnl"] - out["peak_pnl"]
    out["basket"] = np.where(out["pair"].isin(REVISED_7_PAIRS), "Revised 7", "Excluded")
    out["usd_sign"] = out["pair"].map(USD_SIGN).fillna(0).astype(int)
    out["batch_key"] = out["close_time"].dt.floor("24h")  # Group nightly/daily basket runs

    # Bracket slippage proxy relative to +/-$10 target
    is_bracket = out["exit_reason"].isin(["TAKE_PROFIT", "STOP_LOSS"])
    out["bracket_drag"] = np.where(is_bracket, out["net_pnl"].abs() - 10.0, np.nan)

    # Approximate hold bucket using batch open anchor if open_time isn't in CSV
    c_open = pick("open_time", "entry_time")
    if c_open:
        open_dt = pd.to_datetime(df[c_open], utc=True, errors="coerce").reindex(out.index)
        hold_hours = (out["close_time"] - open_dt).dt.total_seconds() / 3600.0
        out["hold_bucket"] = pd.cut(
            hold_hours,
            bins=[-np.inf, 2, 6, 10, np.inf],
            labels=["<2h", "2-6h", "6-10h", ">10h"],
        ).astype(str)
    else:
        out["hold_bucket"] = "N/A (no open_time)"

    return out


def compute_metrics(df: pd.DataFrame, starting_balance: float) -> dict:
    wins = df[df["net_pnl"] > 0]
    losses = df[df["net_pnl"] < 0]
    gross_win = wins["net_pnl"].sum()
    gross_loss = losses["net_pnl"].abs().sum()
    pf = (gross_win / gross_loss) if gross_loss > 0 else np.inf

    # Drawdown duration in trades (longest streak below peak)
    underwater = df["drawdown"] < 0
    streaks = (~underwater).cumsum()
    max_dd_trades = int(underwater.groupby(streaks).sum().max()) if len(df) else 0

    return {
        "trades": len(df),
        "win_rate": (len(wins) / len(df) * 100.0) if len(df) else 0.0,
        "net_pnl": float(df["net_pnl"].sum()),
        "ending_balance": float(starting_balance + df["net_pnl"].sum()),
        "profit_factor": float(pf),
        "max_dd": float(df["drawdown"].min()) if len(df) else 0.0,
        "max_dd_trades": max_dd_trades,
        "expectancy": float(df["net_pnl"].mean()) if len(df) else 0.0,
        "avg_win": float(wins["net_pnl"].mean()) if len(wins) else 0.0,
        "avg_loss": float(losses["net_pnl"].mean()) if len(losses) else 0.0,
        "conv_fees": float(df["conv_fee"].sum()),
    }


def block_bootstrap_dd(df: pd.DataFrame, n_sims: int = 1000, seed: int = 42) -> Tuple[float, float]:
    batches = [g["net_pnl"].to_numpy() for _, g in df.groupby("batch_key")]
    if len(batches) < 3:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    dds = []
    for _ in range(n_sims):
        idx = rng.integers(0, len(batches), size=len(batches))
        seq = np.concatenate([batches[i] for i in idx])
        cum = np.cumsum(seq)
        dd = (cum - np.maximum.accumulate(cum)).min()
        dds.append(dd)
    return float(np.percentile(dds, 50)), float(np.percentile(dds, 5))  # median, 95th-pct worst DD


def make_charts(df: pd.DataFrame) -> Tuple[bytes, bytes, bytes]:
    # 1. Equity + Drawdown
    fig, ax = plt.subplots(figsize=(9, 3.2), dpi=180)
    ax.plot(df["trade_num"], df["cum_pnl"], color="#0f766e", lw=1.8, label="Cumulative Net P&L ($)")
    ax.fill_between(df["trade_num"], df["drawdown"], 0, color="#fda4af", alpha=0.55, label="Drawdown ($)")
    ax.axhline(0, color="#475569", lw=0.8, ls="--")
    ax.set_title("Cumulative Net P&L & Drawdown")
    ax.set_xlabel("Closed Trade #")
    ax.set_ylabel("USD ($)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    buf_eq = io.BytesIO()
    fig.savefig(buf_eq, format="png")
    plt.close(fig)

    # 2. Pair P&L
    pair_pnl = df.groupby("pair")["net_pnl"].sum().sort_values()
    colors = ["#0f766e" if v >= 0 else "#dc2626" for v in pair_pnl.values]
    fig, ax = plt.subplots(figsize=(9, 3.2), dpi=180)
    ax.barh(pair_pnl.index, pair_pnl.values, color=colors)
    ax.axvline(0, color="#475569", lw=0.8)
    ax.set_title("Net P&L by Pair ($)")
    ax.set_xlabel("USD ($)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    buf_pair = io.BytesIO()
    fig.savefig(buf_pair, format="png")
    plt.close(fig)

    # 3. Exit mechanics + Direction
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.9), dpi=180)
    ex = df.groupby("exit_reason")["net_pnl"].sum().sort_values()
    axes[0].bar(ex.index, ex.values, color="#2563eb")
    axes[0].set_title("Net P&L by Exit Reason")
    axes[0].tick_params(axis="x", rotation=20, labelsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    d = df.groupby("direction")["net_pnl"].mean()
    axes[1].bar(d.index, d.values, color=["#059669", "#d97706"])
    axes[1].set_title("Avg P&L by Direction ($)")
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    buf_exit = io.BytesIO()
    fig.savefig(buf_exit, format="png")
    plt.close(fig)

    return buf_eq.getvalue(), buf_pair.getvalue(), buf_exit.getvalue()


def build_pdf_summary(
    df: pd.DataFrame,
    metrics: dict,
    basket_df: pd.DataFrame,
    pair_df: pd.DataFrame,
    exit_df: pd.DataFrame,
    boot_med: float,
    boot_p95: float,
    charts: Tuple[bytes, bytes, bytes],
) -> bytes:
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=12)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 8, "FX Strategy & Basket Analytics (Summary Only)", ln=True)
    pdf.set_font("Helvetica", "", 9)
    period = f"{df['close_time'].min():%Y-%m-%d} to {df['close_time'].max():%Y-%m-%d}"
    pdf.cell(0, 5, f"Period: {period} | Trades: {metrics['trades']} | Ledger omitted for scale", ln=True)
    pdf.ln(2)

    # KPI row
    pdf.set_font("Helvetica", "B", 9)
    summary_line = (
        f"Net P&L: ${metrics['net_pnl']:.2f} | Bal: ${metrics['ending_balance']:.2f} | "
        f"Win%: {metrics['win_rate']:.1f}% | PF: {metrics['profit_factor']:.2f} | "
        f"Max DD: ${metrics['max_dd']:.2f} ({metrics['max_dd_trades']} trades) | "
        f"Fees: ${metrics['conv_fees']:.2f}"
    )
    pdf.multi_cell(0, 5, summary_line)
    pdf.ln(2)

    # Charts
    eq_png, pair_png, exit_png = charts
    for png, h in [(eq_png, 52), (pair_png, 52), (exit_png, 46)]:
        tmp_path = f"/tmp/fx_chart_{hash(png) & 0xFFFFFFFF}.png"
        with open(tmp_path, "wb") as f:
            f.write(png)
        pdf.image(tmp_path, w=186, h=h)
        pdf.ln(1)

    # Basket comparison table
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(0, 6, "Basket Cohort Comparison", ln=True)
    pdf.set_font("Helvetica", "", 8)
    for basket_name, row in basket_df.iterrows():
        pdf.cell(
            0,
            4.5,
            f"{basket_name}: {int(row['trades'])} trades | Win {row['win_pct']:.1f}% | "
            f"Net ${row['net_pnl']:.2f} | Avg ${row['avg_pnl']:.2f}",
            ln=True,
        )
    pdf.ln(2)

    # Pair summary table
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(0, 6, "Pair Summary (Sorted by Net P&L)", ln=True)
    pdf.set_font("Helvetica", "", 7.5)
    for pair_name, row in pair_df.iterrows():
        drag = "N/A" if pd.isna(row["bracket_drag"]) else f"${row['bracket_drag']:+.2f}"
        pdf.cell(
            0,
            4.2,
            f"{pair_name:<8} | N={int(row['trades']):>2} | Win={row['win_pct']:>5.1f}% | "
            f"Net=${row['net_pnl']:>7.2f} | Avg=${row['avg_pnl']:>5.2f} | Drag={drag}",
            ln=True,
        )
    pdf.ln(2)

    # Exit mechanics + stress test + long-term plan note
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(0, 6, "Exit Mechanics & Batch Bootstrap Risk", ln=True)
    pdf.set_font("Helvetica", "", 8)
    for reason, row in exit_df.iterrows():
        pdf.cell(
            0,
            4.5,
            f"{reason:<14} | N={int(row['trades']):>3} | Net=${row['net_pnl']:>7.2f} | Avg=${row['avg_pnl']:>5.2f}",
            ln=True,
        )
    pdf.ln(1)
    pdf.multi_cell(
        0,
        4.5,
        f"Block-Bootstrap DD (1,000 runs): Median ${boot_med:.2f} | 95th-pct worst ${boot_p95:.2f}. "
        "Plan rule: Keep flat $10 risk/trade during basket validation; skim 25-50% of net profits "
        "quarterly once above target buffer for HYSA yield and Section 988 tax reserves.",
    )

    out = pdf.output(dest="S")
    return out.encode("latin-1") if isinstance(out, str) else bytes(out)


st.title("FX Basket Journal (Lean PDF — No Trade Ledger)")

with st.sidebar:
    starting_balance = st.number_input("Starting Balance (USD)", value=5000.0, step=100.0)
    filter_revised = st.checkbox("Focus view on Revised 7 basket", value=False)
    n_sims = st.slider("Bootstrap batch runs", 200, 3000, 1000, step=200)

uploaded = st.file_uploader("Upload OANDA CSV export", type=["csv"])
if not uploaded:
    st.info("Upload your transactions CSV to compute basket analytics and export a ledger-free PDF.")
    st.stop()

df = parse_oanda_csv(uploaded.getvalue(), starting_balance)
view_df = df[df["basket"] == "Revised 7"].copy() if filter_revised else df.copy()

metrics = compute_metrics(view_df, starting_balance)
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Net P&L", f"${metrics['net_pnl']:.2f}")
c2.metric("Win Rate", f"{metrics['win_rate']:.1f}%")
c3.metric("Profit Factor", f"{metrics['profit_factor']:.2f}")
c4.metric("Max DD", f"${metrics['max_dd']:.2f}")
c5.metric("DD Duration", f"{metrics['max_dd_trades']} trades")
c6.metric("Conv. Fees", f"${metrics['conv_fees']:.2f}")

basket_df = (
    df.groupby("basket")
    .agg(
        trades=("net_pnl", "count"),
        win_pct=("net_pnl", lambda s: (s > 0).mean() * 100.0),
        net_pnl=("net_pnl", "sum"),
        avg_pnl=("net_pnl", "mean"),
    )
    .sort_values("net_pnl", ascending=False)
)

pair_df = (
    view_df.groupby("pair")
    .agg(
        trades=("net_pnl", "count"),
        win_pct=("net_pnl", lambda s: (s > 0).mean() * 100.0),
        net_pnl=("net_pnl", "sum"),
        avg_pnl=("net_pnl", "mean"),
        bracket_drag=("bracket_drag", "mean"),
        conv_fee=("conv_fee", "sum"),
    )
    .sort_values("net_pnl", ascending=False)
)

exit_df = (
    view_df.groupby("exit_reason")
    .agg(
        trades=("net_pnl", "count"),
        net_pnl=("net_pnl", "sum"),
        avg_pnl=("net_pnl", "mean"),
    )
    .sort_values("net_pnl", ascending=False)
)

hold_df = (
    view_df.groupby("hold_bucket")
    .agg(trades=("net_pnl", "count"), net_pnl=("net_pnl", "sum"), avg_pnl=("net_pnl", "mean"))
)

boot_med, boot_p95 = block_bootstrap_dd(view_df, n_sims=n_sims)
st.caption(
    f"Batch Bootstrap Drawdown ({n_sims} runs): Median **${boot_med:.2f}** | "
    f"95th-percentile worst **${boot_p95:.2f}**"
)

charts = make_charts(view_df)
st.image(charts[0], use_container_width=True)
col_l, col_r = st.columns(2)
col_l.image(charts[1], use_container_width=True)
col_r.image(charts[2], use_container_width=True)

st.subheader("Basket Cohort Comparison")
st.dataframe(basket_df, use_container_width=True)

st.subheader("Pair Diagnostics (incl. Bracket Slippage Drag)")
st.dataframe(pair_df, use_container_width=True)

st.subheader("Exit Mechanics & Hold-Time Buckets")
ec1, ec2 = st.columns(2)
ec1.dataframe(exit_df, use_container_width=True)
ec2.dataframe(hold_df, use_container_width=True)

pdf_bytes = build_pdf_summary(
    df=view_df,
    metrics=metrics,
    basket_df=basket_df,
    pair_df=pair_df,
    exit_df=exit_df,
    boot_med=boot_med,
    boot_p95=boot_p95,
    charts=charts,
)

st.download_button(
    label="Download Summary PDF (No Trade Ledger)",
    data=pdf_bytes,
    file_name=f"fx_summary_{datetime.utcnow():%Y%m%d}.pdf",
    mime="application/pdf",
)
