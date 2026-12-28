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


def _read_csv_flexible(uploaded_bytes: bytes) -> pd.DataFrame:
    text = uploaded_bytes.decode("utf-8-sig", errors="replace")
    lines = text.splitlines()

    # Locate the header row if an export includes leading metadata/title lines.
    header_idx = 0
    header_tokens = ("time", "date", "instrument", "pair", "symbol", "pl", "p&l", "pnl", "profit")
    for i, line in enumerate(lines[:15]):
        low = line.lower()
        if sum(tok in low for tok in header_tokens) >= 2 and ("," in line or ";" in line or "\t" in line):
            header_idx = i
            break

    sliced = "\n".join(lines[header_idx:])
    return pd.read_csv(io.StringIO(sliced), sep=None, engine="python")


def parse_oanda_csv(uploaded_bytes: bytes, starting_balance: float) -> pd.DataFrame:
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

    c_time = pick(
        "time",
        "timestamp",
        "close_time",
        "transaction_time",
        "transaction_date",
        "date",
        "date_utc",
        "close_date",
        "entry_time",
        "open_time",
    )
    c_inst = pick("instrument", "pair", "symbol", "currency_pair", "market", "contract")
    c_units = pick("units", "size", "quantity", "volume", "amount")
    c_pl = pick(
        "net_pnl",
        "net_p_l",
        "realized_pl",
        "realized_p_l",
        "realized_pnl",
        "profit_loss",
        "profit_and_loss",
        "pl",
        "p_l",
        "pnl",
    )
    c_fee = pick(
        "financing",
        "commission",
        "conv_fee",
        "conversion_fee",
        "swap",
        "fees",
        "fee",
        "account_transfer",
    )
    c_reason = pick("reason", "exit_reason", "type", "close_reason", "action")

    missing = [
        name
        for name, col in [("time/date", c_time), ("instrument/pair", c_inst), ("pl/net_pnl", c_pl)]
        if not col
    ]
    if missing:
        raise ValueError(
            f"Missing required column(s): {', '.join(missing)}. "
            f"Detected columns: {list(df.columns)}"
        )

    out = pd.DataFrame()
    out["close_time"] = pd.to_datetime(df[c_time], utc=True, errors="coerce")
    out["pair"] = df[c_inst].apply(normalize_pair)
    out["units"] = pd.to_numeric(df[c_units], errors="coerce").fillna(0.0) if c_units else 0.0
    out["direction"] = np.where(out["units"] >= 0, "Buy", "Sell")
    out["abs_units"] = out["units"].abs()

    gross_pl = pd.to_numeric(
        df[c_pl].astype(str).str.replace(r"[$,]", "", regex=True),
        errors="coerce",
    )
    conv_fee = (
        pd.to_numeric(
            df[c_fee].astype(str).str.replace(r"[$,]", "", regex=True),
            errors="coerce",
        ).fillna(0.0)
        if c_fee
        else 0.0
    )

    pl_key = re.sub(r"[^a-z0-9]+", "_", c_pl.lower()).strip("_")
    out["conv_fee"] = conv_fee
    out["net_pnl"] = gross_pl if "net" in pl_key else (gross_pl + conv_fee)

    if c_reason:
        out["exit_reason"] = df[c_reason].apply(normalize_exit_reason)
    else:
        out["exit_reason"] = np.where(
            out["net_pnl"] >= 9.5,
            "TAKE_PROFIT",
            np.where(out["net_pnl"] <= -9.5, "STOP_LOSS", "MANUAL_CLOSE"),
        )

    out = out.dropna(subset=["close_time", "net_pnl"]).sort_values("close_time").reset_index(drop=True)
    if out.empty:
        raise ValueError("CSV parsed, but 0 valid rows remained after timestamp/P&L conversion.")

    out["trade_num"] = np.arange(1, len(out) + 1)
    out["cum_pnl"] = out["net_pnl"].cumsum()
    out["balance"] = starting_balance + out["cum_pnl"]
    out["peak_pnl"] = out["cum_pnl"].cummax()
    out["drawdown"] = out["cum_pnl"] - out["peak_pnl"]
    out["basket"] = np.where(out["pair"].isin(REVISED_7_PAIRS), "Revised 7", "Excluded")
    out["usd_sign"] = out["pair"].map(USD_SIGN).fillna(0).astype(int)
    out["batch_key"] = out["close_time"].dt.floor("24h")

    is_bracket = out["exit_reason"].isin(["TAKE_PROFIT", "STOP_LOSS"])
    out["bracket_drag"] = np.where(is_bracket, out["net_pnl"].abs() - 10.0, np.nan)

    c_open = pick("open_time", "entry_time", "open_date")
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
    return float(np.percentile(dds, 50)), float(np.percentile(dds, 5))


def make_charts(df: pd.DataFrame) -> Tuple[bytes, bytes, bytes]:
    fig, ax = plt.subplots(figsize=(9, 3.2), dpi=180)
    ax.plot(df["trade_num"], df["cum_pnl"], color="#0f766e", lw=1.8, label="Cumulative Net P&L ($)")
    ax.fill_between(df["trade_num"], df["drawdown"], 0, color="#fda4af", alpha=0.55, label="Drawdown ($)")
    ax.axhline(0, color="#475569", lw=0.8, ls="--")
    ax.set_title("Cumulative Net P&L & Drawdown (All Account Trades)")
    ax.set_xlabel("Closed Trade #")
    ax.set_ylabel("USD ($)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    buf_eq = io.BytesIO()
    fig.savefig(buf_eq, format="png")
    plt.close(fig)

    pair_pnl = df.groupby("pair")["net_pnl"].sum().sort_values()
    colors = ["#0f766e" if v >= 0 else "#dc2626" for v in pair_pnl.values]
    fig, ax = plt.subplots(figsize=(9, 3.4), dpi=180)
    ax.barh(pair_pnl.index, pair_pnl.values, color=colors)
    ax.axvline(0, color="#475569", lw=0.8)
    ax.set_title("Net P&L by Pair ($)")
    ax.set_xlabel("USD ($)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    buf_pair = io.BytesIO()
    fig.savefig(buf_pair, format="png")
    plt.close(fig)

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


def _build_pdf_fpdf2(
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
    pdf.cell(0, 8, "FX Strategy & Basket Analytics (Full Account Summary)", ln=True)
    pdf.set_font("Helvetica", "", 9)
    period = f"{df['close_time'].min():%Y-%m-%d} to {df['close_time'].max():%Y-%m-%d}"
    pdf.cell(0, 5, f"Period: {period} | Trades: {metrics['trades']} | Ledger omitted for scale", ln=True)
    pdf.ln(2)

    pdf.set_font("Helvetica", "B", 9)
    summary_line = (
        f"Net P&L: ${metrics['net_pnl']:.2f} | Bal: ${metrics['ending_balance']:.2f} | "
        f"Win%: {metrics['win_rate']:.1f}% | PF: {metrics['profit_factor']:.2f} | "
        f"Max DD: ${metrics['max_dd']:.2f} ({metrics['max_dd_trades']} trades) | "
        f"Fees: ${metrics['conv_fees']:.2f}"
    )
    pdf.multi_cell(0, 5, summary_line)
    pdf.ln(2)

    temp_paths = []
    try:
        for png, h in zip(charts, (52, 54, 46)):
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                tmp.write(png)
                temp_paths.append(tmp.name)
            pdf.image(tmp.name, w=186, h=h)
            pdf.ln(1)
    finally:
        for p in temp_paths:
            if os.path.exists(p):
                os.remove(p)

    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(0, 6, "Basket Cohort Comparison (All Trades Preserved in Balance)", ln=True)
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


def _build_pdf_matplotlib_fallback(
    df: pd.DataFrame,
    metrics: dict,
    basket_df: pd.DataFrame,
    pair_df: pd.DataFrame,
    exit_df: pd.DataFrame,
    boot_med: float,
    boot_p95: float,
    charts: Tuple[bytes, bytes, bytes],
) -> bytes:
    buf = io.BytesIO()
    period = f"{df['close_time'].min():%Y-%m-%d} to {df['close_time'].max():%Y-%m-%d}"

    with PdfPages(buf) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.06, 0.95, "FX Strategy & Basket Analytics (Fallback PDF)", fontsize=14, fontweight="bold")
        fig.text(0.06, 0.925, f"Period: {period} | Trades: {metrics['trades']} | Ledger omitted", fontsize=9)
        summary_txt = (
            f"Net P&L: ${metrics['net_pnl']:.2f}  |  Bal: ${metrics['ending_balance']:.2f}  |  "
            f"Win%: {metrics['win_rate']:.1f}%  |  PF: {metrics['profit_factor']:.2f}  |  "
            f"Max DD: ${metrics['max_dd']:.2f} ({metrics['max_dd_trades']} trades)  |  "
            f"Fees: ${metrics['conv_fees']:.2f}"
        )
        fig.text(0.06, 0.898, summary_txt, fontsize=8.5, fontweight="bold")

        eq_img = plt.imread(io.BytesIO(charts[0]))
        pair_img = plt.imread(io.BytesIO(charts[1]))
        exit_img = plt.imread(io.BytesIO(charts[2]))

        for img, rect in [
            (eq_img, [0.06, 0.65, 0.88, 0.22]),
            (pair_img, [0.06, 0.40, 0.88, 0.23]),
            (exit_img, [0.06, 0.17, 0.88, 0.20]),
        ]:
            ax = fig.add_axes(rect)
            ax.imshow(img)
            ax.axis("off")

        footer = (
            f"Bootstrap DD: Median ${boot_med:.2f} / P95 ${boot_p95:.2f} | "
            f"Baskets: " + ", ".join(f"{k} ${v['net_pnl']:.2f}" for k, v in basket_df.iterrows())
        )
        fig.text(0.06, 0.11, footer, fontsize=8)
        pdf.savefig(fig)
        plt.close(fig)

        fig2 = plt.figure(figsize=(8.27, 11.69))
        lines = ["Pair & Exit Summary (All Trades)", ""]
        for pair_name, row in pair_df.iterrows():
            drag = "N/A" if pd.isna(row["bracket_drag"]) else f"{row['bracket_drag']:+.2f}"
            lines.append(
                f"{pair_name:<8}  N={int(row['trades']):>2}  Win={row['win_pct']:>5.1f}%  "
                f"Net=${row['net_pnl']:>7.2f}  Avg=${row['avg_pnl']:>5.2f}  Drag={drag}"
            )
        lines.append("")
        lines.append("Exit Mechanics:")
        for reason, row in exit_df.iterrows():
            lines.append(f"{reason:<14}  N={int(row['trades']):>3}  Net=${row['net_pnl']:>7.2f}  Avg=${row['avg_pnl']:>5.2f}")
        fig2.text(0.06, 0.94, "\n".join(lines), fontsize=8.5, family="monospace", va="top")
        pdf.savefig(fig2)
        plt.close(fig2)

    return buf.getvalue()


def build_pdf_summary(
    df: pd.DataFrame,
    metrics: dict,
    basket_df: pd.DataFrame,
    pair_df: pd.DataFrame,
    exit_df: pd.DataFrame,
    boot_med: float,
    boot_p95: float,
    charts: Tuple[bytes, bytes, bytes],
) -> Tuple[bytes, str]:
    if FPDF_AVAILABLE:
        return (
            _build_pdf_fpdf2(df, metrics, basket_df, pair_df, exit_df, boot_med, boot_p95, charts),
            "fpdf2",
        )
    return (
        _build_pdf_matplotlib_fallback(df, metrics, basket_df, pair_df, exit_df, boot_med, boot_p95, charts),
        "matplotlib PdfPages fallback (install fpdf2 for crisp layout)",
    )


st.title("FX Basket Journal (Full Account Totals, Lean PDF)")

if not FPDF_AVAILABLE:
    st.warning(
        "`fpdf2` is not installed in this Streamlit Cloud environment; PDF export is using the built-in "
        "`matplotlib` fallback so the app stays online. Add `fpdf2>=2.8.0` to `requirements.txt` and reboot."
    )

with st.sidebar:
    starting_balance = st.number_input("Starting Balance (USD)", value=5000.0, step=100.0)
    filter_revised = st.checkbox("Table view: Revised 7 only (KPIs/PDF stay full account)", value=False)
    n_sims = st.slider("Bootstrap batch runs", 200, 3000, 1000, step=200)

uploaded = st.file_uploader("Upload OANDA CSV export", type=["csv"])
if not uploaded:
    st.info("Upload your transactions CSV to compute basket analytics and export a ledger-free PDF.")
    st.stop()

try:
    df = parse_oanda_csv(uploaded.getvalue(), starting_balance)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

table_df = df[df["basket"] == "Revised 7"].copy() if filter_revised else df.copy()

metrics = compute_metrics(df, starting_balance)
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
    table_df.groupby("pair")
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

full_pair_df = (
    df.groupby("pair")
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
    df.groupby("exit_reason")
    .agg(
        trades=("net_pnl", "count"),
        net_pnl=("net_pnl", "sum"),
        avg_pnl=("net_pnl", "mean"),
    )
    .sort_values("net_pnl", ascending=False)
)

hold_df = (
    table_df.groupby("hold_bucket")
    .agg(trades=("net_pnl", "count"), net_pnl=("net_pnl", "sum"), avg_pnl=("net_pnl", "mean"))
)

boot_med, boot_p95 = block_bootstrap_dd(df, n_sims=n_sims)
st.caption(
    f"Batch Bootstrap Drawdown ({n_sims} runs, full account): Median **${boot_med:.2f}** | "
    f"95th-percentile worst **${boot_p95:.2f}**"
)

charts = make_charts(df)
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

pdf_bytes, pdf_engine = build_pdf_summary(
    df=df,
    metrics=metrics,
    basket_df=basket_df,
    pair_df=full_pair_df,
    exit_df=exit_df,
    boot_med=boot_med,
    boot_p95=boot_p95,
    charts=charts,
)

st.caption(f"PDF engine: {pdf_engine}")
st.download_button(
    label="Download Summary PDF (Full Account, No Ledger)",
    data=pdf_bytes,
    file_name=f"fx_summary_{datetime.now(timezone.utc):%Y%m%d}.pdf",
    mime="application/pdf",
)
