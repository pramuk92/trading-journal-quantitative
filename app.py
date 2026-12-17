import io
from collections import deque
from datetime import datetime

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# Matplotlib (for crisp static charts embedded in the PDF)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ReportLab (for formatted PDF generation)
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    PageBreak,
)

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="FX Trading Performance Dashboard",
    page_icon="📈",
    layout="wide",
)

st.title("📈 FX Trading Performance & Analytics")
st.markdown(
    "Upload your transaction history export (`.csv` or `.xlsx`, formatted for OANDA exports) "
    "to analyze currency pair performance, cumulative P&L, drawdown, streaks, exit types, holding durations, "
    "and export a complete **PDF Report**. "
    "*Independent personal analytics tool — not affiliated with or endorsed by OANDA.*"
)

# ---------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------
def format_duration(minutes: float) -> str:
    if pd.isna(minutes):
        return "N/A"
    if minutes < 60:
        return f"{minutes:.1f}m"
    hours = minutes / 60.0
    if hours < 24:
        return f"{hours:.1f}h"
    return f"{hours / 24.0:.1f}d"


def compute_streaks(results_series: pd.Series) -> tuple[int, int, str]:
    """Returns (max_win_streak, max_loss_streak, current_streak_label)."""
    max_w = max_l = cur_w = cur_l = 0
    last_label = "None"
    for r in results_series:
        if r == "Win":
            cur_w += 1
            cur_l = 0
            max_w = max(max_w, cur_w)
            last_label = f"{cur_w}W"
        elif r == "Loss":
            cur_l += 1
            cur_w = 0
            max_l = max(max_l, cur_l)
            last_label = f"{cur_l}L"
        else:
            cur_w = 0
            cur_l = 0
            last_label = "BE"
    return max_w, max_l, last_label


# ---------------------------------------------------------
# Data Loading & Processing
# ---------------------------------------------------------
@st.cache_data
def load_and_process_data(uploaded_file) -> dict:
    filename = uploaded_file.name.lower()
    if filename.endswith(".csv"):
        raw_df = pd.read_csv(uploaded_file)
    else:
        raw_df = pd.read_excel(uploaded_file)

    raw_df.columns = [str(c).strip().upper() for c in raw_df.columns]
    raw_df["ROW_ORDER"] = np.arange(len(raw_df))
    raw_df["TIMESTAMP"] = pd.to_datetime(raw_df["TRANSACTION DATE"], errors="coerce")
    raw_df = raw_df.sort_values(["TIMESTAMP", "ROW_ORDER"]).reset_index(drop=True)

    numeric_cols = [
        "PRICE", "UNITS", "ESTIMATED SPREAD COST", "STOP LOSS", "TAKE PROFIT",
        "TRAILING STOP", "FINANCING", "FUNDING RATE", "COMMISSION",
        "CONVERSION RATE", "CONVERSION FEE", "PL", "AMOUNT", "BALANCE",
    ]
    for col in numeric_cols:
        if col not in raw_df.columns:
            raw_df[col] = 0.0
        raw_df[col] = pd.to_numeric(raw_df[col], errors="coerce")

    transfers = raw_df[raw_df["TRANSACTION TYPE"] == "TRANSFER_FUNDS"]
    if not transfers.empty and pd.notna(transfers.iloc[0]["BALANCE"]):
        starting_balance = float(transfers.iloc[0]["BALANCE"])
    elif raw_df["BALANCE"].notna().any():
        first_valid = raw_df[raw_df["BALANCE"].notna()].iloc[0]
        starting_balance = float(first_valid["BALANCE"]) - float(first_valid["PL"] or 0.0)
    else:
        starting_balance = 0.0

    fills = raw_df[raw_df["TRANSACTION TYPE"] == "ORDER_FILL"].copy()
    fills["DETAILS"] = fills["DETAILS"].fillna("UNKNOWN").str.strip()
    fills["INSTRUMENT"] = fills["INSTRUMENT"].fillna("UNKNOWN").str.strip()
    fills["DIRECTION"] = fills["DIRECTION"].fillna("UNKNOWN").str.strip()

    for col in ["PL", "FINANCING", "COMMISSION", "CONVERSION FEE", "ESTIMATED SPREAD COST"]:
        fills[col] = fills[col].fillna(0.0)

    entry_details = {"MARKET_ORDER", "LIMIT_ORDER", "STOP_ORDER", "MARKET_IF_TOUCHED_ORDER"}
    is_entry = fills["DETAILS"].isin(entry_details) & (fills["PL"] == 0)

    entries_df = fills[is_entry].copy()
    closed_df = fills[~is_entry].copy()

    # FIFO matching for entry direction, entry price, hold time, and round-trip spread
    open_queues = {}
    for _, row in entries_df.iterrows():
        inst = row["INSTRUMENT"]
        open_queues.setdefault(inst, deque()).append({
            "open_time": row["TIMESTAMP"],
            "open_price": row["PRICE"],
            "entry_direction": row["DIRECTION"],
            "units": row["UNITS"],
            "entry_spread": row["ESTIMATED SPREAD COST"],
        })

    entry_dirs, open_times, open_prices, hold_minutes, total_spreads = [], [], [], [], []
    for _, row in closed_df.iterrows():
        inst = row["INSTRUMENT"]
        if inst in open_queues and len(open_queues[inst]) > 0:
            matched = open_queues[inst].popleft()
            entry_dirs.append(matched["entry_direction"])
            open_times.append(matched["open_time"])
            open_prices.append(matched["open_price"])
            total_spreads.append(matched["entry_spread"] + row["ESTIMATED SPREAD COST"])
            if pd.notna(row["TIMESTAMP"]) and pd.notna(matched["open_time"]):
                mins = (row["TIMESTAMP"] - matched["open_time"]).total_seconds() / 60.0
                hold_minutes.append(max(0.0, mins))
            else:
                hold_minutes.append(np.nan)
        else:
            inferred_dir = "Buy" if row["DIRECTION"] == "Sell" else ("Sell" if row["DIRECTION"] == "Buy" else "Unknown")
            entry_dirs.append(inferred_dir)
            open_times.append(pd.NaT)
            open_prices.append(np.nan)
            total_spreads.append(row["ESTIMATED SPREAD COST"])
            hold_minutes.append(np.nan)

    closed_df["TRADE_DIRECTION"] = entry_dirs
    closed_df["OPEN_TIME"] = open_times
    closed_df["OPEN_PRICE"] = open_prices
    closed_df["HOLD_MINUTES"] = hold_minutes
    closed_df["ROUND_TRIP_SPREAD"] = total_spreads

    # CONVERSION FEE is already included in PL in OANDA exports (do not subtract twice)
    closed_df["NET_PL"] = closed_df["PL"] + closed_df["FINANCING"] + closed_df["COMMISSION"]
    closed_df["PRE_CONV_PL"] = closed_df["PL"] - closed_df["CONVERSION FEE"]
    closed_df["RESULT"] = np.where(
        closed_df["NET_PL"] > 0, "Win", np.where(closed_df["NET_PL"] < 0, "Loss", "Breakeven")
    )

    open_positions = []
    for inst, q in open_queues.items():
        for item in q:
            open_positions.append({"INSTRUMENT": inst, **item})

    return {
        "raw": raw_df,
        "entries": entries_df,
        "closed": closed_df,
        "open_positions": pd.DataFrame(open_positions),
        "starting_balance": starting_balance,
    }


# ---------------------------------------------------------
# PDF Report Generation Function
# ---------------------------------------------------------
def fig_to_buf(fig) -> io.BytesIO:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf


def generate_pdf_report(
    df: pd.DataFrame,
    pair_stats: pd.DataFrame,
    exit_stats: pd.DataFrame,
    dir_stats: pd.DataFrame,
    daily_stats: pd.DataFrame,
    kpis: dict,
    starting_balance: float,
    file_label: str,
) -> bytes:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=landscape(letter),
        leftMargin=0.4 * inch,
        rightMargin=0.4 * inch,
        topMargin=0.4 * inch,
        bottomMargin=0.4 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleStyle", parent=styles["Heading1"], fontSize=18, textColor=colors.HexColor("#1F2937"), spaceAfter=4
    )
    subtitle_style = ParagraphStyle(
        "SubStyle", parent=styles["Normal"], fontSize=9, textColor=colors.HexColor("#6B7280"), spaceAfter=12
    )
    h2_style = ParagraphStyle(
        "H2Style", parent=styles["Heading2"], fontSize=13, textColor=colors.HexColor("#111827"), spaceBefore=10, spaceAfter=6
    )

    elements = []

    # Header
    date_min = df["TIMESTAMP"].min()
    date_max = df["TIMESTAMP"].max()
    date_range_str = (
        f"{date_min.strftime('%Y-%m-%d %H:%M')} to {date_max.strftime('%Y-%m-%d %H:%M')}"
        if pd.notna(date_min) and pd.notna(date_max)
        else "N/A"
    )
    elements.append(Paragraph("FX Trading Performance & Analytics Report", title_style))
    elements.append(
        Paragraph(
            f"Source File: {file_label} &nbsp;|&nbsp; Period: {date_range_str} &nbsp;|&nbsp; "
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')} &nbsp;|&nbsp; "
            f"Independent personal analytics report",
            subtitle_style,
        )
    )

    # KPI Summary Table
    elements.append(Paragraph("1. Account & Strategy Summary", h2_style))
    kpi_data = [
        ["Net Realized P&L", "Ending Balance", "Closed Trades", "Win Rate", "Profit Factor", "Max Drawdown"],
        [
            f"${kpis['net_pl']:,.2f}",
            f"${starting_balance + kpis['net_pl']:,.2f}" if starting_balance else "N/A",
            f"{kpis['total_trades']} ({kpis['wins']}W / {kpis['losses']}L)",
            f"{kpis['win_rate']:.1f}%",
            f"{kpis['profit_factor']:.2f}" if np.isfinite(kpis['profit_factor']) else "∞",
            f"${kpis['max_drawdown']:,.2f}",
        ],
        ["Avg Win", "Avg Loss", "Payoff Ratio", "Expectancy / Trade", "Max Streak (W / L)", "Avg Hold / Conv. Fees"],
        [
            f"${kpis['avg_win']:,.2f}",
            f"${kpis['avg_loss']:,.2f}",
            f"{kpis['payoff_ratio']:.2f}R" if np.isfinite(kpis['payoff_ratio']) else "∞",
            f"${kpis['expectancy']:,.2f}",
            f"{kpis['max_win_streak']}W / {kpis['max_loss_streak']}L (Cur: {kpis['cur_streak']})",
            f"{format_duration(kpis['avg_hold'])} | ${kpis['conv_fee_total']:,.2f}",
        ],
    ]
    kpi_table = Table(kpi_data, colWidths=[1.68 * inch] * 6)
    kpi_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A5F")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("BACKGROUND", (0, 2), (-1, 2), colors.HexColor("#334155")),
            ("TEXTCOLOR", (0, 2), (-1, 2), colors.white),
            ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#F8FAFC")),
            ("BACKGROUND", (0, 3), (-1, 3), colors.HexColor("#F8FAFC")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 2), (-1, 2), "Helvetica-Bold"),
            ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
            ("FONTNAME", (0, 3), (-1, 3), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ])
    )
    elements.append(kpi_table)
    elements.append(Spacer(1, 0.2 * inch))

    # Chart 1: Cumulative P&L and Drawdown
    fig1, ax1 = plt.subplots(figsize=(9.8, 3.0))
    ax1.plot(df["TRADE_NUM"], df["CUMULATIVE_NET_PL"], color="#009E73", linewidth=2.2, marker="o", markersize=3.5, label="Cumulative Net P&L ($)")
    ax1.fill_between(df["TRADE_NUM"], df["DRAWDOWN"], 0, color="#DC2626", alpha=0.22, label="Drawdown ($)")
    ax1.axhline(0, color="#64748B", linewidth=0.8, linestyle="--")
    ax1.set_title("Cumulative Net P&L & Drawdown by Trade Sequence", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Closed Trade #", fontsize=9)
    ax1.set_ylabel("USD ($)", fontsize=9)
    ax1.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", fontsize=8)
    elements.append(Image(fig_to_buf(fig1), width=10.1 * inch, height=3.1 * inch))

    elements.append(PageBreak())

    # Page 2: Currency Pair Charts + Table
    elements.append(Paragraph("2. Currency Pair Performance", h2_style))
    fig2, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(10.2, 3.1))

    # Net P&L bar chart
    bar_colors = ["#009E73" if v >= 0 else "#DC2626" for v in pair_stats["Net_PL"]]
    ax_l.bar(pair_stats["INSTRUMENT"], pair_stats["Net_PL"], color=bar_colors)
    ax_l.axhline(0, color="#334155", linewidth=0.8)
    ax_l.set_title("Net P&L by Currency Pair ($)", fontsize=10, fontweight="bold")
    ax_l.tick_params(axis="x", rotation=45, labelsize=7.5)
    ax_l.grid(axis="y", linestyle=":", alpha=0.5)

    # Stacked Win/Loss count
    ps_cnt = pair_stats.sort_values("Trades", ascending=False)
    ax_r.bar(ps_cnt["INSTRUMENT"], ps_cnt["Wins"], color="#009E73", label="Wins")
    ax_r.bar(ps_cnt["INSTRUMENT"], ps_cnt["Losses"], bottom=ps_cnt["Wins"], color="#DC2626", label="Losses")
    ax_r.set_title("Trade Count & Win/Loss Split by Pair", fontsize=10, fontweight="bold")
    ax_r.tick_params(axis="x", rotation=45, labelsize=7.5)
    ax_r.grid(axis="y", linestyle=":", alpha=0.5)
    ax_r.legend(fontsize=8)

    plt.tight_layout()
    elements.append(Image(fig_to_buf(fig2), width=10.1 * inch, height=3.1 * inch))
    elements.append(Spacer(1, 0.15 * inch))

    # Pair Breakdown Table
    pair_header = ["Pair", "Trades", "W / L", "Win %", "Net P&L", "Avg P&L", "Best", "Worst", "Avg Hold", "Est. Spread", "Conv. Fee"]
    pair_rows = [pair_header]
    for _, r in pair_stats.iterrows():
        pair_rows.append([
            r["INSTRUMENT"],
            str(int(r["Trades"])),
            f"{int(r['Wins'])} / {int(r['Losses'])}",
            f"{r['Win_Rate_%']:.1f}%",
            f"${r['Net_PL']:,.2f}",
            f"${r['Avg_Net_PL']:,.2f}",
            f"${r['Best_Trade']:,.2f}",
            f"${r['Worst_Trade']:,.2f}",
            r["Avg_Hold"],
            f"${r['Est_Spread']:,.2f}",
            f"${r['Conv_Fee']:,.2f}",
        ])
    pt_table = Table(pair_rows, colWidths=[0.95*inch, 0.65*inch, 0.75*inch, 0.7*inch, 0.95*inch, 0.9*inch, 0.9*inch, 0.9*inch, 0.8*inch, 0.95*inch, 0.9*inch])
    pt_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A5F")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.8),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    elements.append(pt_table)

    elements.append(PageBreak())

    # Page 3: Exit Mechanics, Direction & P&L Distribution
    elements.append(Paragraph("3. Exit Mechanics, Direction & P&L Distribution", h2_style))
    fig3, (ax_hist, ax_daily) = plt.subplots(1, 2, figsize=(10.2, 2.9))
    ax_hist.hist(df["NET_PL"], bins=15, color="#2563EB", edgecolor="white", alpha=0.85)
    ax_hist.axvline(0, color="#DC2626", linestyle="--", linewidth=1)
    ax_hist.set_title("Distribution of Trade Net P&L ($)", fontsize=10, fontweight="bold")
    ax_hist.set_xlabel("Net P&L ($)", fontsize=8.5)
    ax_hist.set_ylabel("Trade Count", fontsize=8.5)
    ax_hist.grid(axis="y", linestyle=":", alpha=0.5)

    d_colors = ["#009E73" if v >= 0 else "#DC2626" for v in daily_stats["Net_PL"]]
    ax_daily.bar(daily_stats["CLOSE_DATE"].astype(str), daily_stats["Net_PL"], color=d_colors)
    ax_daily.axhline(0, color="#334155", linewidth=0.8)
    ax_daily.set_title("Daily Net P&L ($)", fontsize=10, fontweight="bold")
    ax_daily.tick_params(axis="x", rotation=45, labelsize=7.5)
    ax_daily.grid(axis="y", linestyle=":", alpha=0.5)
    plt.tight_layout()
    elements.append(Image(fig_to_buf(fig3), width=10.1 * inch, height=2.9 * inch))
    elements.append(Spacer(1, 0.2 * inch))

    # Side-by-side Exit & Direction Tables
    exit_rows = [["Exit Reason", "Trades", "Net P&L", "Avg P&L"]]
    for _, r in exit_stats.iterrows():
        exit_rows.append([str(r["DETAILS"]), str(int(r["Trades"])), f"${r['Net_PL']:,.2f}", f"${r['Avg_PL']:,.2f}"])
    exit_tbl = Table(exit_rows, colWidths=[2.3*inch, 0.7*inch, 0.95*inch, 0.95*inch])
    exit_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A5F")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
    ]))

    dir_rows = [["Entry Direction", "Trades", "Win %", "Net P&L", "Avg P&L"]]
    for _, r in dir_stats.iterrows():
        dir_rows.append([str(r["TRADE_DIRECTION"]), str(int(r["Trades"])), f"{r['Win_Rate_%']:.1f}%", f"${r['Net_PL']:,.2f}", f"${r['Avg_PL']:,.2f}"])
    dir_tbl = Table(dir_rows, colWidths=[1.4*inch, 0.7*inch, 0.75*inch, 1.0*inch, 1.0*inch])
    dir_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#334155")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F9")]),
    ]))

    combo = Table([[exit_tbl, dir_tbl]], colWidths=[5.1 * inch, 5.0 * inch])
    combo.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
    elements.append(combo)

    elements.append(PageBreak())

    # Page 4+: Complete Closed Trades Ledger
    elements.append(Paragraph("4. Complete Closed Trades Ledger", h2_style))
    ledger_header = ["#", "Open Time", "Close Time", "Pair", "Dir", "Units", "Entry", "Exit", "Exit Reason", "Conv. Fee", "Net P&L", "Cum. P&L"]
    ledger_rows = [ledger_header]
    for _, r in df.iterrows():
        open_str = r["OPEN_TIME"].strftime("%m/%d %H:%M") if pd.notna(r["OPEN_TIME"]) else "N/A"
        close_str = r["TIMESTAMP"].strftime("%m/%d %H:%M") if pd.notna(r["TIMESTAMP"]) else "N/A"
        entry_str = f"{r['OPEN_PRICE']:.5g}" if pd.notna(r["OPEN_PRICE"]) else "N/A"
        exit_str = f"{r['PRICE']:.5g}" if pd.notna(r["PRICE"]) else "N/A"
        ledger_rows.append([
            str(int(r["TRADE_NUM"])),
            open_str,
            close_str,
            str(r["INSTRUMENT"]),
            str(r["TRADE_DIRECTION"]),
            f"{int(r['UNITS']):,}" if pd.notna(r["UNITS"]) else "",
            entry_str,
            exit_str,
            str(r["DETAILS"]).replace("MARKET_ORDER_TRADE_CLOSE", "MANUAL_CLOSE").replace("_ORDER", ""),
            f"${r['CONVERSION FEE']:,.2f}",
            f"${r['NET_PL']:,.2f}",
            f"${r['CUMULATIVE_NET_PL']:,.2f}",
        ])
    l_table = Table(
        ledger_rows,
        repeatRows=1,
        colWidths=[0.35*inch, 0.9*inch, 0.9*inch, 0.78*inch, 0.48*inch, 0.65*inch, 0.75*inch, 0.75*inch, 1.15*inch, 0.75*inch, 0.8*inch, 0.85*inch],
    )
    l_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A5F")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.2),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    elements.append(l_table)

    doc.build(elements)
    buffer.seek(0)
    return buffer.getvalue()


# ---------------------------------------------------------
# File Upload & Sidebar Filters
# ---------------------------------------------------------
uploaded_file = st.file_uploader(
    "Upload Transaction History (.csv or .xlsx)",
    type=["csv", "xlsx", "xls"],
)

if uploaded_file is None:
    st.info("👆 Upload your transaction history file above to generate the full report.")
    st.stop()

data = load_and_process_data(uploaded_file)
closed_all = data["closed"]
open_pos_df = data["open_positions"]
starting_balance = data["starting_balance"]

if closed_all.empty:
    st.warning("No closed trades (`ORDER_FILL` exits) were found in this file.")
    st.stop()

st.sidebar.header("Filter Trades")
all_instruments = sorted(closed_all["INSTRUMENT"].unique().tolist())
selected_instruments = st.sidebar.multiselect("Currency Pairs / Instruments", all_instruments, default=all_instruments)

all_directions = sorted(closed_all["TRADE_DIRECTION"].unique().tolist())
selected_directions = st.sidebar.multiselect("Trade Direction", all_directions, default=all_directions)

all_exits = sorted(closed_all["DETAILS"].unique().tolist())
selected_exits = st.sidebar.multiselect("Exit Type", all_exits, default=all_exits)

df = closed_all[
    (closed_all["INSTRUMENT"].isin(selected_instruments))
    & (closed_all["TRADE_DIRECTION"].isin(selected_directions))
    & (closed_all["DETAILS"].isin(selected_exits))
].copy()

if df.empty:
    st.warning("No trades match the selected filters.")
    st.stop()

df["TRADE_NUM"] = np.arange(1, len(df) + 1)
df["CUMULATIVE_PRE_CONV_PL"] = df["PRE_CONV_PL"].cumsum()
df["CUMULATIVE_NET_PL"] = df["NET_PL"].cumsum()
df["EQUITY"] = starting_balance + df["CUMULATIVE_NET_PL"]
df["DRAWDOWN"] = df["CUMULATIVE_NET_PL"] - df["CUMULATIVE_NET_PL"].cummax()
df["CLOSE_DATE"] = df["TIMESTAMP"].dt.date
df["CLOSE_HOUR"] = df["TIMESTAMP"].dt.hour

# ---------------------------------------------------------
# Calculate KPIs & Aggregates
# ---------------------------------------------------------
total_trades = len(df)
wins_df = df[df["NET_PL"] > 0]
losses_df = df[df["NET_PL"] < 0]

win_rate = (len(wins_df) / total_trades) * 100 if total_trades > 0 else 0.0
net_pl = df["NET_PL"].sum()
conv_fee_total = df["CONVERSION FEE"].sum()
est_spread_total = df["ROUND_TRIP_SPREAD"].sum()

gross_profit = wins_df["NET_PL"].sum()
gross_loss = abs(losses_df["NET_PL"].sum())
profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else np.inf

avg_win = wins_df["NET_PL"].mean() if not wins_df.empty else 0.0
avg_loss = losses_df["NET_PL"].mean() if not losses_df.empty else 0.0
payoff_ratio = (avg_win / abs(avg_loss)) if avg_loss != 0 else np.inf
expectancy = df["NET_PL"].mean()
max_drawdown = df["DRAWDOWN"].min()
recovery_factor = (net_pl / abs(max_drawdown)) if max_drawdown < 0 else np.inf
avg_hold = df["HOLD_MINUTES"].mean()
max_w_streak, max_l_streak, cur_streak = compute_streaks(df["RESULT"])

kpis = {
    "net_pl": net_pl,
    "total_trades": total_trades,
    "wins": len(wins_df),
    "losses": len(losses_df),
    "win_rate": win_rate,
    "profit_factor": profit_factor,
    "max_drawdown": max_drawdown,
    "recovery_factor": recovery_factor,
    "avg_win": avg_win,
    "avg_loss": avg_loss,
    "payoff_ratio": payoff_ratio,
    "expectancy": expectancy,
    "avg_hold": avg_hold,
    "conv_fee_total": conv_fee_total,
    "est_spread_total": est_spread_total,
    "max_win_streak": max_w_streak,
    "max_loss_streak": max_l_streak,
    "cur_streak": cur_streak,
}

pair_stats = (
    df.groupby("INSTRUMENT", as_index=False)
    .agg(
        Trades=("NET_PL", "count"),
        Wins=("NET_PL", lambda x: (x > 0).sum()),
        Losses=("NET_PL", lambda x: (x < 0).sum()),
        Pre_Conv_PL=("PRE_CONV_PL", "sum"),
        Conv_Fee=("CONVERSION FEE", "sum"),
        Financing=("FINANCING", "sum"),
        Net_PL=("NET_PL", "sum"),
        Avg_Net_PL=("NET_PL", "mean"),
        Best_Trade=("NET_PL", "max"),
        Worst_Trade=("NET_PL", "min"),
        Total_Units=("UNITS", "sum"),
        Est_Spread=("ROUND_TRIP_SPREAD", "sum"),
        Avg_Hold_Min=("HOLD_MINUTES", "mean"),
    )
    .sort_values("Net_PL", ascending=False)
)
pair_stats["Win_Rate_%"] = (pair_stats["Wins"] / pair_stats["Trades"]) * 100.0
pair_stats["Avg_Hold"] = pair_stats["Avg_Hold_Min"].apply(format_duration)

exit_stats = (
    df.groupby("DETAILS", as_index=False)
    .agg(Trades=("NET_PL", "count"), Net_PL=("NET_PL", "sum"), Avg_PL=("NET_PL", "mean"))
    .sort_values("Trades", ascending=False)
)

dir_stats = (
    df.groupby("TRADE_DIRECTION", as_index=False)
    .agg(
        Trades=("NET_PL", "count"),
        Wins=("NET_PL", lambda x: (x > 0).sum()),
        Net_PL=("NET_PL", "sum"),
        Avg_PL=("NET_PL", "mean"),
    )
)
dir_stats["Win_Rate_%"] = (dir_stats["Wins"] / dir_stats["Trades"]) * 100.0

daily_stats = df.groupby("CLOSE_DATE", as_index=False).agg(Trades=("NET_PL", "count"), Net_PL=("NET_PL", "sum"))
hourly_stats = df.groupby("CLOSE_HOUR", as_index=False).agg(Trades=("NET_PL", "count"), Net_PL=("NET_PL", "sum"))

# ---------------------------------------------------------
# PDF Download Button (Right at the Top for Quick Export)
# ---------------------------------------------------------
pdf_bytes = generate_pdf_report(
    df=df,
    pair_stats=pair_stats,
    exit_stats=exit_stats,
    dir_stats=dir_stats,
    daily_stats=daily_stats,
    kpis=kpis,
    starting_balance=starting_balance,
    file_label=uploaded_file.name,
)

st.download_button(
    label="📄 Download Full Analysis as PDF Report",
    data=pdf_bytes,
    file_name=f"fx_trading_report_{datetime.now().strftime('%Y%m%d')}.pdf",
    mime="application/pdf",
    type="primary",
)

# ---------------------------------------------------------
# Top-Level KPI Metrics
# ---------------------------------------------------------
st.subheader("Account & Strategy Overview")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Net Realized P&L", f"${net_pl:,.2f}", delta=f"Ending Bal: ${starting_balance + net_pl:,.2f}" if starting_balance else None)
c2.metric("Closed Trades", f"{total_trades}", delta=f"{len(wins_df)}W / {len(losses_df)}L")
c3.metric("Win Rate", f"{win_rate:.1f}%")
c4.metric("Profit Factor", f"{profit_factor:.2f}" if np.isfinite(profit_factor) else "∞")
c5.metric("Max Drawdown", f"${max_drawdown:,.2f}", delta=f"Recovery: {recovery_factor:.2f}x" if np.isfinite(recovery_factor) else None, delta_color="off")

c6, c7, c8, c9, c10 = st.columns(5)
c6.metric("Avg Win / Loss", f"${avg_win:,.2f} / ${avg_loss:,.2f}")
c7.metric("Payoff Ratio", f"{payoff_ratio:.2f}R" if np.isfinite(payoff_ratio) else "∞")
c8.metric("Expectancy / Trade", f"${expectancy:,.2f}")
c9.metric("Streaks (Max W / L)", f"{max_w_streak}W / {max_l_streak}L", delta=f"Current: {cur_streak}", delta_color="off")
c10.metric("Avg Hold | Conv. Fees", f"{format_duration(avg_hold)} | ${conv_fee_total:,.2f}")

if not open_pos_df.empty:
    st.info(f"ℹ️ **Open Positions Detected:** {len(open_pos_df)} position(s) opened in this file have not been closed yet ({', '.join(open_pos_df['INSTRUMENT'].unique())}).")

st.divider()

# ---------------------------------------------------------
# Cumulative P&L & Drawdown Charts
# ---------------------------------------------------------
st.subheader("Cumulative P&L & Equity Curve")
tab_trade_seq, tab_time_seq = st.tabs(["By Trade Sequence (Recommended for Batch Closes)", "By Timestamp"])

with tab_trade_seq:
    fig_cum_seq = go.Figure()
    fig_cum_seq.add_trace(
        go.Scatter(
            x=df["TRADE_NUM"],
            y=df["CUMULATIVE_NET_PL"],
            mode="lines+markers",
            name="Cumulative Net P&L",
            line=dict(color="#00CC96", width=2.5),
            hovertemplate="Trade #%{x}<br>Pair: %{customdata[0]}<br>Trade Net P&L: $%{customdata[1]:.2f}<br>Cum. Net P&L: $%{y:.2f}<extra></extra>",
            customdata=df[["INSTRUMENT", "NET_PL"]],
        )
    )
    fig_cum_seq.add_trace(
        go.Scatter(
            x=df["TRADE_NUM"],
            y=df["DRAWDOWN"],
            mode="lines",
            name="Drawdown",
            fill="tozeroy",
            line=dict(color="#EF553B", width=1.5, dash="dot"),
            hovertemplate="Trade #%{x}<br>Drawdown: $%{y:.2f}<extra></extra>",
        )
    )
    fig_cum_seq.update_layout(xaxis_title="Closed Trade Number", yaxis_title="Amount ($)", hovermode="x unified", height=420)
    st.plotly_chart(fig_cum_seq, use_container_width=True)

with tab_time_seq:
    fig_cum_time = px.line(
        df, x="TIMESTAMP", y="CUMULATIVE_NET_PL", markers=True,
        labels={"TIMESTAMP": "Close Timestamp", "CUMULATIVE_NET_PL": "Cumulative Net P&L ($)"},
    )
    fig_cum_time.update_traces(line_color="#00CC96", line_width=2.5)
    fig_cum_time.update_layout(height=420)
    st.plotly_chart(fig_cum_time, use_container_width=True)

st.divider()

# ---------------------------------------------------------
# Currency Pair Breakdown
# ---------------------------------------------------------
st.subheader("Performance by Currency Pair")
col_chart1, col_chart2 = st.columns(2)
with col_chart1:
    fig_pair_pl = px.bar(
        pair_stats, x="INSTRUMENT", y="Net_PL", color="Net_PL",
        color_continuous_scale=["#EF553B", "#FECB52", "#00CC96"], text_auto=".2f",
        title="Net P&L by Currency Pair ($)", labels={"INSTRUMENT": "Currency Pair", "Net_PL": "Net P&L ($)"},
    )
    fig_pair_pl.update_layout(coloraxis_showscale=False, height=380)
    st.plotly_chart(fig_pair_pl, use_container_width=True)

with col_chart2:
    fig_pair_cnt = px.bar(
        pair_stats.sort_values("Trades", ascending=False), x="INSTRUMENT", y=["Wins", "Losses"],
        title="Trade Count & Win/Loss Split by Currency Pair",
        labels={"INSTRUMENT": "Currency Pair", "value": "Number of Trades", "variable": "Outcome"},
        color_discrete_map={"Wins": "#00CC96", "Losses": "#EF553B"}, barmode="stack",
    )
    fig_pair_cnt.update_layout(height=380)
    st.plotly_chart(fig_pair_cnt, use_container_width=True)

display_pair_cols = [
    "INSTRUMENT", "Trades", "Wins", "Losses", "Win_Rate_%",
    "Net_PL", "Avg_Net_PL", "Best_Trade", "Worst_Trade", "Avg_Hold", "Est_Spread", "Conv_Fee",
]
st.dataframe(
    pair_stats[display_pair_cols].style.format({
        "Win_Rate_%": "{:.1f}%", "Net_PL": "${:,.2f}", "Avg_Net_PL": "${:,.2f}",
        "Best_Trade": "${:,.2f}", "Worst_Trade": "${:,.2f}", "Est_Spread": "${:,.2f}", "Conv_Fee": "${:,.2f}",
    }),
    use_container_width=True, hide_index=True,
)

st.divider()

# ---------------------------------------------------------
# Exit Mechanics, Direction & P&L Distribution
# ---------------------------------------------------------
st.subheader("Exit Mechanics, Direction & P&L Distribution")
col_exit, col_dir, col_hist = st.columns(3)

with col_exit:
    fig_exit = px.pie(exit_stats, names="DETAILS", values="Trades", hole=0.45, title="Trade Exits by Order Type")
    fig_exit.update_layout(height=340)
    st.plotly_chart(fig_exit, use_container_width=True)
    st.dataframe(exit_stats.style.format({"Net_PL": "${:,.2f}", "Avg_PL": "${:,.2f}"}), use_container_width=True, hide_index=True)

with col_dir:
    fig_dir = px.bar(
        dir_stats, x="TRADE_DIRECTION", y="Net_PL", color="TRADE_DIRECTION", text_auto=".2f",
        title="Net P&L by Entry Direction", labels={"TRADE_DIRECTION": "Entry Direction", "Net_PL": "Net P&L ($)"},
    )
    fig_dir.update_layout(showlegend=False, height=340)
    st.plotly_chart(fig_dir, use_container_width=True)
    st.dataframe(
        dir_stats[["TRADE_DIRECTION", "Trades", "Wins", "Win_Rate_%", "Net_PL", "Avg_PL"]].style.format(
            {"Win_Rate_%": "{:.1f}%", "Net_PL": "${:,.2f}", "Avg_PL": "${:,.2f}"}
        ),
        use_container_width=True, hide_index=True,
    )

with col_hist:
    fig_hist = px.histogram(
        df, x="NET_PL", nbins=15, title="Distribution of Trade Net P&L ($)",
        labels={"NET_PL": "Net P&L ($)"}, color_discrete_sequence=["#2563EB"],
    )
    fig_hist.add_vline(x=0, line_dash="dash", line_color="#EF553B")
    fig_hist.update_layout(height=340)
    st.plotly_chart(fig_hist, use_container_width=True)

st.divider()

# ---------------------------------------------------------
# Daily & Hourly Performance
# ---------------------------------------------------------
st.subheader("Time-Based Performance")
col_daily, col_hourly = st.columns(2)
with col_daily:
    fig_daily = px.bar(
        daily_stats, x="CLOSE_DATE", y="Net_PL", color="Net_PL",
        color_continuous_scale=["#EF553B", "#00CC96"], text_auto=".2f",
        title="Daily Net P&L ($)", labels={"CLOSE_DATE": "Date", "Net_PL": "Net P&L ($)"},
    )
    fig_daily.update_layout(coloraxis_showscale=False, height=350)
    st.plotly_chart(fig_daily, use_container_width=True)

with col_hourly:
    fig_hourly = px.bar(
        hourly_stats, x="CLOSE_HOUR", y="Net_PL", text_auto=".2f",
        title="Net P&L by Close Hour (File Timezone)", labels={"CLOSE_HOUR": "Hour of Day (0-23)", "Net_PL": "Net P&L ($)"},
    )
    fig_hourly.update_layout(height=350)
    st.plotly_chart(fig_hourly, use_container_width=True)

st.divider()

# ---------------------------------------------------------
# Closed Trades Ledger & CSV Export
# ---------------------------------------------------------
st.subheader("Closed Trades Ledger")
log_cols = [
    "TRADE_NUM", "OPEN_TIME", "TIMESTAMP", "INSTRUMENT", "TRADE_DIRECTION",
    "UNITS", "OPEN_PRICE", "PRICE", "DETAILS", "CONVERSION FEE", "FINANCING",
    "NET_PL", "CUMULATIVE_NET_PL", "BALANCE",
]
renamed_log = df[log_cols].rename(columns={
    "TRADE_NUM": "#", "OPEN_TIME": "Open Time", "TIMESTAMP": "Close Time",
    "INSTRUMENT": "Pair", "TRADE_DIRECTION": "Direction", "OPEN_PRICE": "Entry Price",
    "PRICE": "Exit Price", "DETAILS": "Exit Reason", "CONVERSION FEE": "Conv. Fee (Incl.)",
    "NET_PL": "Net P&L", "CUMULATIVE_NET_PL": "Cum. Net P&L",
})
st.dataframe(renamed_log, use_container_width=True, hide_index=True)

st.download_button(
    label="⬇️ Download Processed Trade Log (CSV)",
    data=renamed_log.to_csv(index=False).encode("utf-8"),
    file_name="fx_processed_trades.csv",
    mime="text/csv",
)
