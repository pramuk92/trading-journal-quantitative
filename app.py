import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from collections import deque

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
    "to analyze currency pair performance, cumulative P&L, drawdown, exit types, and holding durations. "
    "*Independent personal analytics tool — not affiliated with or endorsed by OANDA.*"
)

# ---------------------------------------------------------
# Data Loading & Processing Functions
# ---------------------------------------------------------
@st.cache_data
def load_and_process_data(uploaded_file) -> dict:
    filename = uploaded_file.name.lower()
    if filename.endswith(".csv"):
        raw_df = pd.read_csv(uploaded_file)
    else:
        raw_df = pd.read_excel(uploaded_file)

    # Standardize column names
    raw_df.columns = [str(c).strip().upper() for c in raw_df.columns]

    # Parse timestamps while preserving row order (earliest at top, recent at bottom)
    raw_df["ROW_ORDER"] = np.arange(len(raw_df))
    raw_df["TIMESTAMP"] = pd.to_datetime(raw_df["TRANSACTION DATE"], errors="coerce")
    raw_df = raw_df.sort_values(["TIMESTAMP", "ROW_ORDER"]).reset_index(drop=True)

    # Ensure numeric columns exist and are properly typed
    numeric_cols = [
        "PRICE",
        "UNITS",
        "ESTIMATED SPREAD COST",
        "STOP LOSS",
        "TAKE PROFIT",
        "TRAILING STOP",
        "FINANCING",
        "FUNDING RATE",
        "COMMISSION",
        "CONVERSION RATE",
        "CONVERSION FEE",
        "PL",
        "AMOUNT",
        "BALANCE",
    ]
    for col in numeric_cols:
        if col not in raw_df.columns:
            raw_df[col] = 0.0
        raw_df[col] = pd.to_numeric(raw_df[col], errors="coerce")

    # Separate funding/transfer rows to get starting capital if available
    transfers = raw_df[raw_df["TRANSACTION TYPE"] == "TRANSFER_FUNDS"]
    starting_balance = None
    if not transfers.empty and pd.notna(transfers.iloc[0]["BALANCE"]):
        starting_balance = float(transfers.iloc[0]["BALANCE"])
    elif raw_df["BALANCE"].notna().any():
        first_valid = raw_df[raw_df["BALANCE"].notna()].iloc[0]
        starting_balance = float(first_valid["BALANCE"]) - float(first_valid["PL"] or 0.0)
    else:
        starting_balance = 0.0

    # Filter to ORDER_FILL rows (actual executions)
    fills = raw_df[raw_df["TRANSACTION TYPE"] == "ORDER_FILL"].copy()
    fills["DETAILS"] = fills["DETAILS"].fillna("UNKNOWN").str.strip()
    fills["INSTRUMENT"] = fills["INSTRUMENT"].fillna("UNKNOWN").str.strip()
    fills["DIRECTION"] = fills["DIRECTION"].fillna("UNKNOWN").str.strip()

    # Fill NaNs in cost/PL columns with 0 for calculations
    for col in ["PL", "FINANCING", "COMMISSION", "CONVERSION FEE", "ESTIMATED SPREAD COST"]:
        fills[col] = fills[col].fillna(0.0)

    # Classify fills into Trade Entries vs. Trade Exits
    # Opening fills have DETAILS == 'MARKET_ORDER' (or LIMIT/STOP entry) and PL == 0
    entry_details = {"MARKET_ORDER", "LIMIT_ORDER", "STOP_ORDER", "MARKET_IF_TOUCHED_ORDER"}
    is_entry = fills["DETAILS"].isin(entry_details) & (fills["PL"] == 0)

    entries_df = fills[is_entry].copy()
    closed_df = fills[~is_entry].copy()

    # FIFO Matching to link entries with exits for original trade direction & hold duration
    open_queues = {}
    for _, row in entries_df.iterrows():
        inst = row["INSTRUMENT"]
        open_queues.setdefault(inst, deque()).append(
            {
                "open_time": row["TIMESTAMP"],
                "open_price": row["PRICE"],
                "entry_direction": row["DIRECTION"],
                "units": row["UNITS"],
                "entry_spread": row["ESTIMATED SPREAD COST"],
            }
        )

    entry_dirs = []
    open_times = []
    open_prices = []
    hold_minutes = []
    total_spreads = []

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
            # Fallback if trade was opened prior to the uploaded export window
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

    # In OANDA exports, CONVERSION FEE is already included in PL (do not subtract twice).
    # Only add FINANCING and COMMISSION (which are 0 on standard zero-commission FX accounts).
    closed_df["NET_PL"] = (
        closed_df["PL"]
        + closed_df["FINANCING"]
        + closed_df["COMMISSION"]
    )
    # Pre-conversion P&L (before currency conversion fee was deducted)
    closed_df["PRE_CONV_PL"] = closed_df["PL"] - closed_df["CONVERSION FEE"]

    closed_df["RESULT"] = np.where(
        closed_df["NET_PL"] > 0, "Win", np.where(closed_df["NET_PL"] < 0, "Loss", "Breakeven")
    )
    closed_df["TRADE_NUM"] = np.arange(1, len(closed_df) + 1)
    closed_df["CUMULATIVE_PRE_CONV_PL"] = closed_df["PRE_CONV_PL"].cumsum()
    closed_df["CUMULATIVE_NET_PL"] = closed_df["NET_PL"].cumsum()
    closed_df["EQUITY"] = starting_balance + closed_df["CUMULATIVE_NET_PL"]

    # Drawdown calculation on Cumulative Net P&L
    running_peak = closed_df["CUMULATIVE_NET_PL"].cummax()
    closed_df["DRAWDOWN"] = closed_df["CUMULATIVE_NET_PL"] - running_peak

    # Any still-open positions remaining in queues
    open_positions = []
    for inst, q in open_queues.items():
        for item in q:
            open_positions.append({"INSTRUMENT": inst, **item})
    open_positions_df = pd.DataFrame(open_positions)

    return {
        "raw": raw_df,
        "entries": entries_df,
        "closed": closed_df,
        "open_positions": open_positions_df,
        "starting_balance": starting_balance,
    }


def format_duration(minutes: float) -> str:
    if pd.isna(minutes):
        return "N/A"
    if minutes < 60:
        return f"{minutes:.1f}m"
    hours = minutes / 60.0
    if hours < 24:
        return f"{hours:.1f}h"
    return f"{hours / 24.0:.1f}d"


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

# Sidebar Filters
st.sidebar.header("Filter Trades")
all_instruments = sorted(closed_all["INSTRUMENT"].unique().tolist())
selected_instruments = st.sidebar.multiselect(
    "Currency Pairs / Instruments",
    options=all_instruments,
    default=all_instruments,
)

all_directions = sorted(closed_all["TRADE_DIRECTION"].unique().tolist())
selected_directions = st.sidebar.multiselect(
    "Trade Direction",
    options=all_directions,
    default=all_directions,
)

all_exits = sorted(closed_all["DETAILS"].unique().tolist())
selected_exits = st.sidebar.multiselect(
    "Exit Type",
    options=all_exits,
    default=all_exits,
)

# Apply filters and recalculate cumulative metrics for filtered selection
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

# ---------------------------------------------------------
# Top-Level KPI Metrics
# ---------------------------------------------------------
total_trades = len(df)
wins = df[df["NET_PL"] > 0]
losses = df[df["NET_PL"] < 0]

win_rate = (len(wins) / total_trades) * 100 if total_trades > 0 else 0.0
net_pl = df["NET_PL"].sum()
pre_conv_pl = df["PRE_CONV_PL"].sum()
conv_fee_total = df["CONVERSION FEE"].sum()
financing_comm_total = (df["FINANCING"] + df["COMMISSION"]).sum()
est_spread_total = df["ROUND_TRIP_SPREAD"].sum()

gross_profit = wins["NET_PL"].sum()
gross_loss = abs(losses["NET_PL"].sum())
profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else np.inf

avg_win = wins["NET_PL"].mean() if not wins.empty else 0.0
avg_loss = losses["NET_PL"].mean() if not losses.empty else 0.0
expectancy = df["NET_PL"].mean()
max_drawdown = df["DRAWDOWN"].min()
avg_hold = df["HOLD_MINUTES"].mean()

st.subheader("Account & Strategy Overview")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Net Realized P&L", f"${net_pl:,.2f}", delta=f"Ending Bal: ${starting_balance + net_pl:,.2f}" if starting_balance else None)
c2.metric("Closed Trades", f"{total_trades}", delta=f"{len(wins)}W / {len(losses)}L")
c3.metric("Win Rate", f"{win_rate:.1f}%")
c4.metric("Profit Factor", f"{profit_factor:.2f}" if np.isfinite(profit_factor) else "∞")
c5.metric("Max Drawdown", f"${max_drawdown:,.2f}")

c6, c7, c8, c9, c10 = st.columns(5)
c6.metric("Avg Win", f"${avg_win:,.2f}")
c7.metric("Avg Loss", f"${avg_loss:,.2f}")
c8.metric("Expectancy / Trade", f"${expectancy:,.2f}")
c9.metric("Avg Hold Time", format_duration(avg_hold))
c10.metric("Included Conv. Fees", f"${conv_fee_total:,.2f}", delta=f"Est. Spread: ${est_spread_total:,.2f}", delta_color="off")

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
    fig_cum_seq.update_layout(
        xaxis_title="Closed Trade Number",
        yaxis_title="Amount ($)",
        hovermode="x unified",
        height=420,
        margin=dict(l=20, r=20, t=30, b=20),
    )
    st.plotly_chart(fig_cum_seq, use_container_width=True)

with tab_time_seq:
    fig_cum_time = px.line(
        df,
        x="TIMESTAMP",
        y="CUMULATIVE_NET_PL",
        markers=True,
        labels={"TIMESTAMP": "Close Timestamp", "CUMULATIVE_NET_PL": "Cumulative Net P&L ($)"},
    )
    fig_cum_time.update_traces(line_color="#00CC96", line_width=2.5)
    fig_cum_time.update_layout(height=420, margin=dict(l=20, r=20, t=30, b=20))
    st.plotly_chart(fig_cum_time, use_container_width=True)

st.divider()

# ---------------------------------------------------------
# Currency Pair Breakdown
# ---------------------------------------------------------
st.subheader("Performance by Currency Pair")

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

col_chart1, col_chart2 = st.columns(2)

with col_chart1:
    fig_pair_pl = px.bar(
        pair_stats,
        x="INSTRUMENT",
        y="Net_PL",
        color="Net_PL",
        color_continuous_scale=["#EF553B", "#FECB52", "#00CC96"],
        text_auto=".2f",
        title="Net P&L by Currency Pair ($)",
        labels={"INSTRUMENT": "Currency Pair", "Net_PL": "Net P&L ($)"},
    )
    fig_pair_pl.update_layout(coloraxis_showscale=False, height=380)
    st.plotly_chart(fig_pair_pl, use_container_width=True)

with col_chart2:
    fig_pair_cnt = px.bar(
        pair_stats.sort_values("Trades", ascending=False),
        x="INSTRUMENT",
        y=["Wins", "Losses"],
        title="Trade Count & Win/Loss Split by Currency Pair",
        labels={"INSTRUMENT": "Currency Pair", "value": "Number of Trades", "variable": "Outcome"},
        color_discrete_map={"Wins": "#00CC96", "Losses": "#EF553B"},
        barmode="stack",
    )
    fig_pair_cnt.update_layout(height=380)
    st.plotly_chart(fig_pair_cnt, use_container_width=True)

display_pair_cols = [
    "INSTRUMENT",
    "Trades",
    "Wins",
    "Losses",
    "Win_Rate_%",
    "Net_PL",
    "Avg_Net_PL",
    "Best_Trade",
    "Worst_Trade",
    "Avg_Hold",
    "Est_Spread",
    "Conv_Fee",
]

st.dataframe(
    pair_stats[display_pair_cols].style.format(
        {
            "Win_Rate_%": "{:.1f}%",
            "Net_PL": "${:,.2f}",
            "Avg_Net_PL": "${:,.2f}",
            "Best_Trade": "${:,.2f}",
            "Worst_Trade": "${:,.2f}",
            "Est_Spread": "${:,.2f}",
            "Conv_Fee": "${:,.2f}",
        }
    ),
    use_container_width=True,
    hide_index=True,
)

st.divider()

# ---------------------------------------------------------
# Exit Type & Direction Analysis
# ---------------------------------------------------------
st.subheader("Exit Mechanics & Direction Breakdown")

col_exit, col_dir = st.columns(2)

with col_exit:
    exit_stats = (
        df.groupby("DETAILS", as_index=False)
        .agg(
            Trades=("NET_PL", "count"),
            Net_PL=("NET_PL", "sum"),
            Avg_PL=("NET_PL", "mean"),
        )
        .sort_values("Trades", ascending=False)
    )
    fig_exit = px.pie(
        exit_stats,
        names="DETAILS",
        values="Trades",
        hole=0.45,
        title="Trade Exits by Order Type",
    )
    fig_exit.update_layout(height=340)
    st.plotly_chart(fig_exit, use_container_width=True)
    st.dataframe(
        exit_stats.style.format({"Net_PL": "${:,.2f}", "Avg_PL": "${:,.2f}"}),
        use_container_width=True,
        hide_index=True,
    )

with col_dir:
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

    fig_dir = px.bar(
        dir_stats,
        x="TRADE_DIRECTION",
        y="Net_PL",
        color="TRADE_DIRECTION",
        text_auto=".2f",
        title="Net P&L by Entry Direction (Long vs. Short)",
        labels={"TRADE_DIRECTION": "Entry Direction", "Net_PL": "Net P&L ($)"},
    )
    fig_dir.update_layout(showlegend=False, height=340)
    st.plotly_chart(fig_dir, use_container_width=True)
    st.dataframe(
        dir_stats[["TRADE_DIRECTION", "Trades", "Wins", "Win_Rate_%", "Net_PL", "Avg_PL"]].style.format(
            {"Win_Rate_%": "{:.1f}%", "Net_PL": "${:,.2f}", "Avg_PL": "${:,.2f}"}
        ),
        use_container_width=True,
        hide_index=True,
    )

st.divider()

# ---------------------------------------------------------
# Daily & Hourly Performance
# ---------------------------------------------------------
st.subheader("Time-Based Performance")

df["CLOSE_DATE"] = df["TIMESTAMP"].dt.date
df["CLOSE_HOUR"] = df["TIMESTAMP"].dt.hour

col_daily, col_hourly = st.columns(2)

with col_daily:
    daily_stats = (
        df.groupby("CLOSE_DATE", as_index=False)
        .agg(Trades=("NET_PL", "count"), Net_PL=("NET_PL", "sum"))
    )
    fig_daily = px.bar(
        daily_stats,
        x="CLOSE_DATE",
        y="Net_PL",
        color="Net_PL",
        color_continuous_scale=["#EF553B", "#00CC96"],
        text_auto=".2f",
        title="Daily Net P&L ($)",
        labels={"CLOSE_DATE": "Date", "Net_PL": "Net P&L ($)"},
    )
    fig_daily.update_layout(coloraxis_showscale=False, height=350)
    st.plotly_chart(fig_daily, use_container_width=True)

with col_hourly:
    hourly_stats = (
        df.groupby("CLOSE_HOUR", as_index=False)
        .agg(Trades=("NET_PL", "count"), Net_PL=("NET_PL", "sum"))
    )
    fig_hourly = px.bar(
        hourly_stats,
        x="CLOSE_HOUR",
        y="Net_PL",
        text_auto=".2f",
        title="Net P&L by Close Hour (File Timezone)",
        labels={"CLOSE_HOUR": "Hour of Day (0-23)", "Net_PL": "Net P&L ($)"},
    )
    fig_hourly.update_layout(height=350)
    st.plotly_chart(fig_hourly, use_container_width=True)

st.divider()

# ---------------------------------------------------------
# Closed Trade Log & CSV Export
# ---------------------------------------------------------
st.subheader("Closed Trades Ledger")

log_cols = [
    "TRADE_NUM",
    "OPEN_TIME",
    "TIMESTAMP",
    "INSTRUMENT",
    "TRADE_DIRECTION",
    "UNITS",
    "OPEN_PRICE",
    "PRICE",
    "DETAILS",
    "CONVERSION FEE",
    "FINANCING",
    "NET_PL",
    "CUMULATIVE_NET_PL",
    "BALANCE",
]

renamed_log = df[log_cols].rename(
    columns={
        "TRADE_NUM": "#",
        "OPEN_TIME": "Open Time",
        "TIMESTAMP": "Close Time",
        "INSTRUMENT": "Pair",
        "TRADE_DIRECTION": "Direction",
        "OPEN_PRICE": "Entry Price",
        "PRICE": "Exit Price",
        "DETAILS": "Exit Reason",
        "CONVERSION FEE": "Conv. Fee (Incl.)",
        "NET_PL": "Net P&L",
        "CUMULATIVE_NET_PL": "Cum. Net P&L",
    }
)

st.dataframe(renamed_log, use_container_width=True, hide_index=True)

csv_export = renamed_log.to_csv(index=False).encode("utf-8")
st.download_button(
    label="⬇️ Download Processed Trade Log (CSV)",
    data=csv_export,
    file_name="fx_processed_trades.csv",
    mime="text/csv",
)
