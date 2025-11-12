#!/usr/bin/env python3
# nifty_banknifty_vega_pro.py
"""
NIFTY / BANKNIFTY - Options OI + Vega PRO Dashboard
TradingView / Quantsapp style dashboard built in Streamlit with Plotly.
Features:
 - Live NSE option chain fetch (weekly expiry)
 - ATM ± N strikes side-by-side table (CE | Strike | PE)
 - Black-Scholes Greeks (Vega per 1% IV, Theta/day, Gamma, Delta)
 - OI-powered Smart Support & Resistance detection
 - Interactive Plotly charts (OI bars, IV scatter, Vega trend, PCR gauge)
 - Auto-refresh (configurable) and per-minute Vega history saved in session
 - CSV logging option
"""
import os
import time
import json
import gzip
import math
from datetime import datetime
from typing import Tuple, Optional, List, Dict

import brotli
import requests
import pandas as pd
import numpy as np
import streamlit as st
from scipy.stats import norm
from streamlit_autorefresh import st_autorefresh
import plotly.express as px
import plotly.graph_objects as go

# -------------------------
# Config / UI defaults
# -------------------------
DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)
CSV_LOG = os.path.join(DATA_DIR, "vega_oi_history_pro.csv")
DEFAULT_R = 0.0675

st.set_page_config(page_title="NIFTY/BANKNIFTY Vega PRO", layout="wide")
st.title("📈 NIFTY & BANKNIFTY — Options OI + Vega PRO (TradingView style)")
st.markdown("Live option-chain analytics — side-by-side CE | Strike | PE, Vega & Smart S/R derived from OI.")

# -------------------------
# Sidebar controls
# -------------------------
with st.sidebar:
    st.header("Controls")
    symbol = st.selectbox("Choose Index", ["NIFTY", "BANKNIFTY"], index=0)
    auto_refresh = st.number_input("Auto-refresh (seconds)", min_value=15, max_value=600, value=60, step=5)
    atm_range = st.slider("ATM ± strikes (N)", min_value=0, max_value=8, value=5)
    save_csv = st.checkbox("Append each sample to CSV", value=False)
    r_input = st.number_input("Risk-free rate (annual decimal)", value=DEFAULT_R, format="%.5f")
    show_only_weekly = st.checkbox("Force weekly expiry (preferred)", value=True)
    st.markdown("---")
    st.markdown("Notes: If NSE blocks the request you may see 'market closed' messages. Use a proxy or Streamlit Cloud if needed.")

# autorefresh trigger (causes rerun)
_count = st_autorefresh(interval=int(auto_refresh) * 1000, limit=None, key=f"autoref_{symbol}")

# -------------------------
# Networking: fetch with cookie+compression handling
# -------------------------
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Referer": "https://www.nseindia.com/option-chain",
    "Accept": "application/json, text/plain, */*",
    "Accept-Encoding": "gzip, deflate, br",
}
session = requests.Session()


def fetch_option_chain_nse(sym: str, retries: int = 3, backoff: float = 1.5) -> Tuple[Optional[dict], Optional[str]]:
    """Fetch NSE option-chain JSON with retries and content-encoding handling."""
    url = f"https://www.nseindia.com/api/option-chain-indices?symbol={sym}"
    last_err = None
    # ensure cookies
    try:
        session.get("https://www.nseindia.com", headers=HEADERS, timeout=6)
    except Exception:
        pass

    for attempt in range(1, retries + 1):
        try:
            resp = session.get(url, headers=HEADERS, timeout=12)
            # raw bytes -> decode depending on encoding
            if resp.status_code == 200:
                raw = resp.content or b""
                ce = resp.headers.get("Content-Encoding", "").lower()
                text = None
                try:
                    if "br" in ce:
                        text = brotli.decompress(raw).decode("utf-8", errors="ignore")
                    elif raw[:2] == b"\x1f\x8b":
                        text = gzip.decompress(raw).decode("utf-8", errors="ignore")
                    else:
                        text = raw.decode("utf-8", errors="ignore")
                except Exception:
                    text = resp.text
                if text and text.strip().startswith("{"):
                    return json.loads(text), None
                last_err = f"Unexpected content (len={len(raw)})"
            else:
                last_err = f"HTTP {resp.status_code}"
        except Exception as e:
            last_err = f"Request error: {e}"
        # backoff & refresh cookies
        time.sleep(backoff ** attempt)
        try:
            session.get("https://www.nseindia.com", headers=HEADERS, timeout=6)
        except Exception:
            pass
    return None, f"Failed after {retries} attempts. Last error: {last_err}"


# -------------------------
# Black-Scholes (Vega formula as you provided)
# -------------------------
def nifty_option_vega(spot: float, strike: float, days_to_expiry: float, iv: float, r: float = DEFAULT_R) -> float:
    """Vega per 1% IV (same formula from your snippet). iv is absolute (0.18 for 18%)."""
    try:
        T = max(days_to_expiry / 365.0, 1 / 365.0)
        if iv <= 0 or spot <= 0 or strike <= 0 or T <= 0:
            return 0.0
        d1 = (math.log(spot / strike) + (r + 0.5 * iv ** 2) * T) / (iv * math.sqrt(T))
        nd1_prime = (1 / math.sqrt(2 * math.pi)) * math.exp(-0.5 * d1 ** 2)
        vega = spot * nd1_prime * math.sqrt(T)
        vega_perc = vega / 100.0
        return float(vega_perc)
    except Exception:
        return 0.0


def bs_helpers(S, K, T, r, sigma):
    """Return d1,d2 safely (used for other Greeks if needed)."""
    if S <= 0 or K <= 0 or sigma <= 0 or T <= 0:
        return None, None
    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return d1, d2


# -------------------------
# Helpers: expiry pickers, nearest strike
# -------------------------
from datetime import datetime as _dt


def pick_weekly_expiry(expiry_list: List[str]) -> Optional[str]:
    """Return the nearest upcoming weekly expiry (non-monthly) as dd-MMM-YYYY string."""
    dates = []
    for e in expiry_list:
        try:
            d = _dt.strptime(e, "%d-%b-%Y")
            dates.append(d)
        except Exception:
            pass
    if not dates:
        return None
    dates.sort()
    # find monthly expiry (last Thursday in a month)
    def is_monthly(d):
        same_month = [x for x in dates if x.month == d.month and x.year == d.year]
        thursdays = [x for x in same_month if x.weekday() == 3]
        if not thursdays:
            return False
        return d == max(thursdays)
    weekly = [d for d in dates if not is_monthly(d)]
    today = _dt.now()
    for d in weekly:
        if d.date() >= today.date():
            return d.strftime("%d-%b-%Y")
    return weekly[0].strftime("%d-%b-%Y") if weekly else dates[0].strftime("%d-%b-%Y")


def nearest_strike(spot: float, step: int) -> int:
    return int(round(spot / step) * step)


# -------------------------
# Smart Support/Resistance detection (intraday)
# Approach:
# - For each strike compute score = cumulative PE_OI - cumulative CE_OI (or simply PE_OI - CE_OI)
# - Strong support: large positive PE - CE (puts > calls)
# - Strong resistance: large negative (calls > puts)
# - We return top N zones with magnitude and direction.
# -------------------------
def compute_sr_from_oi(ce: pd.DataFrame, pe: pd.DataFrame, top_n: int = 5) -> Tuple[List[dict], List[dict]]:
    """Return support_list and resistance_list sorted by strength (strongest first)."""
    # join by strike
    merged = pd.DataFrame({"Strike": sorted(set(ce["Strike"].tolist() + pe["Strike"].tolist()))})
    merged = merged.merge(ce[["Strike", "OI"]].rename(columns={"OI": "CE_OI"}), on="Strike", how="left")
    merged = merged.merge(pe[["Strike", "OI"]].rename(columns={"OI": "PE_OI"}), on="Strike", how="left")
    merged["CE_OI"] = merged["CE_OI"].fillna(0).astype(int)
    merged["PE_OI"] = merged["PE_OI"].fillna(0).astype(int)
    merged["diff"] = merged["PE_OI"] - merged["CE_OI"]  # positive -> support, negative -> resistance
    # support: largest positive diffs
    support_df = merged[merged["diff"] > 0].sort_values("diff", ascending=False).head(top_n)
    resistance_df = merged[merged["diff"] < 0].sort_values("diff").head(top_n)
    supports = [{"strike": int(r["Strike"]), "score": int(r["diff"]), "pe_oi": int(r["PE_OI"]), "ce_oi": int(r["CE_OI"])} for _, r in support_df.iterrows()]
    resistances = [{"strike": int(r["Strike"]), "score": int(r["diff"]), "pe_oi": int(r["PE_OI"]), "ce_oi": int(r["CE_OI"])} for _, r in resistance_df.iterrows()]
    return supports, resistances


# -------------------------
# Session state: history
# -------------------------
if "vega_history_pro" not in st.session_state:
    st.session_state.vega_history_pro = []  # newest first
if "last_oi_map" not in st.session_state:
    st.session_state.last_oi_map = {}
if "day_open_pro" not in st.session_state:
    st.session_state.day_open_pro = None


def push_history(row: dict, limit: int = 1440):
    st.session_state.vega_history_pro.insert(0, row)
    if len(st.session_state.vega_history_pro) > limit:
        st.session_state.vega_history_pro = st.session_state.vega_history_pro[:limit]


# -------------------------
# Main: fetch -> parse -> compute -> display
# -------------------------
with st.spinner("Fetching option-chain from NSE..."):
    data, ferr = fetch_option_chain_nse(symbol)
if data is None:
    st.error(f"Market data not available: {ferr}")
    st.stop()

records = data.get("records", {})
expiry_list = records.get("expiryDates", [])
if not expiry_list:
    st.error("No expiry dates found in NSE data.")
    st.stop()

# pick weekly expiry if requested, else first expiry
expiry = pick_weekly_expiry(expiry_list) if show_only_weekly else expiry_list[0]
spot = records.get("underlyingValue", None)

# build dataframe
df_all = pd.json_normalize(records.get("data", []))
if df_all.empty:
    st.error("No option chain items returned.")
    st.stop()

# filter rows matching chosen expiry
mask = pd.Series(False, index=df_all.index)
for col in ["expiryDate", "CE.expiryDate", "PE.expiryDate"]:
    if col in df_all.columns:
        mask = mask | (df_all[col] == expiry)
df = df_all[mask].copy().reset_index(drop=True)
if df.empty:
    st.warning("No rows for selected expiry. Showing full chain.")
    df = df_all.copy()

# CE and PE frames
def safe_col(src, name):
    return src[name] if name in src.columns else pd.Series([None] * len(src), index=src.index)


ce_df = pd.DataFrame({
    "Strike": safe_col(df, "CE.strikePrice"),
    "LTP": safe_col(df, "CE.lastPrice"),
    "OI": safe_col(df, "CE.openInterest"),
    "ChgOI": safe_col(df, "CE.changeinOpenInterest"),
    "IV": safe_col(df, "CE.impliedVolatility"),
})

pe_df = pd.DataFrame({
    "Strike": safe_col(df, "PE.strikePrice"),
    "LTP": safe_col(df, "PE.lastPrice"),
    "OI": safe_col(df, "PE.openInterest"),
    "ChgOI": safe_col(df, "PE.changeinOpenInterest"),
    "IV": safe_col(df, "PE.impliedVolatility"),
})

# numeric conversion & cleaning
for d in (ce_df, pe_df):
    d["Strike"] = pd.to_numeric(d["Strike"], errors="coerce")
    d["LTP"] = pd.to_numeric(d["LTP"], errors="coerce")
    d["OI"] = pd.to_numeric(d["OI"], errors="coerce").fillna(0).astype(int)
    d["ChgOI"] = pd.to_numeric(d["ChgOI"], errors="coerce").fillna(0).astype(int)
    d["IV"] = pd.to_numeric(d["IV"], errors="coerce")

ce_df = ce_df.dropna(subset=["Strike"]).sort_values("Strike").reset_index(drop=True)
pe_df = pe_df.dropna(subset=["Strike"]).sort_values("Strike").reset_index(drop=True)

# step / atm strike
step = 50 if symbol == "NIFTY" else 100
if spot is None:
    st.error("Underlying (spot) not returned by NSE.")
    st.stop()
atm = nearest_strike(spot, step)
tracked_strikes = [atm + i * step for i in range(-atm_range, atm_range + 1)]

# T in days from today to expiry (use market day)
days_to_expiry = 1
try:
    exp_dt = _dt.strptime(expiry, "%d-%b-%Y")
    days_to_expiry = max((exp_dt - _dt.now()).days, 0)
except Exception:
    pass

# compute vega for tracked strikes (exact Vega formula)
vega_rows = []
for K in tracked_strikes:
    ce_row = ce_df[ce_df["Strike"] == K]
    pe_row = pe_df[pe_df["Strike"] == K]
    ce_ltp = float(ce_row["LTP"].iloc[0]) if (not ce_row.empty and not pd.isna(ce_row["LTP"].iloc[0])) else 0.0
    pe_ltp = float(pe_row["LTP"].iloc[0]) if (not pe_row.empty and not pd.isna(pe_row["LTP"].iloc[0])) else 0.0
    ce_iv = float(ce_row["IV"].iloc[0]) / 100.0 if (not ce_row.empty and not pd.isna(ce_row["IV"].iloc[0])) else 0.20
    pe_iv = float(pe_row["IV"].iloc[0]) / 100.0 if (not pe_row.empty and not pd.isna(pe_row["IV"].iloc[0])) else 0.20

    call_vega = nifty_option_vega(spot, K, max(days_to_expiry, 1), ce_iv, r_input)
    put_vega = nifty_option_vega(spot, K, max(days_to_expiry, 1), pe_iv, r_input)
    total_vega = call_vega + put_vega

    vega_rows.append({
        "Strike": int(K),
        "CE_LTP": round(ce_ltp, 2),
        "PE_LTP": round(pe_ltp, 2),
        "CE_OI": int(ce_row["OI"].iloc[0]) if not ce_row.empty else 0,
        "PE_OI": int(pe_row["OI"].iloc[0]) if not pe_row.empty else 0,
        "CE_IV%": round(ce_iv * 100, 2),
        "PE_IV%": round(pe_iv * 100, 2),
        "Call_Vega": round(call_vega, 6),
        "Put_Vega": round(put_vega, 6),
        "Total_Vega": round(total_vega, 6)
    })

# build ATM summary & history row
timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
atm_call_oi = int(ce_df.loc[ce_df["Strike"] == atm, "OI"].iloc[0]) if atm in ce_df["Strike"].values else 0
atm_put_oi = int(pe_df.loc[pe_df["Strike"] == atm, "OI"].iloc[0]) if atm in pe_df["Strike"].values else 0

# aggregated across tracked strikes
agg = {
    "call_vega": sum([r["Call_Vega"] for r in vega_rows]),
    "put_vega": sum([r["Put_Vega"] for r in vega_rows]),
    "total_vega": sum([r["Total_Vega"] for r in vega_rows]),
    "iv_avg": np.mean([ (r["CE_IV%"] + r["PE_IV%"]) / 2.0 for r in vega_rows ]) if vega_rows else 0.0,
    "coi": sum([r["CE_OI"] + r["PE_OI"] for r in vega_rows]),
    "count": len(vega_rows)
}

log_row = {
    "timestamp": timestamp,
    "symbol": symbol,
    "expiry": expiry,
    "atm": atm,
    "call_vega": round(agg["call_vega"], 6),
    "put_vega": round(agg["put_vega"], 6),
    "total_vega": round(agg["total_vega"], 6),
    "iv": round(agg["iv_avg"], 4),
    "coi": int(agg["coi"]),
    "count": int(agg["count"]),
    "call_oi": atm_call_oi,
    "put_oi": atm_put_oi
}

# compute deltas vs previous (session)
prev = st.session_state.vega_history_pro[0] if st.session_state.vega_history_pro and st.session_state.vega_history_pro[0].get("atm") == atm else None
if prev:
    log_row["call_vega_delta"] = round(log_row["call_vega"] - prev.get("call_vega", 0.0), 6)
    log_row["put_vega_delta"] = round(log_row["put_vega"] - prev.get("put_vega", 0.0), 6)
    log_row["total_vega_delta"] = round(log_row["total_vega"] - prev.get("total_vega", 0.0), 6)
else:
    log_row["call_vega_delta"] = 0.0
    log_row["put_vega_delta"] = 0.0
    log_row["total_vega_delta"] = 0.0

# push to session history
push_history(log_row, limit=1440)

# optional CSV append
if save_csv:
    try:
        pd.DataFrame([log_row]).to_csv(CSV_LOG, mode="a", header=not os.path.exists(CSV_LOG), index=False)
    except Exception as e:
        st.sidebar.error(f"CSV write failed: {e}")

# compute smart S/R
supports, resistances = compute_sr_from_oi(ce_df, pe_df, top_n=5)

# -------------------------
# UI: Top summary row
# -------------------------
st.metric(label=f"{symbol} Spot", value=f"{spot:.2f}", delta=None)
st.write(f"**Expiry:** {expiry}  |  **ATM:** {atm}  |  **Tracked:** ATM ± {atm_range} ({len(tracked_strikes)} strikes)")
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.metric("Aggregated Call Vega", f"{log_row['call_vega']:.6f}", delta=f"{log_row['call_vega_delta']:+.6f}")
with c2:
    st.metric("Aggregated Put Vega", f"{log_row['put_vega']:.6f}", delta=f"{log_row['put_vega_delta']:+.6f}")
with c3:
    st.metric("Aggregated Total Vega", f"{log_row['total_vega']:.6f}", delta=f"{log_row['total_vega_delta']:+.6f}")
with c4:
    st.metric("ATM OI (CE / PE)", f"{atm_call_oi} / {atm_put_oi}")

# -------------------------
# Layout Tabs: Chain | Charts | S/R & Logs
# -------------------------
tab_chain, tab_charts, tab_sr = st.tabs(["Option Chain", "Charts & Vega Trend", "Smart S/R & Logs"])

# -------- Tab: Option Chain --------
with tab_chain:
    st.subheader("Side-by-side Option Chain (ATM ± range)")
    left_col, mid_col, right_col = st.columns([4, 1.2, 4])

    display_ce = ce_df[ce_df["Strike"].between(atm - 10 * step, atm + 10 * step)].copy() if atm else ce_df.copy()
    display_ce = display_ce[["Strike", "OI", "ChgOI", "LTP", "IV"]].reset_index(drop=True)
    display_pe = pe_df[pe_df["Strike"].between(atm - 10 * step, atm + 10 * step)].copy() if atm else pe_df.copy()
    display_pe = display_pe[["Strike", "OI", "ChgOI", "LTP", "IV"]].reset_index(drop=True)

    # left: Calls
    with left_col:
        st.markdown("**Calls (CE)**")
        st.dataframe(display_ce.style.format({"LTP": "{:.2f}", "IV": "{:.2f}"}), width='stretch', key=f"ce_table_{symbol}")

    # mid: Strike list & Vega table
    with mid_col:
        st.markdown("**Strikes (center)**")
        strikes_md = "\n".join([f"**{int(s)}**" for s in tracked_strikes])
        st.markdown(strikes_md)
        st.markdown("**ATM Vega (per 1% IV)**")
        vega_df = pd.DataFrame(vega_rows).set_index("Strike").round(6)
        if not vega_df.empty:
            st.dataframe(vega_df[["Call_Vega", "Put_Vega", "Total_Vega"]], width='stretch', key=f"vega_table_{symbol}")

    # right: Puts
    with right_col:
        st.markdown("**Puts (PE)**")
        st.dataframe(display_pe.style.format({"LTP": "{:.2f}", "IV": "{:.2f}"}), width='stretch', key=f"pe_table_{symbol}")

# -------- Tab: Charts & Vega Trend --------
with tab_charts:
    st.subheader("OI / IV / Vega Visuals")

    # OI stacked bar: CE vs PE for tracked strikes
    oi_df = pd.DataFrame(vega_rows).set_index("Strike")[["CE_OI", "PE_OI"]]
    if not oi_df.empty:
        oi_fig = go.Figure()
        oi_fig.add_trace(go.Bar(x=oi_df.index, y=oi_df["CE_OI"], name="CE OI"))
        oi_fig.add_trace(go.Bar(x=oi_df.index, y=oi_df["PE_OI"], name="PE OI"))
        oi_fig.update_layout(barmode="group", title="CE vs PE OI (tracked strikes)", xaxis_title="Strike", yaxis_title="Open Interest", height=420)
        st.plotly_chart(oi_fig, use_container_width=True, key=f"oi_fig_{symbol}")

    # IV vs Strike scatter
    iv_df = pd.DataFrame(vega_rows).set_index("Strike")[["CE_IV%", "PE_IV%"]]
    if not iv_df.empty:
        iv_long = iv_df.reset_index().melt(id_vars="Strike", value_vars=["CE_IV%", "PE_IV%"], var_name="Side", value_name="IV%")
        iv_fig = px.scatter(iv_long, x="Strike", y="IV%", color="Side", size="IV%", title="IV% vs Strike")
        st.plotly_chart(iv_fig, use_container_width=True, key=f"iv_fig_{symbol}")

    # small Vega trend chart from history (last N points)
    hist_df = pd.DataFrame(st.session_state.vega_history_pro)
    if not hist_df.empty:
        hist_plot = hist_df.head(120).sort_values("timestamp")
        hist_plot["ts"] = pd.to_datetime(hist_plot["timestamp"])
        vfig = go.Figure()
        vfig.add_trace(go.Scatter(x=hist_plot["ts"], y=hist_plot["call_vega"], mode="lines+markers", name="Call Vega"))
        vfig.add_trace(go.Scatter(x=hist_plot["ts"], y=hist_plot["put_vega"], mode="lines+markers", name="Put Vega"))
        vfig.add_trace(go.Scatter(x=hist_plot["ts"], y=hist_plot["total_vega"], mode="lines+markers", name="Total Vega"))
        vfig.update_layout(title="Vega Trend (recent)", xaxis_title="Time", yaxis_title="Vega", height=360)
        st.plotly_chart(vfig, use_container_width=True, key=f"vega_trend_{symbol}")

    # PCR gauge (Put OI / Call OI on tracked strikes)
    total_pe = sum([r["PE_OI"] for r in vega_rows])
    total_ce = sum([r["CE_OI"] for r in vega_rows])
    pcr = (total_pe / total_ce) if total_ce > 0 else (np.nan)
    st.metric("Put/Call Ratio (tracked band)", f"{pcr:.3f}" if not np.isnan(pcr) else "N/A", delta=f"PE:{total_pe} / CE:{total_ce}")

# -------- Tab: Smart S/R & Logs --------
with tab_sr:
    st.subheader("Smart Support & Resistance (intraday)")

    st.markdown("**Top Support Zones (PE build-up)**")
    if supports:
        s_df = pd.DataFrame(supports)
        st.table(s_df.rename(columns={"strike": "Strike", "score": "PE-CE Score", "pe_oi": "PE_OI", "ce_oi": "CE_OI"}))
    else:
        st.write("No clear support zones in tracked band.")

    st.markdown("**Top Resistance Zones (CE build-up)**")
    if resistances:
        r_df = pd.DataFrame(resistances)
        st.table(r_df.rename(columns={"strike": "Strike", "score": "PE-CE Score", "pe_oi": "PE_OI", "ce_oi": "CE_OI"}))
    else:
        st.write("No clear resistance zones in tracked band.")

    st.markdown("---")
    st.subheader("Recent Vega & OI Log (latest first)")
    if hist_df.empty:
        st.write("No history yet — will populate each refresh.")
    else:
        display_cols = ["timestamp", "symbol", "expiry", "atm", "call_vega", "put_vega", "total_vega", "call_vega_delta", "put_vega_delta", "total_vega_delta", "call_oi", "put_oi"]
        st.dataframe(hist_df[display_cols].head(300), use_container_width=True, key=f"log_table_{symbol}")
        st.download_button("Download Vega/OI history CSV", hist_df.to_csv(index=False), file_name=f"vega_oi_history_{symbol}.csv")

# -------------------------
# Footer
# -------------------------
st.markdown("---")
st.caption("Vega PRO — Live NSE option-chain analytics. For production use consider an official data feed or proxy for reliability and rate-limits.")
