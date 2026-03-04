"""
app.py
STOFS-2D-Global Mini Chatbot
Streamlit UI with basic RAG pipeline (LangChain + Gemini).

Run with:
    streamlit run app.py
"""

import os
import re
import json
import datetime
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

from data_loader import fetch_data, extract_station_data, fetch_observed_data
from rag_pipeline import build_context, generate_response

load_dotenv()

# Constants
CHAT_HISTORY_DIR = Path("chat_history")
CHAT_HISTORY_DIR.mkdir(exist_ok=True)
DEFAULT_DATE = datetime.date(2026, 1, 25)


# Chat history helpers functions
def get_history_path(username: str) -> Path:
    safe = "".join(c for c in username if c.isalnum() or c in "_-")
    return CHAT_HISTORY_DIR / f"{safe}_history.json"


def load_history(username: str) -> list[dict]:
    path = get_history_path(username)
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            return []
    return []


def save_history(username: str, messages: list[dict]) -> None:
    path = get_history_path(username)
    path.write_text(json.dumps(messages, indent=2, default=str))


def append_message(username: str, role: str, content: str) -> None:
    history = load_history(username)
    history.append({
        "role": role,
        "content": content,
        "timestamp": datetime.datetime.now().isoformat(),
    })
    save_history(username, history)


def parse_query_params(text: str) -> dict:
    """
    Extract a date (YYYYMMDD) and station ID from free-text user input.
    Supports formats: YYYY-MM-DD, MM/DD/YYYY, YYYYMMDD,
    "January 25, 2026", "Jan 25 2026", "25 Jan 2026", etc.
    Station: 7-digit number or the token after the word 'station'.
    """
    result: dict = {"date": None, "station": None}

    # --- date extraction (first match wins) ---
    # YYYY-MM-DD
    m = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", text)
    if m:
        try:
            result["date"] = datetime.datetime.strptime(m.group(1), "%Y-%m-%d").strftime("%Y%m%d")
        except ValueError:
            pass

    # MM/DD/YYYY
    if not result["date"]:
        m = re.search(r"\b(\d{1,2}/\d{1,2}/\d{4})\b", text)
        if m:
            try:
                result["date"] = datetime.datetime.strptime(m.group(1), "%m/%d/%Y").strftime("%Y%m%d")
            except ValueError:
                pass

    # YYYYMMDD (bare 8-digit starting with 20)
    if not result["date"]:
        m = re.search(r"\b(20\d{6})\b", text)
        if m:
            try:
                result["date"] = datetime.datetime.strptime(m.group(1), "%Y%m%d").strftime("%Y%m%d")
            except ValueError:
                pass

    # Month DD, YYYY  /  Month DD YYYY
    _MONTHS = (
        r"(?:January|February|March|April|May|June|July|August|September|"
        r"October|November|December|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
    )
    if not result["date"]:
        m = re.search(rf"({_MONTHS})\s+(\d{{1,2}}),?\s+(\d{{4}})", text, re.IGNORECASE)
        if m:
            raw = f"{m.group(1)} {m.group(2)} {m.group(3)}"
            for fmt in ("%B %d %Y", "%b %d %Y"):
                try:
                    result["date"] = datetime.datetime.strptime(raw, fmt).strftime("%Y%m%d")
                    break
                except ValueError:
                    continue

    # DD Month YYYY
    if not result["date"]:
        m = re.search(rf"(\d{{1,2}})\s+({_MONTHS}),?\s+(\d{{4}})", text, re.IGNORECASE)
        if m:
            raw = f"{m.group(2)} {m.group(1)} {m.group(3)}"
            for fmt in ("%B %d %Y", "%b %d %Y"):
                try:
                    result["date"] = datetime.datetime.strptime(raw, fmt).strftime("%Y%m%d")
                    break
                except ValueError:
                    continue

    # --- station extraction ---
    m = re.search(r"station\s+(\w+)", text, re.IGNORECASE)
    if m:
        result["station"] = m.group(1)
    else:
        m = re.search(r"\b(\d{7})\b", text)
        if m:
            result["station"] = m.group(1)

    return result


# Visualization function
def plot_station_data(df: pd.DataFrame, station: str, date_str: str) -> plt.Figure:
    """Render a clean line chart of hourly water levels."""
    fig, ax = plt.subplots(figsize=(9, 3.5))

    times = pd.to_datetime(df["time"])
    values = df["value"]

    ax.plot(times, values, color="#1a7abf", linewidth=2, marker="o",
            markersize=3.5, markerfacecolor="#0d5a8f")
    ax.fill_between(times, values, alpha=0.12, color="#1a7abf")

    # Reference line at 0
    ax.axhline(0, color="#aaa", linewidth=0.8, linestyle="--")

    ax.set_title(
        f"Station: {station}  |  Date: {pd.to_datetime(date_str, format='%Y%m%d').strftime('%Y-%m-%d')}",
        fontsize=11, fontweight="bold", pad=10,
    )
    ax.set_xlabel("Hour (UTC)", fontsize=9)
    ax.set_ylabel("Water Level (m)", fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H"))
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=3))
    plt.xticks(rotation=30, fontsize=8)
    plt.yticks(fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    return fig


# Page config
st.set_page_config(
    page_title="STOFS-2D-Global Chatbot",
    page_icon="🌊",
    layout="wide",
)

# Custom CSS
st.markdown("""
<style>
    /* Main layout */
    .block-container { padding-top: 1.5rem; }
    .stChatMessage { border-radius: 10px; }

    /* Sidebar: dark background */
    section[data-testid="stSidebar"] {
        background-color: #0E1117 !important;
    }

    /* All sidebar text → white */
    section[data-testid="stSidebar"] * {
        color: #F0F2F6 !important;
    }

    /* Sidebar headings */
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #FFFFFF !important;
        font-weight: 700 !important;
        letter-spacing: 0.01em;
    }

    /* Sidebar caption / small text */
    section[data-testid="stSidebar"] .stCaption,
    section[data-testid="stSidebar"] small {
        color: #A0AEC0 !important;
        font-size: 0.82rem !important;
    }

    /* Input labels: bold + bright */
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] .stTextInput label,
    section[data-testid="stSidebar"] .stDateInput label {
        color: #E2E8F0 !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
    }

    /* Input boxes: dark with light text */
    section[data-testid="stSidebar"] input {
        background-color: #1E2530 !important;
        color: #F0F2F6 !important;
        border: 1px solid #3A4556 !important;
        border-radius: 6px !important;
    }
    section[data-testid="stSidebar"] input:focus {
        border-color: #1a7abf !important;
        box-shadow: 0 0 0 2px #1a7abf44 !important;
    }

    /* Date picker text */
    section[data-testid="stSidebar"] .stDateInput div[data-baseweb="input"] {
        background-color: #1E2530 !important;
        border-color: #3A4556 !important;
    }

    /* Divider color */
    section[data-testid="stSidebar"] hr {
        border-color: #2D3748 !important;
    }

    /* Sidebar buttons */
    section[data-testid="stSidebar"] .stButton > button {
        border-radius: 6px !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        transition: opacity 0.15s ease;
    }
    section[data-testid="stSidebar"] .stButton > button:hover {
        opacity: 0.88;
    }

    /* Footer info block in sidebar */
    section[data-testid="stSidebar"] code {
        background-color: #1E2530 !important;
        color: #63B3ED !important;
        padding: 1px 5px;
        border-radius: 4px;
        font-size: 0.8rem;
    }

    /* Station badge (main area) */
    .station-badge {
        background: #1a7abf22;
        border-left: 3px solid #1a7abf;
        padding: 6px 12px;
        border-radius: 4px;
        font-size: 0.85rem;
        margin-bottom: 8px;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.image("https://www.noaa.gov/themes/custom/noaa_guswds/images/noaa_digital_logo.svg", width=120)
    st.markdown("## 🌊 STOFS-2D-Global")
    st.caption("Storm Surge & Water Level Chatbot")
    st.divider()

    username = st.text_input("👤 Username", value="user1", max_chars=30)
    selected_date = st.date_input(
        "📅 Forecast Date",
        value=DEFAULT_DATE,
        min_value=datetime.date(2024, 1, 1),
        max_value=datetime.date(2027, 12, 31),
    )
    station_name = st.text_input("🏷️ Station Name", value="8638610", max_chars=50,
                                 help="Enter NOAA station ID or name, e.g. 8638610")

    st.divider()
    fetch_btn = st.button("🔄 Fetch Data", use_container_width=True, type="primary")

    st.divider()
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        history_path = get_history_path(username)
        if history_path.exists():
            history_path.unlink()
        st.session_state.messages = []
        st.success("History cleared.")

    st.markdown("""
    <div style='font-size:0.78rem; color:#A0AEC0; margin-top:1rem; line-height:1.6;'>
    <span style='color:#E2E8F0; font-weight:600;'>Data source:</span><br>
    NOAA GESTOFS Public S3<br>
    <code style='background:#1E2530; color:#63B3ED; padding:1px 5px; border-radius:4px;'>noaa-gestofs-pds</code>
    </div>
    """, unsafe_allow_html=True)

# Session state — detect user switch and reload chat accordingly
if "current_user" not in st.session_state:
    st.session_state.current_user = username
    st.session_state.messages = load_history(username)

if st.session_state.current_user != username:
    st.session_state.current_user = username
    st.session_state.messages = load_history(username)
    st.rerun()

if "fetched_data" not in st.session_state:
    st.session_state.fetched_data = None
if "station_df" not in st.session_state:
    st.session_state.station_df = None
if "observed_df" not in st.session_state:
    st.session_state.observed_df = None
if "last_station" not in st.session_state:
    st.session_state.last_station = None
if "last_date" not in st.session_state:
    st.session_state.last_date = None

# Main area
st.markdown("# 🌊 STOFS-2D-Global Mini Chatbot")
st.caption(
    "Ask about water level skill, tidal trends, or storm surge for any station and date."
)

# Fetch data on button click
date_str = selected_date.strftime("%Y%m%d")

if fetch_btn:
    if not station_name.strip():
        st.warning("Please enter a station name or ID in the sidebar.")
    else:
        with st.spinner(f"Fetching NOAA data for station {station_name.strip()} on {selected_date} …"):
            fetched = fetch_data(date_str)
            df = extract_station_data(station_name.strip(), fetched)
            obs_df = fetch_observed_data(station_name.strip(), date_str)
            st.session_state.fetched_data = fetched
            st.session_state.station_df = df
            st.session_state.observed_df = obs_df
            st.session_state.last_station = station_name.strip()
            st.session_state.last_date = date_str

        if fetched["data_available"]:
            st.success(
                f"✅ Found {len(fetched['s3_keys'])} file(s) on S3 for {selected_date}."
            )
        else:
            st.info(
                "ℹ️ No files found on S3 for this date — showing realistic mock data."
            )
        if obs_df is not None:
            st.success(f"✅ Fetched {len(obs_df)} observed readings from NOAA CO-OPS.")
        else:
            st.info("ℹ️ No observed data available from NOAA CO-OPS for this station/date.")

# Show chart if data loaded
if st.session_state.station_df is not None:
    with st.expander("📊 Water Level Time Series", expanded=True):
        st.markdown(
            f'<div class="station-badge">Station: <b>{st.session_state.last_station}</b> '
            f'&nbsp;|&nbsp; Date: <b>{selected_date.strftime("%Y-%m-%d")}</b></div>',
            unsafe_allow_html=True,
        )
        fig = plot_station_data(
            st.session_state.station_df,
            st.session_state.last_station,
            date_str,
        )
        st.pyplot(fig, use_container_width=True)

        col1, col2, col3, col4 = st.columns(4)
        vals = st.session_state.station_df["value"]
        col1.metric("Min (m)", f"{vals.min():.3f}")
        col2.metric("Max (m)", f"{vals.max():.3f}")
        col3.metric("Mean (m)", f"{vals.mean():.3f}")
        col4.metric("Range (m)", f"{(vals.max() - vals.min()):.3f}")

st.divider()

# Chat messages
st.markdown("### 💬 Chat")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
placeholder_text = (
    f'e.g. "Show skill for station {station_name} on {selected_date}" '
    '— fetch data first, then ask!'
)
user_input = st.chat_input(placeholder_text)

if user_input:
    # Display and save user message
    with st.chat_message("user"):
        st.markdown(user_input)
    st.session_state.messages.append({"role": "user", "content": user_input})
    append_message(username, "user", user_input)

    active_station = st.session_state.last_station
    active_date_str = st.session_state.last_date or date_str

    # Auto-fetch: when no data is loaded, or user mentions a different date/station
    parsed = parse_query_params(user_input)
    parsed_date = parsed["date"]
    parsed_station = parsed["station"]

    needs_fetch = False
    target_date = active_date_str
    target_station = active_station or station_name.strip()

    if st.session_state.station_df is None and parsed_date:
        needs_fetch = True
        target_date = parsed_date
        target_station = parsed_station or station_name.strip()
    elif parsed_date and parsed_date != st.session_state.last_date:
        needs_fetch = True
        target_date = parsed_date
        target_station = parsed_station or active_station or station_name.strip()
    elif parsed_station and parsed_station != st.session_state.last_station:
        needs_fetch = True
        target_station = parsed_station
        target_date = parsed_date or active_date_str

    if needs_fetch:
        with st.spinner(f"Fetching data for station {target_station} on {target_date} …"):
            fetched = fetch_data(target_date)
            df = extract_station_data(target_station, fetched)
            obs_df = fetch_observed_data(target_station, target_date)
            st.session_state.fetched_data = fetched
            st.session_state.station_df = df
            st.session_state.observed_df = obs_df
            st.session_state.last_station = target_station
            st.session_state.last_date = target_date
            active_station = target_station
            active_date_str = target_date

    if st.session_state.station_df is None:
        reply = (
            "⚠️ No data loaded. Please include a **date** and **station** in your message "
            "(e.g. *\"Show skill for station 8638610 on 2026-01-25\"*), or use the sidebar "
            "to set them and click **Fetch Data**."
        )
    else:
        with st.spinner("Generating response via Gemini …"):
            context = build_context(
                st.session_state.station_df,
                active_station,
                active_date_str,
                observed_df=st.session_state.observed_df,
            )
            past_messages = st.session_state.messages[:-1]
            reply = generate_response(user_input, context, past_messages)

    with st.chat_message("assistant"):
        st.markdown(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})
    append_message(username, "assistant", reply)