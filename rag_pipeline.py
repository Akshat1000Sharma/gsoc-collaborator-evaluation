"""
rag_pipeline.py
RAG pipeline: context builder + Gemini response generation via LangChain.
"""

import os
import logging
import pandas as pd
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

GEMINI_MODEL = "gemini-2.5-flash"


def build_context(df: pd.DataFrame, station_name: str, date_str: str) -> str:
    """
    Convert a station DataFrame into a plain-text context block for the LLM.
    Format:
        Station: ABC
        Date: 2026-01-25
        Water levels (m):
        00:00 → 1.20m
        01:00 → 1.55m
        ...
    Also includes basic statistics.
    """
    if df is None or df.empty:
        return f"No data found for station '{station_name}' on {date_str}."

    # Format date nicely
    try:
        date_fmt = pd.to_datetime(date_str, format="%Y%m%d").strftime("%Y-%m-%d")
    except Exception:
        date_fmt = date_str

    lines = [
        f"Station: {station_name}",
        f"Date: {date_fmt}",
        f"Data source: NOAA STOFS-2D-Global",
        "",
        "Hourly Water Levels (meters above LMSL):",
    ]

    for _, row in df.iterrows():
        try:
            t = pd.to_datetime(row["time"]).strftime("%H:%M")
        except Exception:
            t = str(row["time"])
        lines.append(f"  {t} → {row['value']:.3f}m")

    # Stats
    vals = df["value"]
    lines += [
        "",
        "Summary Statistics:",
        f"  Min:  {vals.min():.3f}m",
        f"  Max:  {vals.max():.3f}m",
        f"  Mean: {vals.mean():.3f}m",
        f"  Range: {(vals.max() - vals.min()):.3f}m",
    ]

    return "\n".join(lines)


def get_llm() -> ChatGoogleGenerativeAI:
    """Instantiate and return the Gemini LLM via LangChain."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY not found. Please set it in your .env file."
        )
    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=api_key,
        temperature=0.3,
    )


def _format_chat_history(chat_history: list[dict]) -> str:
    """Format past messages into a readable block for the prompt."""
    if not chat_history:
        return "No previous conversation."
    lines = []
    for msg in chat_history:
        role = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"{role}: {msg['content']}")
    return "\n".join(lines)


SYSTEM_PROMPT = (
    "You are a hydrology data assistant specializing in NOAA STOFS-2D-Global "
    "storm surge and water level forecasts.\n\n"
    "You will receive:\n"
    "1. CHAT HISTORY — previous turns in this conversation (may be empty for a new chat).\n"
    "2. DATA CONTEXT — station water-level data.\n"
    "3. CURRENT MESSAGE — the user's latest question that you must answer now.\n\n"
    "Rules:\n"
    "- Answer ONLY the CURRENT MESSAGE. Use chat history for conversational continuity only.\n"
    "- If the current message is a greeting or general question unrelated to the data, "
    "respond naturally as a friendly assistant without analyzing the data.\n"
    "- When the question is about the data, summarize clearly and concisely: "
    "tidal pattern type (diurnal/semi-diurnal), peak/trough times and values, "
    "overall trend, and any notable anomalies. Keep data answers under 150 words."
)


def build_prompt_messages(
    question: str, context: str, chat_history: list[dict]
) -> list[tuple[str, str]]:
    """Assemble the full message list for the LLM."""
    history_text = _format_chat_history(chat_history)
    return [
        ("system", SYSTEM_PROMPT),
        ("human", f"CHAT HISTORY:\n{history_text}"),
        ("human", f"DATA CONTEXT:\n{context}"),
        ("human", f"CURRENT MESSAGE:\n{question}"),
    ]


def generate_response(
    question: str, context: str, chat_history: list[dict] | None = None
) -> str:
    """
    Pass question + context + chat history through the RAG pipeline and return
    a text summary.  Returns an error string if the LLM call fails.
    """
    if chat_history is None:
        chat_history = []
    try:
        llm = get_llm()
        messages = build_prompt_messages(question, context, chat_history)
        prompt = ChatPromptTemplate.from_messages(messages)
        chain = prompt | llm
        response = chain.invoke({"question": question, "context": context})
        if hasattr(response, "content"):
            return response.content
        return str(response)
    except EnvironmentError as e:
        return f"⚠️ Configuration error: {e}"
    except Exception as e:
        logger.error(f"LLM call failed: {e}")
        return f"⚠️ Unable to generate response: {e}"
