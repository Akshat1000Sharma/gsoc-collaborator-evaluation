"""
rag_pipeline.py
RAG pipeline: context builder + Gemini response generation via LangChain.
"""

import os
import logging
import numpy as np
import pandas as pd
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

GEMINI_MODEL = "gemini-2.5-flash"


def _compute_skill_metrics(
    forecast_df: pd.DataFrame, observed_df: pd.DataFrame
) -> dict | None:
    """Align forecast & observed on nearest hour, compute skill metrics."""
    try:
        fc = forecast_df.copy()
        ob = observed_df.copy()
        fc["time"] = pd.to_datetime(fc["time"])
        ob["time"] = pd.to_datetime(ob["time"])

        fc["hour"] = fc["time"].dt.floor("h")
        ob["hour"] = ob["time"].dt.floor("h")

        fc_hourly = fc.groupby("hour")["value"].mean().reset_index()
        ob_hourly = ob.groupby("hour")["value"].mean().reset_index()

        merged = pd.merge(fc_hourly, ob_hourly, on="hour", suffixes=("_fc", "_ob"))
        if merged.empty or len(merged) < 3:
            return None

        diff = merged["value_fc"] - merged["value_ob"]
        rmse = float(np.sqrt((diff ** 2).mean()))
        bias = float(diff.mean())
        corr = float(merged["value_fc"].corr(merged["value_ob"]))
        mae = float(diff.abs().mean())

        return {
            "n_matched_hours": len(merged),
            "rmse": rmse,
            "bias": bias,
            "mae": mae,
            "correlation": corr,
        }
    except Exception as e:
        logger.warning(f"Skill metric computation failed: {e}")
        return None


def build_context(
    df: pd.DataFrame,
    station_name: str,
    date_str: str,
    observed_df: pd.DataFrame | None = None,
) -> str:
    """
    Build a plain-text context block for the LLM containing forecast data,
    and optionally observed data + pre-computed skill metrics.
    """
    if df is None or df.empty:
        return f"No data found for station '{station_name}' on {date_str}."

    try:
        date_fmt = pd.to_datetime(date_str, format="%Y%m%d").strftime("%Y-%m-%d")
    except Exception:
        date_fmt = date_str

    # Resample forecast to hourly so the LLM always compares at the same
    # time resolution as the observed data (which is also hourly).
    fc_hourly = df.copy()
    fc_hourly["time"] = pd.to_datetime(fc_hourly["time"])
    fc_hourly["hour"] = fc_hourly["time"].dt.floor("h")
    fc_agg = fc_hourly.groupby("hour")["value"].mean()

    lines = [
        f"Station: {station_name}",
        f"Date: {date_fmt}",
        f"Forecast source: NOAA STOFS-2D-Global (S3 bucket noaa-gestofs-pds)",
        "",
        "FORECAST Water Levels — hourly mean (meters above MSL):",
    ]

    for ts, v in fc_agg.items():
        lines.append(f"  {ts.strftime('%H:%M')} → {v:.3f}m")

    vals = df["value"]
    lines += [
        "",
        "Forecast Statistics:",
        f"  Min:  {vals.min():.3f}m",
        f"  Max:  {vals.max():.3f}m",
        f"  Mean: {vals.mean():.3f}m",
        f"  Range: {(vals.max() - vals.min()):.3f}m",
    ]

    if observed_df is not None and not observed_df.empty:
        lines += ["", "OBSERVED Water Levels — hourly mean (NOAA CO-OPS, meters above MSL):"]
        ob_hourly = observed_df.copy()
        ob_hourly["time"] = pd.to_datetime(ob_hourly["time"])
        ob_hourly["hour"] = ob_hourly["time"].dt.floor("h")
        ob_agg = ob_hourly.groupby("hour")["value"].mean()
        for ts, v in ob_agg.items():
            lines.append(f"  {ts.strftime('%H:%M')} → {v:.3f}m")

        ob_vals = ob_hourly["value"]
        lines += [
            "",
            "Observed Statistics:",
            f"  Min:  {ob_vals.min():.3f}m",
            f"  Max:  {ob_vals.max():.3f}m",
            f"  Mean: {ob_vals.mean():.3f}m",
            f"  Range: {(ob_vals.max() - ob_vals.min()):.3f}m",
        ]

        metrics = _compute_skill_metrics(df, observed_df)
        if metrics:
            lines += [
                "",
                "SKILL METRICS (Forecast vs Observed):",
                f"  Matched hours: {metrics['n_matched_hours']}",
                f"  RMSE:  {metrics['rmse']:.4f}m",
                f"  Bias (forecast − observed): {metrics['bias']:+.4f}m",
                f"  MAE:   {metrics['mae']:.4f}m",
                f"  Correlation (r): {metrics['correlation']:.4f}",
            ]
    else:
        lines += [
            "",
            "Observed data: Not available for this station/date "
            "(NOAA CO-OPS API returned no data).",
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
    "2. DATA CONTEXT — forecast data, and when available: observed data + pre-computed "
    "skill metrics (RMSE, Bias, MAE, Correlation).\n"
    "3. CURRENT MESSAGE — the user's latest question that you must answer now.\n\n"
    "Rules:\n"
    "- NEVER refuse to answer. Always provide the best analysis you can with the data given.\n"
    "- Answer ONLY the CURRENT MESSAGE. Use chat history for conversational continuity only.\n"
    "- If the current message is a greeting or general question unrelated to the data, "
    "respond naturally as a friendly assistant without analyzing the data.\n"
    "- When the user asks about 'skill':\n"
    "  * If SKILL METRICS are in the context, present and interpret them "
    "(RMSE, Bias, MAE, Correlation). Explain what the numbers mean for forecast quality.\n"
    "  * If observed data is not available, clearly state that observed data was not "
    "available from NOAA CO-OPS for this station/date, then provide the best analysis "
    "you can from the forecast data alone (tidal pattern, trends, peaks/troughs).\n"
    "- For general data questions: summarize tidal pattern type (diurnal/semi-diurnal), "
    "peak/trough times and values, overall trend, and any notable anomalies.\n"
    "- Keep answers under 200 words."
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
