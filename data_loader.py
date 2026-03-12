"""
data_loader.py
Fetches STOFS-2D-Global data from NOAA public S3 bucket.
Falls back to mock data if real data is unavailable or NetCDF parsing fails.
"""

import boto3
import requests
import pandas as pd
import numpy as np
import io
import logging
from datetime import datetime, timedelta
from botocore import UNSIGNED
from botocore.config import Config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BUCKET_NAME = "noaa-gestofs-pds"
S3_PREFIX_TEMPLATE = "stofs_2d_glo.{date}/"  # e.g. stofs_2d_glo.20260125/


def get_s3_client():
    """Return an anonymous S3 client for public NOAA bucket."""
    return boto3.client(
        "s3",
        region_name="us-east-1",
        config=Config(signature_version=UNSIGNED),
    )


def list_available_files(date_str: str) -> list[str]:
    """
    List files in the S3 prefix for a given date (YYYYMMDD).
    Returns list of S3 keys.
    """
    s3 = get_s3_client()
    prefix = S3_PREFIX_TEMPLATE.format(date=date_str)
    keys = []
    try:
        paginator = s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=BUCKET_NAME, Prefix=prefix):
            for obj in page.get("Contents", []):
                keys.append(obj["Key"])
        logger.info(f"Found {len(keys)} files under {prefix}")
    except Exception as e:
        logger.warning(f"Could not list S3 files: {e}")
    return keys


def fetch_station_file(date_str: str, keys: list[str]) -> bytes | None:
    """
    Look for a station output file (points/station) in the key list.
    Returns raw bytes if found, else None.
    """
    s3 = get_s3_client()
    # Prefer station/points output files (csv or netcdf)
    preferred_keywords = ["station", "points", "elev", "water_level"]
    target_key = None
    for kw in preferred_keywords:
        for k in keys:
            if kw in k.lower() and (k.endswith(".nc") or k.endswith(".csv")):
                target_key = k
                break
        if target_key:
            break
    if not target_key and keys:
        target_key = keys[0]  # fallback: first available file

    if not target_key:
        return None

    try:
        logger.info(f"Fetching: s3://{BUCKET_NAME}/{target_key}")
        response = s3.get_object(Bucket=BUCKET_NAME, Key=target_key)
        return response["Body"].read()
    except Exception as e:
        logger.warning(f"Could not fetch file {target_key}: {e}")
        return None


def parse_netcdf_station(raw_bytes: bytes, station_name: str) -> pd.DataFrame | None:
    """
    Attempt to parse a NetCDF file and extract station time-series for the
    requested station_name.  The STOFS-2D-Global output is a *global* file
    containing thousands of stations; we must look up the correct index rather
    than blindly using index 0.
    Returns DataFrame with columns [time, value] or None on failure.
    """
    try:
        import netCDF4 as nc
        ds = nc.Dataset("in-memory", memory=raw_bytes)

        # Resolve which column index belongs to station_name.
        station_idx = None
        for svar in ["station_name", "station", "station_id", "stationID"]:
            if svar in ds.variables:
                raw = ds.variables[svar][:]
                # Character arrays have shape [n_stations, str_len]; string arrays are 1-D.
                try:
                    names = ["".join(row.astype(str)).strip() for row in raw]
                except Exception:
                    names = [str(v).strip() for v in raw]
                for i, n in enumerate(names):
                    if station_name in n or n in station_name:
                        station_idx = i
                        logger.info(
                            f"Station '{station_name}' found at index {i} "
                            f"(matched '{n}') in variable '{svar}'."
                        )
                        break
                break  # stop after first station-identifier variable is found

        if station_idx is None:
            logger.warning(
                f"Station '{station_name}' not found in NetCDF station list; "
                "cannot extract data — falling back to mock."
            )
            ds.close()
            return None

        for var in ["zeta", "water_surface_elevation", "elev", "wse"]:
            if var in ds.variables:
                data = ds.variables[var][:]
                times = ds.variables.get("time", ds.variables.get("Time"))
                if times is not None:
                    time_vals = nc.num2date(times[:], times.units)
                    time_vals = [
                        datetime(t.year, t.month, t.day, t.hour, t.minute, t.second)
                        for t in time_vals
                    ]
                    df = pd.DataFrame({"time": time_vals, "value": list(data[:, station_idx])})
                    ds.close()
                    return df
        ds.close()
    except Exception as e:
        logger.warning(f"NetCDF parsing failed: {e}")
    return None


def generate_mock_data(station_name: str, date_str: str) -> pd.DataFrame:
    """
    Generate realistic mock tidal data for a station when real data is unavailable.
    Produces 24 hourly readings with a sinusoidal tidal pattern.
    """
    np.random.seed(abs(hash(station_name + date_str)) % (2**32))
    base_date = datetime.strptime(date_str, "%Y%m%d")
    hours = [base_date + timedelta(hours=h) for h in range(24)]

    # Realistic tidal signal: semi-diurnal + noise
    t = np.linspace(0, 2 * np.pi, 24)
    amplitude = np.random.uniform(0.5, 1.8)
    offset = np.random.uniform(0.2, 0.8)
    noise = np.random.normal(0, 0.05, 24)
    values = amplitude * np.sin(t) + amplitude * 0.3 * np.sin(2 * t + 0.5) + offset + noise

    df = pd.DataFrame({"time": hours, "value": np.round(values, 3)})
    return df


def fetch_data(date_str: str) -> dict:
    """
    Main entry point: fetch all available data for a given date.
    Returns a dict with metadata and raw keys list.
    """
    keys = list_available_files(date_str)
    raw_bytes = None
    if keys:
        raw_bytes = fetch_station_file(date_str, keys)
    return {
        "date": date_str,
        "s3_keys": keys,
        "raw_bytes": raw_bytes,
        "data_available": len(keys) > 0,
    }


def extract_station_data(station_name: str, fetched: dict) -> pd.DataFrame:
    """
    Extract a time-series DataFrame for a specific station.
    Tries real parsing first, falls back to mock data.
    Returns DataFrame with columns: [time, value].

    The STOFS NetCDF file contains the full forecast horizon (up to ~8 days).
    We filter to only the requested date so downstream consumers (chart,
    context builder, skill metrics) all operate on matching single-day data.
    """
    date_str = fetched["date"]

    if fetched.get("raw_bytes"):
        df = parse_netcdf_station(fetched["raw_bytes"], station_name)
        if df is not None and not df.empty:
            df["time"] = pd.to_datetime(df["time"])
            target_date = pd.to_datetime(date_str, format="%Y%m%d").date()
            df = df[df["time"].dt.date == target_date]
            if not df.empty:
                logger.info(
                    f"Using real NetCDF data: {len(df)} rows for {target_date}."
                )
                return df
            logger.warning(
                f"NetCDF had no data for {target_date} after date filtering."
            )

    logger.info(f"Using mock data for station '{station_name}' on {date_str}.")
    return generate_mock_data(station_name, date_str)


COOPS_API_URL = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"


def fetch_observed_data(station_id: str, date_str: str) -> pd.DataFrame | None:
    """
    Fetch observed water-level data from NOAA CO-OPS Tides & Currents API.
    Returns DataFrame with columns [time, value] or None on failure.
    """
    params = {
        "begin_date": date_str,
        "end_date": date_str,
        "station": station_id,
        "product": "water_level",
        "datum": "MSL",
        "units": "metric",
        "time_zone": "gmt",
        "format": "json",
        "application": "stofs_chatbot",
    }
    try:
        resp = requests.get(COOPS_API_URL, params=params, timeout=15)
        resp.raise_for_status()
        payload = resp.json()

        if "error" in payload:
            logger.warning(f"CO-OPS API error: {payload['error'].get('message', payload['error'])}")
            return None

        records = payload.get("data", [])
        if not records:
            logger.warning(f"No observed data returned for station {station_id} on {date_str}.")
            return None

        rows = []
        for r in records:
            try:
                rows.append({
                    "time": datetime.strptime(r["t"], "%Y-%m-%d %H:%M"),
                    "value": float(r["v"]),
                })
            except (KeyError, ValueError):
                continue

        if not rows:
            return None

        df = pd.DataFrame(rows)
        logger.info(f"Fetched {len(df)} observed readings for station {station_id}.")
        return df

    except Exception as e:
        logger.warning(f"Could not fetch observed data: {e}")
        return None
