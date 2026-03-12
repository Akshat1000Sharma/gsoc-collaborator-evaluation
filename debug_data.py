"""Debug script to inspect the full data pipeline for a station"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import pandas as pd
import numpy as np
from data_loader import (
    fetch_data, extract_station_data, fetch_observed_data,
    get_s3_client, BUCKET_NAME
)
from rag_pipeline import build_context

DATE = "20260125"
STATION = "8638610"

print("=" * 70)
print(f"DEBUG: station={STATION}  date={DATE}")
print("=" * 70)

# 1. Fetch & extract forecast
print("\n--- STEP 1: Fetch forecast from S3 ---")
fetched = fetch_data(DATE)
print(f"S3 keys found: {len(fetched['s3_keys'])}")
print(f"Raw bytes available: {fetched['raw_bytes'] is not None}")

fc_df = extract_station_data(STATION, fetched)
print(f"\n--- STEP 2: Forecast DataFrame ---")
print(f"Shape: {fc_df.shape}")
print(f"Time range: {fc_df['time'].min()} to {fc_df['time'].max()}")
print(f"Value range: {fc_df['value'].min():.4f} to {fc_df['value'].max():.4f}")
print(f"Unique dates: {sorted(pd.to_datetime(fc_df['time']).dt.date.unique())}")
print(f"\nFirst 5 rows:\n{fc_df.head()}")
print(f"\nLast 5 rows:\n{fc_df.tail()}")

# 2. Inspect NetCDF metadata directly
print("\n--- STEP 3: NetCDF variable inspection ---")
try:
    import netCDF4 as nc
    ds = nc.Dataset("in-memory", memory=fetched["raw_bytes"])
    print(f"Variables: {list(ds.variables.keys())}")
    print(f"Dimensions: {dict(ds.dimensions)}")
    for var_name in ["zeta", "water_surface_elevation", "elev", "wse"]:
        if var_name in ds.variables:
            v = ds.variables[var_name]
            print(f"\nVariable '{var_name}':")
            print(f"Shape: {v.shape}")
            print(f"Units: {getattr(v, 'units', 'N/A')}")
            print(f"Long name: {getattr(v, 'long_name', 'N/A')}")
            print(f"Datum/vert_ref: {getattr(v, 'datum', getattr(v, 'vertical_datum', 'N/A'))}")
            for attr in v.ncattrs():
                print(f"    {attr}: {getattr(v, attr)}")
            break
    time_var = ds.variables.get("time", ds.variables.get("Time"))
    if time_var:
        print(f"\nTime variable:")
        print(f"Shape: {time_var.shape}")
        print(f"Units: {getattr(time_var, 'units', 'N/A')}")
        time_vals = nc.num2date(time_var[:], time_var.units)
        print(f"First: {time_vals[0]}")
        print(f"Last: {time_vals[-1]}")
        print(f"Count: {len(time_vals)}")

    for gattr in ds.ncattrs():
        val = getattr(ds, gattr)
        if any(kw in gattr.lower() for kw in ["datum", "vertical", "reference", "source"]):
            print(f"\nGlobal attr '{gattr}': {val}")
    ds.close()
except Exception as e:
    print(f"NetCDF inspection failed: {e}")

# 3. Fetch observed
print("\n--- STEP 4: Observed data from CO-OPS ---")
obs_df = fetch_observed_data(STATION, DATE)
if obs_df is not None:
    print(f"Shape: {obs_df.shape}")
    print(f"Time range: {obs_df['time'].min()} to {obs_df['time'].max()}")
    print(f"Value range: {obs_df['value'].min():.4f} to {obs_df['value'].max():.4f}")
else:
    print("No observed data returned!")

# 4. Side-by-side hourly comparison
print("\n--- STEP 5: Hourly comparison (forecast vs observed) ---")
if obs_df is not None and fc_df is not None:
    fc = fc_df.copy()
    ob = obs_df.copy()
    fc["time"] = pd.to_datetime(fc["time"])
    ob["time"] = pd.to_datetime(ob["time"])
    fc["hour"] = fc["time"].dt.floor("h")
    ob["hour"] = ob["time"].dt.floor("h")
    fc_h = fc.groupby("hour")["value"].mean().reset_index()
    ob_h = ob.groupby("hour")["value"].mean().reset_index()
    merged = pd.merge(fc_h, ob_h, on="hour", suffixes=("_fc", "_ob"))
    merged["diff"] = merged["value_fc"] - merged["value_ob"]
    print(f"Matched hours: {len(merged)}")
    print(merged.to_string(index=False))
    print(f"\nRMSE: {np.sqrt((merged['diff']**2).mean()):.4f}m")
    print(f"Bias: {merged['diff'].mean():.4f}m")
    print(f"MAE:  {merged['diff'].abs().mean():.4f}m")
    print(f"Corr: {merged['value_fc'].corr(merged['value_ob']):.4f}")

# 5. Print the context that would be sent to the LLM
print("\n--- STEP 6: Context sent to LLM ---")
context = build_context(fc_df, STATION, DATE, obs_df)
print(context)
