import os
import numpy as np
import pandas as pd

REQUIRED = ["Distance", "SINR", "CQI", "Traffic", "BeamAngle", "Throughput"]

def validate_and_prepare(df: pd.DataFrame):
    if not isinstance(df, pd.DataFrame):
        return False, ["Data is not a table."], None
    df = df.copy()
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        return False, missing, None
    if df.empty:
        return False, ["Dataset is empty."], None

    for c in REQUIRED:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    bad = [c for c in REQUIRED if df[c].isna().any()]
    if bad:
        return False, [f"{c} contains missing/non-numeric values" for c in bad], None

    if "User" not in df.columns:
        df.insert(0, "User", [f"UE{i+1}" for i in range(len(df))])
    else:
        df["User"] = df["User"].astype(str)

    if "X" not in df.columns or "Y" not in df.columns:
        theta = np.deg2rad(df["BeamAngle"].to_numpy())
        df["X"] = df["Distance"] * np.cos(theta)
        df["Y"] = df["Distance"] * np.sin(theta)

    if (df["Distance"] < 0).any():
        return False, ["Distance cannot be negative."], None
    if (df["CQI"] < 0).any() or (df["CQI"] > 15).any():
        return False, ["CQI must be between 0 and 15."], None

    df["Distance"] = df["Distance"].round(2)
    df["SINR"] = df["SINR"].round(2)
    df["CQI"] = df["CQI"].round().astype(int)
    df["Traffic"] = df["Traffic"].round(2)
    df["BeamAngle"] = df["BeamAngle"].round(2)
    df["Throughput"] = df["Throughput"].round(2)
    df["X"] = df["X"].round(2)
    df["Y"] = df["Y"].round(2)
    return True, [], df

def minmax(s):
    lo, hi = float(s.min()), float(s.max())
    if hi-lo < 1e-12:
        return pd.Series(np.full(len(s), 0.5), index=s.index)
    return (s-lo)/(hi-lo)

def compute_network_utility(df):
    out = df.copy()
    sinr = minmax(out["SINR"])
    cqi = out["CQI"] / 15.0
    thr = minmax(out["Throughput"])
    demand = minmax(out["Traffic"])
    distance = 1 - minmax(out["Distance"])
    out["Network Score"] = (100 * (0.30 * sinr + 0.20 * cqi + 0.25 * thr + 0.15 * demand + 0.10 * distance)).round(2)
    return out

def load_network_slicing_dataset(file_path="data/network-slicing.csv", num_ues=10, slice_type=None):
    if not os.path.exists(file_path):
        if os.path.exists(f"../{file_path}"):
            file_path = f"../{file_path}"
        elif os.path.exists(f"5G_AI_gNodeB_clean/{file_path}"):
            file_path = f"5G_AI_gNodeB_clean/{file_path}"
        elif os.path.exists(f"../../network-slicing.csv"):
            file_path = "../../network-slicing.csv"
            
    if not os.path.exists(file_path):
        return False, [f"Dataset not found at {file_path}"], None
        
    df = pd.read_csv(file_path)
    
    if slice_type and "Slice Type (Output)" in df.columns:
        filtered = df[df["Slice Type (Output)"].str.contains(slice_type, case=False, na=False)]
        if not filtered.empty:
            df = filtered

    df_subset = df.head(num_ues).copy()
    if len(df_subset) < num_ues:
        df_subset = df.sample(n=num_ues, replace=True, random_state=42).copy()
    
    mapped_df = pd.DataFrame()
    mapped_df["User"] = [f"UE_{i+1}" for i in range(len(df_subset))]
    
    np.random.seed(42)
    n = len(df_subset)
    
    mapped_df["Distance"] = np.random.uniform(100, 800, n).round(2)
    mapped_df["SINR"] = np.random.uniform(5, 28, n).round(2)
    
    if "QCI (Input 6)" in df_subset.columns:
        mapped_df["CQI"] = (df_subset["QCI (Input 6)"].values[:n] % 15).clip(1, 15).astype(int)
    else:
        mapped_df["CQI"] = np.random.randint(4, 15, n)
        
    mapped_df["Traffic"] = np.random.uniform(15, 85, n).round(2)
    mapped_df["BeamAngle"] = np.random.uniform(-75, 75, n).round(2)
    
    if slice_type and "URLLC" in slice_type.upper():
        mapped_df["Throughput"] = np.random.uniform(20, 80, n).round(2)
    else:
        mapped_df["Throughput"] = np.random.uniform(100, 350, n).round(2)
        
    if "Slice Type (Output)" in df_subset.columns:
        mapped_df["Slice_Type"] = df_subset["Slice Type (Output)"].values[:n]

    return validate_and_prepare(mapped_df)
