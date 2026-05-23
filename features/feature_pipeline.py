# ============================================================
# Week 2 — Feature Engineering Pipeline
# Run: python -m features.feature_pipeline  (from project root)
# ============================================================

import os, sys, pickle
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder

# ── Paths ─────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEANED_CSV  = os.path.join(PROJECT_ROOT, "data", "processed", "crop_yield_cleaned.csv")
PROCESSED    = os.path.join(PROJECT_ROOT, "data", "processed")
os.makedirs(PROCESSED, exist_ok=True)


# ══════════════════════════════════════════════════════════
# FEATURE ENGINEERING FUNCTIONS
# (plain functions, not classes — no pickle class issues)
# ══════════════════════════════════════════════════════════

def engineer_features(df):
    """Add all engineered columns to dataframe."""
    df = df.copy()
    df["log_area"]           = np.log1p(df["Area"])
    df["log_production"]     = np.log1p(df.get("Production", pd.Series(0, index=df.index)))
    df["crop_season"]        = df["Crop"].astype(str).str.strip() + "_" + df["Season"].astype(str).str.strip()
    df["year_norm"]          = (df["Crop_Year"] - 1997) / (2015 - 1997)
    if "Annual_Rainfall" in df.columns:
        rain_mean                = df.groupby("State_Name")["Annual_Rainfall"].transform("mean")
        df["rainfall_deviation"] = (df["Annual_Rainfall"] - rain_mean).fillna(0)
    else:
        df["rainfall_deviation"] = 0.0
    df["area_rank"] = df.groupby("Crop")["Area"].rank(pct=True)
    return df


def fit_target_encoder(X, y, cols, smoothing=10):
    """Fit smoothed target encoding. Returns a dict of mappings."""
    global_mean = float(np.mean(y))
    maps = {}
    for col in cols:
        agg    = pd.DataFrame({"col": X[col], "y": y}).groupby("col")["y"]
        count  = agg.count()
        mean   = agg.mean()
        smooth = (count * mean + smoothing * global_mean) / (count + smoothing)
        maps[col] = smooth.to_dict()
    return {"maps": maps, "global_mean": global_mean}


def apply_target_encoder(df, encoder):
    """Apply fitted target encoder to dataframe."""
    df = df.copy()
    gm = encoder["global_mean"]
    for col, mapping in encoder["maps"].items():
        df[col] = df[col].map(mapping).fillna(gm)
    return df


# ══════════════════════════════════════════════════════════
# TRANSFORM FOR INFERENCE (used by API + dashboard)
# ══════════════════════════════════════════════════════════

def transform_new(df, pipeline_objects):
    """Apply fitted pipeline to new data for inference."""
    enc   = pipeline_objects["target_encoder"]
    le    = pipeline_objects["label_encoder"]
    sc    = pipeline_objects["scaler"]
    fcols = pipeline_objects["feature_cols"]
    ncols = pipeline_objects["numeric_cols"]

    df_eng = engineer_features(df)
    df_enc = apply_target_encoder(df_eng, enc)

    known  = set(le["classes"])
    df_enc["season_enc"] = df_eng["Season"].str.strip().apply(
        lambda s: le["mapping"].get(s, 0))

    X        = df_enc[fcols].copy().astype(float)
    mean_    = np.array(sc["mean"])
    scale_   = np.array(sc["scale"])
    X[ncols] = (X[ncols].values - mean_) / scale_
    return X


# ══════════════════════════════════════════════════════════
# TIME SPLIT
# ══════════════════════════════════════════════════════════

def time_split(df, test_from_year=2013):
    train = df[df["Crop_Year"] <  test_from_year].copy()
    test  = df[df["Crop_Year"] >= test_from_year].copy()
    print(f"Train : {len(train):,} rows ({int(train['Crop_Year'].min())}–{test_from_year-1})")
    print(f"Test  : {len(test):,}  rows ({test_from_year}–{int(df['Crop_Year'].max())})")
    return train, test


# ══════════════════════════════════════════════════════════
# BUILD PIPELINE (fit on training data)
# ══════════════════════════════════════════════════════════

def build_pipeline(df):
    y = np.log1p(df["Yield"])

    df_eng = engineer_features(df)

    TARGET_ENCODE_COLS = ["State_Name", "Crop", "crop_season"]
    NUMERIC_COLS       = ["log_area", "year_norm", "rainfall_deviation", "area_rank"]

    # Target encoding
    target_encoder = fit_target_encoder(df_eng, df["Yield"].values, TARGET_ENCODE_COLS)
    df_enc         = apply_target_encoder(df_eng, target_encoder)

    # Season label encoding
    seasons        = sorted(df_eng["Season"].str.strip().unique())
    season_mapping = {s: i for i, s in enumerate(seasons)}
    df_enc["season_enc"] = df_eng["Season"].str.strip().map(season_mapping)
    label_encoder  = {"classes": seasons, "mapping": season_mapping}
    NUMERIC_COLS.append("season_enc")

    ALL_COLS = NUMERIC_COLS + TARGET_ENCODE_COLS
    X        = df_enc[ALL_COLS].copy().astype(float)

    # Standard scaling — store as plain dicts (no sklearn objects in pickle)
    mean_  = X[NUMERIC_COLS].mean().values
    scale_ = X[NUMERIC_COLS].std().values
    scale_[scale_ == 0] = 1.0
    X[NUMERIC_COLS] = (X[NUMERIC_COLS].values - mean_) / scale_
    scaler = {"mean": mean_.tolist(), "scale": scale_.tolist()}

    pipeline_objects = {
        "target_encoder": target_encoder,   # plain dict
        "label_encoder" : label_encoder,    # plain dict
        "scaler"        : scaler,            # plain dict
        "feature_cols"  : ALL_COLS,
        "numeric_cols"  : NUMERIC_COLS,
    }

    print(f"Features : {ALL_COLS}")
    print(f"X shape  : {X.shape}  |  y shape: {y.shape}")
    return X, y, pipeline_objects


# ══════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════

if __name__ == "__main__":
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Looking for  : {CLEANED_CSV}")
    print(f"File exists  : {os.path.exists(CLEANED_CSV)}\n")

    if not os.path.exists(CLEANED_CSV):
        print("ERROR: crop_yield_cleaned.csv not found!")
        print("Run first:  python notebooks/01_eda.py")
        sys.exit(1)

    print("Loading cleaned data...")
    df = pd.read_csv(CLEANED_CSV)
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()
    print(f"Loaded: {df.shape}")

    train_df, test_df = time_split(df, test_from_year=2013)
    X_train, y_train, pipeline_objects = build_pipeline(train_df)
    X_test  = transform_new(test_df, pipeline_objects)
    y_test  = np.log1p(test_df["Yield"])

    # Save
    train_out = os.path.join(PROCESSED, "train_features_v1.csv")
    test_out  = os.path.join(PROCESSED, "test_features_v1.csv")
    pipe_out  = os.path.join(PROCESSED, "feature_pipeline.pkl")

    X_train.assign(log_yield=y_train.values).to_csv(train_out, index=False)
    X_test.assign(log_yield=y_test.values).to_csv(test_out,   index=False)

    with open(pipe_out, "wb") as f:
        pickle.dump(pipeline_objects, f)

    print(f"\nTrain features → {train_out}")
    print(f"Test  features → {test_out}")
    print(f"Pipeline       → {pipe_out}")
    print("\nFeature engineering complete.")
