# ============================================================
# Week 1 — Exploratory Data Analysis
# Crop Yield Prediction | India AgriTech
# ============================================================
# Run: python notebooks/01_eda.py  (from project root)
# ============================================================

import os, sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DATA     = os.path.join(PROJECT_ROOT, "data", "raw", "crop_production.csv")
PROCESSED    = os.path.join(PROJECT_ROOT, "data", "processed")
PLOT_DIR     = os.path.join(PROJECT_ROOT, "outputs", "eda_plots")

os.makedirs(PROCESSED, exist_ok=True)
os.makedirs(PLOT_DIR,  exist_ok=True)

print(f"Project root : {PROJECT_ROOT}")
print(f"Looking for  : {RAW_DATA}")
print(f"File exists  : {os.path.exists(RAW_DATA)}\n")

if not os.path.exists(RAW_DATA):
    print("ERROR: crop_production.csv not found!")
    print(f"Place the file at:\n  {RAW_DATA}")
    sys.exit(1)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)

# ── 1. Load & clean ───────────────────────────────────────
print("Loading data...")
df = pd.read_csv(RAW_DATA)

# Standardise column names
df.columns = [c.strip().replace(" ", "_") for c in df.columns]

# Strip whitespace from all string columns (Season has trailing spaces)
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

print(f"Shape       : {df.shape}")
print(f"Columns     : {list(df.columns)}")
print(f"Seasons     : {sorted(df['Season'].unique())}")
print(f"\nMissing values:\n{df.isnull().sum()}")

# Drop missing Production rows, remove zero area
df = df.dropna(subset=["Production"])
df = df[df["Area"] > 0]

# Compute yield target
df["Yield"] = df["Production"] / df["Area"]

# Remove extreme outliers per crop (99.5th percentile)
p995 = df.groupby("Crop")["Yield"].transform(lambda x: x.quantile(0.995))
df   = df[df["Yield"] <= p995]

print(f"\nAfter cleaning : {df.shape}")
print(f"Year range     : {int(df['Crop_Year'].min())} to {int(df['Crop_Year'].max())}")
print(f"States         : {df['State_Name'].nunique()}")
print(f"Crops          : {df['Crop'].nunique()}")

# ── 2. Yield distribution ─────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist(df["Yield"], bins=80, color="#1D9E75", edgecolor="white", linewidth=0.4)
axes[0].set_title("Yield distribution (raw)")
axes[0].set_xlabel("Yield (kg/hectare)")
axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
axes[1].hist(np.log1p(df["Yield"]), bins=80, color="#534AB7", edgecolor="white", linewidth=0.4)
axes[1].set_title("Yield distribution (log scale)")
axes[1].set_xlabel("log(1 + Yield)")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "01_yield_distribution.png"), dpi=150)
plt.close()
print("\nSaved: yield distribution")

# ── 3. Top 15 crops by median yield ───────────────────────
top_crops = (df.groupby("Crop")["Yield"].median()
               .sort_values(ascending=False).head(15).reset_index())
fig, ax = plt.subplots(figsize=(12, 6))
bars = ax.barh(top_crops["Crop"], top_crops["Yield"], color="#1D9E75")
ax.invert_yaxis()
ax.set_xlabel("Median Yield (kg/hectare)")
ax.set_title("Top 15 crops by median yield")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
for bar, val in zip(bars, top_crops["Yield"]):
    ax.text(val + 200, bar.get_y() + bar.get_height() / 2,
            f"{val:,.0f}", va="center", fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "02_top_crops_yield.png"), dpi=150)
plt.close()
print("Saved: top crops by yield")

# ── 4. State-wise yield ───────────────────────────────────
state_yield = (df.groupby("State_Name")["Yield"].median()
                 .sort_values(ascending=False).reset_index())
fig, ax = plt.subplots(figsize=(12, 9))
colors = plt.cm.YlGn(np.linspace(0.3, 0.95, len(state_yield)))
ax.barh(state_yield["State_Name"], state_yield["Yield"], color=colors)
ax.invert_yaxis()
ax.set_xlabel("Median Yield (kg/hectare)")
ax.set_title("State-wise median crop yield")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "03_state_yield.png"), dpi=150)
plt.close()
print("Saved: state-wise yield")

# ── 5. Season vs Yield boxplot ────────────────────────────
season_order = (df.groupby("Season")["Yield"].median()
                  .sort_values(ascending=False).index.tolist())
fig, ax = plt.subplots(figsize=(12, 6))
df_box = df[df["Yield"] < df["Yield"].quantile(0.97)]
sns.boxplot(data=df_box, x="Season", y="Yield", order=season_order,
            palette="Set2", ax=ax, fliersize=2)
ax.set_title("Yield by season")
ax.set_ylabel("Yield (kg/hectare)")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "04_season_yield.png"), dpi=150)
plt.close()
print("Saved: season vs yield")

# ── 6. Year trend ─────────────────────────────────────────
year_trend = df.groupby("Crop_Year")["Yield"].median().reset_index()
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(year_trend["Crop_Year"], year_trend["Yield"],
        color="#534AB7", linewidth=2, marker="o", markersize=4)
ax.fill_between(year_trend["Crop_Year"], year_trend["Yield"],
                alpha=0.12, color="#534AB7")
ax.set_title("National median yield trend over years")
ax.set_xlabel("Year")
ax.set_ylabel("Median Yield (kg/hectare)")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "05_year_trend.png"), dpi=150)
plt.close()
print("Saved: year trend")

# ── 7. Top 6 crops trend ─────────────────────────────────
top6 = df.groupby("Crop")["Yield"].median().nlargest(6).index.tolist()
crop_year = (df[df["Crop"].isin(top6)]
             .groupby(["Crop_Year", "Crop"])["Yield"].median().reset_index())
fig, ax = plt.subplots(figsize=(13, 6))
palette = sns.color_palette("tab10", 6)
for i, crop in enumerate(top6):
    subset = crop_year[crop_year["Crop"] == crop]
    ax.plot(subset["Crop_Year"], subset["Yield"], label=crop,
            color=palette[i], linewidth=1.8)
ax.set_title("Yield trend - top 6 crops")
ax.set_xlabel("Year")
ax.set_ylabel("Median Yield (kg/hectare)")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
ax.legend(loc="upper left", fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "06_top6_crop_trend.png"), dpi=150)
plt.close()
print("Saved: top 6 crop trends")

# ── 8. Correlation heatmap ────────────────────────────────
num_cols = ["Area", "Production", "Yield", "Crop_Year"]
corr = df[num_cols].corr()
fig, ax = plt.subplots(figsize=(7, 6))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, ax=ax, linewidths=0.5, square=True)
ax.set_title("Feature correlation matrix")
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "07_correlation.png"), dpi=150)
plt.close()
print("Saved: correlation heatmap")

# ── 9. Save cleaned dataset ───────────────────────────────
out_path = os.path.join(PROCESSED, "crop_yield_cleaned.csv")
df.to_csv(out_path, index=False)
print(f"\nCleaned dataset saved to: {out_path}")
print(f"Final shape: {df.shape}")
print("\nEDA complete. All plots saved to outputs/eda_plots/")

print("\n── Key EDA findings ──────────────────────────────")
print(f"Median national yield     : {df['Yield'].median():,.1f} kg/ha")
print(f"Highest yielding state    : {state_yield.iloc[0]['State_Name']} ({state_yield.iloc[0]['Yield']:,.0f} kg/ha)")
print(f"Lowest yielding state     : {state_yield.iloc[-1]['State_Name']} ({state_yield.iloc[-1]['Yield']:,.0f} kg/ha)")
print(f"Best season (median yield): {season_order[0]}")
print(f"Total records             : {len(df):,}")
