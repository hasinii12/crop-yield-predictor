# ============================================================
# Week 3 — Model Training + MLflow Tracking
# Run: python -m models.train  (from project root)
# MLflow UI: mlflow ui  → http://localhost:5000
# ============================================================

import os, sys, pickle, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow, mlflow.sklearn
from mlflow.models.signature import infer_signature
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import lightgbm as lgb
import xgboost as xgb
import shap
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED    = os.path.join(PROJECT_ROOT, "data", "processed")
MODELS_DIR   = os.path.join(PROJECT_ROOT, "models", "saved")
SHAP_DIR     = os.path.join(PROJECT_ROOT, "outputs", "shap_plots")
MLRUNS_DIR   = os.path.join(PROJECT_ROOT, "mlruns")
TRAIN_CSV    = os.path.join(PROCESSED, "train_features_v1.csv")
TEST_CSV     = os.path.join(PROCESSED, "test_features_v1.csv")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(SHAP_DIR,   exist_ok=True)

# Add project root so 'features' package is importable
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

mlflow.set_tracking_uri(f"file:{MLRUNS_DIR}")
mlflow.set_experiment("crop_yield_prediction")

# ── Helpers ───────────────────────────────────────────────
def compute_metrics(y_true, y_pred, prefix=""):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    yt   = np.expm1(y_true); yp = np.expm1(y_pred)
    mape = np.mean(np.abs((yt[yt>1] - yp[yt>1]) / yt[yt>1])) * 100
    return {f"{prefix}rmse": round(rmse,4), f"{prefix}mae": round(mae,4),
            f"{prefix}r2":   round(r2,4),   f"{prefix}mape": round(mape,2)}

def save_shap(model, X, names, tag):
    try:
        vals = shap.TreeExplainer(model).shap_values(X)
        fig, _ = plt.subplots(figsize=(10,6))
        shap.summary_plot(vals, X, feature_names=names, show=False)
        plt.tight_layout()
        p = os.path.join(SHAP_DIR, f"shap_{tag}.png")
        plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
        return p
    except Exception as e:
        print(f"  SHAP skipped: {e}"); return None

# ── Baseline models ───────────────────────────────────────
def run_baselines(Xtr, ytr, Xte, yte, names):
    print("\n── Baselines ────────────────────────────────────")
    for name, m in [
        ("Ridge",            Ridge(alpha=1.0)),
        ("RandomForest",     RandomForestRegressor(n_estimators=200, max_depth=12,
                                                    random_state=42, n_jobs=-1)),
        ("GradientBoosting", GradientBoostingRegressor(n_estimators=300, max_depth=5,
                                                        learning_rate=0.05, random_state=42)),
    ]:
        with mlflow.start_run(run_name=name):
            print(f"  Training {name}...")
            m.fit(Xtr, ytr)
            tm = compute_metrics(ytr, m.predict(Xtr), "train_")
            vm = compute_metrics(yte, m.predict(Xte), "test_")
            mlflow.log_params({"model": name})
            mlflow.log_metrics({**tm, **vm})
            mlflow.sklearn.log_model(m, "model",
                signature=infer_signature(Xtr, m.predict(Xtr)))
            if hasattr(m, "feature_importances_"):
                p = save_shap(m, Xte[:300], names, name)
                if p: mlflow.log_artifact(p)
            print(f"    R²={vm['test_r2']:.3f}  RMSE={vm['test_rmse']:.4f}  MAPE={vm['test_mape']:.1f}%")

# ── XGBoost ───────────────────────────────────────────────
def run_xgboost(Xtr, ytr, Xte, yte, names):
    print("\n── XGBoost ──────────────────────────────────────")
    params = dict(n_estimators=500, max_depth=6, learning_rate=0.05,
                  subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1,
                  reg_lambda=1.0, random_state=42, n_jobs=-1,
                  eval_metric="rmse", early_stopping_rounds=50)
    with mlflow.start_run(run_name="XGBoost"):
        m = xgb.XGBRegressor(**params)
        m.fit(Xtr, ytr, eval_set=[(Xte, yte)], verbose=False)
        tm = compute_metrics(ytr, m.predict(Xtr), "train_")
        vm = compute_metrics(yte, m.predict(Xte), "test_")
        mlflow.log_params(params); mlflow.log_metrics({**tm, **vm})
        mlflow.sklearn.log_model(m, "model",
            signature=infer_signature(Xtr, m.predict(Xtr)))
        p = save_shap(m, Xte[:300], names, "XGBoost")
        if p: mlflow.log_artifact(p)
        print(f"  R²={vm['test_r2']:.3f}  RMSE={vm['test_rmse']:.4f}  MAPE={vm['test_mape']:.1f}%")

# ── LightGBM + Optuna ─────────────────────────────────────
def run_lightgbm(Xtr, ytr, Xte, yte, names, n_trials=50):
    print("\n── LightGBM + Optuna ────────────────────────────")

    def objective(trial):
        p = dict(
            objective="regression", metric="rmse", verbosity=-1,
            num_leaves       = trial.suggest_int("num_leaves", 20, 200),
            max_depth        = trial.suggest_int("max_depth", 4, 12),
            learning_rate    = trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            n_estimators     = trial.suggest_int("n_estimators", 100, 1000),
            min_child_samples= trial.suggest_int("min_child_samples", 5, 50),
            subsample        = trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree = trial.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_alpha        = trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            reg_lambda       = trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            random_state=42, n_jobs=-1,
        )
        m = lgb.LGBMRegressor(**p)
        m.fit(Xtr, ytr, eval_set=[(Xte, yte)],
              callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)])
        return np.sqrt(mean_squared_error(yte, m.predict(Xte)))

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best = {**study.best_params,
            "objective":"regression","metric":"rmse",
            "verbosity":-1,"random_state":42,"n_jobs":-1}
    print(f"  Best RMSE: {study.best_value:.4f}")

    with mlflow.start_run(run_name="LightGBM_Best"):
        m = lgb.LGBMRegressor(**best)
        m.fit(Xtr, ytr, eval_set=[(Xte, yte)],
              callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)])
        tm = compute_metrics(ytr, m.predict(Xtr), "train_")
        vm = compute_metrics(yte, m.predict(Xte), "test_")
        mlflow.log_params(best)
        mlflow.log_metrics({**tm, **vm, "optuna_best_rmse": study.best_value})
        mlflow.sklearn.log_model(m, "model",
            signature=infer_signature(Xtr, m.predict(Xtr)))
        p = save_shap(m, Xte[:300], names, "LightGBM_Best")
        if p: mlflow.log_artifact(p)
        fig, ax = plt.subplots(figsize=(10,6))
        lgb.plot_importance(m, ax=ax, max_num_features=15, importance_type="gain")
        plt.tight_layout()
        ip = os.path.join(SHAP_DIR, "lgbm_importance.png")
        plt.savefig(ip, dpi=150); plt.close()
        mlflow.log_artifact(ip)
        print(f"  R²={vm['test_r2']:.3f}  RMSE={vm['test_rmse']:.4f}  MAPE={vm['test_mape']:.1f}%")
    return m

# ── Entry point ───────────────────────────────────────────
if __name__ == "__main__":
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Train CSV    : {TRAIN_CSV}")

    if not os.path.exists(TRAIN_CSV):
        print("\nERROR: train_features_v1.csv not found!")
        print("Run first:  python -m features.feature_pipeline")
        sys.exit(1)

    print("Loading features...")
    train = pd.read_csv(TRAIN_CSV)
    test  = pd.read_csv(TEST_CSV)

    ytr   = train.pop("log_yield").values
    yte   = test.pop("log_yield").values
    Xtr   = train.values
    Xte   = test.values
    names = list(train.columns)
    print(f"X_train: {Xtr.shape}  X_test: {Xte.shape}\n")

    run_baselines(Xtr, ytr, Xte, yte, names)
    run_xgboost(Xtr, ytr, Xte, yte, names)
    best = run_lightgbm(Xtr, ytr, Xte, yte, names, n_trials=50)

    mp = os.path.join(MODELS_DIR, "best_model.pkl")
    with open(mp, "wb") as f:
        pickle.dump(best, f)

    print(f"\nBest model saved → {mp}")
    print("\nView MLflow UI:")
    print("  mlflow ui")
    print("  → http://localhost:5000")
    print("\nTraining complete!")
