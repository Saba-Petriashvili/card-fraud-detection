"""
Overnight tuning of LightGBM with Optuna.

What it does:
  - Tries many LightGBM settings, one "trial" at a time.
  - Each trial trains on FIT and is scored by PR-AUC on VALID. Test is never loaded.
  - Optuna learns from earlier trials which settings look promising and tries
    more settings near those.
  - Every finished trial is saved to a small database file, so if the laptop
    stops halfway, running the script again continues where it left off.

Run from the project folder:
    python scripts/tune_lgbm.py

Results (read them in the morning):
    reports/tuning/best_params.json   the best settings + number of trees
    reports/tuning/trials.csv         every trial with its settings and scores
"""

import json
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import optuna
import pandas as pd

# LightGBM 4.7 renamed `eval_set`; the old name still works, so hide its warning
# (keeps the script working on older LightGBM versions too).
warnings.filterwarnings("ignore", message="The argument 'eval_set' is deprecated")

# Let Python find the `src` package (this file lives in scripts/, one level down).
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import ALL_FEATURES, TARGET_COL  # noqa: E402
from src.metrics import evaluate  # noqa: E402

# ---- Settings for the run -------------------------------------------------
TIME_LIMIT_HOURS = 5      # stop starting new trials after this long
MAX_TRIALS = 150          # ...or after this many trials, whichever comes first
MAX_TREES = 5000          # upper limit; early stopping usually stops much sooner
EARLY_STOPPING = 200      # stop a trial if valid PR-AUC hasn't improved for 200 trees

DATA_PROCESSED = ROOT / "data" / "processed"
OUT_DIR = ROOT / "reports" / "tuning"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---- Data: fit and valid only ----------------------------------------------
cols = ALL_FEATURES + [TARGET_COL, "split"]
features = pd.read_parquet(DATA_PROCESSED / "features.parquet", columns=cols)
fit = features[features["split"] == "fit"]
valid = features[features["split"] == "valid"]
# Valid needs the amounts for `evaluate`; `amt` is already one of the features.
print(f"fit: {len(fit):,} rows | valid: {len(valid):,} rows")


def objective(trial: optuna.Trial) -> float:
    """Train one LightGBM with settings chosen by Optuna; return valid PR-AUC."""
    settings = {
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 1000, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.01, 50.0, log=True),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
    }
    model = lgb.LGBMClassifier(
        n_estimators=MAX_TREES,
        subsample_freq=1,              # needed for `subsample` to take effect
        metric="average_precision",    # LightGBM's name for PR-AUC
        random_state=0,
        verbose=-1,
        **settings,
    )
    model.fit(
        fit[ALL_FEATURES], fit[TARGET_COL],
        eval_set=[(valid[ALL_FEATURES], valid[TARGET_COL])],
        callbacks=[lgb.early_stopping(EARLY_STOPPING, verbose=False)],
    )
    scores = model.predict_proba(valid[ALL_FEATURES])[:, 1]   # uses the best number of trees
    result = evaluate(valid[TARGET_COL], scores, valid["amt"])

    # Save extra information with the trial, for reading in the morning.
    trial.set_user_attr("n_trees", int(model.best_iteration_))
    for key, value in result.items():
        trial.set_user_attr(key, value)
    return result["pr_auc"]


if __name__ == "__main__":
    study = optuna.create_study(
        study_name="lgbm_pr_auc",
        direction="maximize",
        storage=f"sqlite:///{(OUT_DIR / 'optuna_lgbm.db').as_posix()}",
        load_if_exists=True,                          # continue an interrupted run
        sampler=optuna.samplers.TPESampler(seed=0),
    )
    # First trial = our current settings from notebook 03, so tuning can only improve on them.
    if len(study.trials) == 0:
        study.enqueue_trial({"learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 100,
                             "reg_lambda": 5.0, "colsample_bytree": 1.0, "subsample": 1.0})

    start = time.time()
    study.optimize(objective, n_trials=MAX_TRIALS, timeout=TIME_LIMIT_HOURS * 3600)
    print(f"\nFinished {len(study.trials)} trials in {(time.time() - start) / 3600:.1f} h")

    best = study.best_trial
    best_out = {"pr_auc": best.value, "n_trees": best.user_attrs["n_trees"], "settings": best.params,
                "valid_results": {k: v for k, v in best.user_attrs.items() if k != "n_trees"}}
    (OUT_DIR / "best_params.json").write_text(json.dumps(best_out, indent=2))
    study.trials_dataframe().to_csv(OUT_DIR / "trials.csv", index=False)
    print(f"Best valid PR-AUC: {best.value:.4f} (trial {best.number})")
    print(json.dumps(best_out, indent=2))