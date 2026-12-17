"""
Feature engineering for card fraud detection.

LEAKAGE RULE
------------
Every feature for a transaction is calculated from:
  1. the transaction itself, and
  2. the SAME card's EARLIER transactions.
Fraud labels (`is_fraud`) are never used to build a feature, because in a
real bank they only arrive days later, after a customer disputes a charge.

`assert_past_only()` at the bottom of this file checks both parts of the rule.
"""

import numpy as np
import pandas as pd

TIME_COL = "trans_date_trans_time"
CARD_COL = "cc_num"
TARGET_COL = "is_fraud"

NIGHT_START_HOUR = 22   # 22:00 ...
NIGHT_END_HOUR = 4      # ... up to 03:59 (EDA: 84.8% of fraud)

# Feature groups: used to train models and for the ablation study.
TRANSACTION_FEATURES = ["amt", "category", "hour", "is_night"]   # day_of_week dropped: weekday lift only 0.8-1.3 on fit
VELOCITY_FEATURES = [
    "secs_since_prev_tx",   # gap to the card's previous transaction
    "prev_gap_secs",        # the gap before that one ("quiet, then fast" pattern)
    "tx_count_1h",          # card's transactions in the previous 1 hour
    "tx_count_24h",         # card's transactions in the previous 24 hours
    "amt_sum_24h",          # money the card spent in the previous 24 hours
]
AMOUNT_HISTORY_FEATURES = [
    "amt_vs_card_median",   # this amount / median of the card's earlier amounts
    "amt_vs_prev_amt",      # this amount / the card's previous amount
]
HISTORY_FEATURES = VELOCITY_FEATURES + AMOUNT_HISTORY_FEATURES
ALL_FEATURES = TRANSACTION_FEATURES + HISTORY_FEATURES


def combine_train_test(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Stack train and test into one table, remembering where each row came from.

    History features need each card's earlier transactions. The first test
    transactions of a card need its history from the training period, and a
    real bank would have that history too, so we compute features on both
    files together and split them again afterwards.
    """
    combined = pd.concat(
        [train.assign(source="train"), test.assign(source="test")],
        ignore_index=True,
    )
    return combined


def add_transaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features that need only the transaction itself."""
    out = df.copy()
    hour = out[TIME_COL].dt.hour
    out["hour"] = hour
    out["is_night"] = ((hour >= NIGHT_START_HOUR) | (hour < NIGHT_END_HOUR)).astype("int8")
    out["day_of_week"] = out[TIME_COL].dt.dayofweek          # Monday = 0
    out["category"] = out["category"].astype("category")     # LightGBM reads this natively
    return out


def add_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features built from the same card's EARLIER transactions only."""
    # 1. Sort by card, then time. kind="mergesort" keeps the original order
    #    for transactions with identical timestamps (a "stable" sort).
    out = df.sort_values([CARD_COL, TIME_COL], kind="mergesort").reset_index(drop=True)
    by_card = out.groupby(CARD_COL, sort=False)

    # 2. Time since the card's previous transaction (NaN for its first one).
    out["secs_since_prev_tx"] = by_card[TIME_COL].diff().dt.total_seconds()
    out["prev_gap_secs"] = out.groupby(CARD_COL, sort=False)["secs_since_prev_tx"].shift(1)

    # 3. Count and money in the previous 1 h / 24 h.
    #    closed="left" means the window is [t - 24h, t): it stops just BEFORE
    #    the current transaction, so the current one is never counted.
    for window, suffix in [("1h", "1h"), ("24h", "24h")]:
        rolled = (
            out.groupby(CARD_COL, sort=False)
            .rolling(window, on=TIME_COL, closed="left")["amt"]
        )
        counts = rolled.count()
        # The result comes back indexed by (card, time) in the same row order
        # as `out` (already sorted by card and time). Check that, then copy the
        # values across by position. An empty window gives NaN, so fill with 0.
        assert (counts.index.get_level_values(0) == out[CARD_COL].to_numpy()).all()
        assert (counts.index.get_level_values(1) == out[TIME_COL].to_numpy()).all()
        out[f"tx_count_{suffix}"] = counts.fillna(0).astype("int32").to_numpy()
        if suffix == "24h":
            out["amt_sum_24h"] = rolled.sum().fillna(0).to_numpy()

    # 4. Amount compared with the card's own history.
    #    shift(1) first, so the current amount is not part of its own median.
    past_median = by_card["amt"].transform(lambda s: s.shift(1).expanding().median())
    out["amt_vs_card_median"] = out["amt"] / past_median
    prev_amt = by_card["amt"].shift(1)
    out["amt_vs_prev_amt"] = out["amt"] / prev_amt

    return out


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Run every feature step. Returns a new table sorted by card and time."""
    out = add_transaction_features(df)
    out = add_history_features(out)
    return out


def add_split(df: pd.DataFrame, valid_months: int = 3) -> pd.DataFrame:
    """Label each row as 'fit', 'valid' or 'test'.

    - test : everything from fraudTest.csv (used ONCE, at the very end)
    - valid: the last `valid_months` months of fraudTrain.csv
    - fit  : the rest of fraudTrain.csv (the model learns from this)
    """
    out = df.copy()
    train_end = out.loc[out["source"] == "train", TIME_COL].max()
    cutoff = train_end - pd.DateOffset(months=valid_months)
    out["split"] = np.where(
        out["source"] == "test", "test",
        np.where(out[TIME_COL] >= cutoff, "valid", "fit"),
    )
    return out


def assert_past_only(df: pd.DataFrame, n_cards: int = 25, seed: int = 0) -> None:
    """Check the leakage rule on a sample of cards. Raises AssertionError if broken.

    Test 1 - no future data: cut each card's history at a random moment and
             rebuild the features. Rows before the cut must not change.
             If any feature looked at later transactions, they would change.
    Test 2 - no labels: shuffle `is_fraud` and rebuild the features.
             Nothing may change, because labels must never be used.
    """
    rng = np.random.default_rng(seed)
    cards = rng.choice(df[CARD_COL].unique(), size=n_cards, replace=False)
    sample = df[df[CARD_COL].isin(cards)]

    full = build_features(sample)

    # Test 1: cut at a random time per card
    cut_parts = []
    for card, g in sample.groupby(CARD_COL):
        times = g[TIME_COL].sort_values()
        cut_time = times.iloc[rng.integers(1, len(times))]
        cut_parts.append(g[g[TIME_COL] < cut_time])
    truncated = build_features(pd.concat(cut_parts))
    # Match rows by their unique transaction ID when it is available.
    key = ["trans_num"] if "trans_num" in df.columns else [CARD_COL, TIME_COL, "amt"]
    merged = truncated.merge(full, on=key, suffixes=("_cut", "_full"))
    assert len(merged) == len(truncated), "row count changed in merge - duplicate keys?"
    for col in HISTORY_FEATURES:
        a, b = merged[f"{col}_cut"], merged[f"{col}_full"]
        same = np.isclose(a, b, equal_nan=True)
        assert same.all(), f"'{col}' changes when future rows are removed -> leakage"

    # Test 2: shuffle labels
    shuffled = sample.copy()
    shuffled[TARGET_COL] = rng.permutation(shuffled[TARGET_COL].to_numpy())
    rebuilt = build_features(shuffled)
    for col in HISTORY_FEATURES:
        same = np.isclose(rebuilt[col], full[col], equal_nan=True)
        assert same.all(), f"'{col}' depends on is_fraud -> leakage"

    print(f"Leakage checks passed on {n_cards} cards: "
          "no feature uses future transactions or fraud labels.")