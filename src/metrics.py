"""
Evaluation helpers, so every model in the project is scored the same way.

Each model gives every transaction a SCORE: higher = more likely fraud.
We judge the score in two ways:
  1. PR-AUC: how well the score puts frauds at the top of the list, over all cutoffs.
  2. The alert budget: the bank can check at most 0.5% of transactions, so we flag
     the top 0.5% scores and count how much fraud (and fraud money) they catch.
"""

import numpy as np
from sklearn.metrics import average_precision_score

ALERT_BUDGET = 0.005   # flag at most 0.5% of transactions (README assumption)


def evaluate(y_true, scores, amounts, budget: float = ALERT_BUDGET) -> dict:
    """Score one model on one set of transactions. Returns a dict of results."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    amounts = np.asarray(amounts, dtype=float)

    # Flag the highest scores until the budget is used up.
    n_alerts = int(len(scores) * budget)
    top = np.argsort(-scores, kind="mergesort")[:n_alerts]   # row positions, highest first
    flagged = np.zeros(len(scores), dtype=bool)
    flagged[top] = True

    is_fraud = y_true == 1
    caught = flagged & is_fraud

    return {
        "pr_auc": float(average_precision_score(y_true, scores)),
        "alerts": n_alerts,
        "fraud_caught": int(caught.sum()),
        "recall_pct": float(caught.sum() / is_fraud.sum() * 100),
        "precision_pct": float(caught.sum() / n_alerts * 100),
        "fraud_money_caught_pct": float(amounts[caught].sum() / amounts[is_fraud].sum() * 100),
    }
    