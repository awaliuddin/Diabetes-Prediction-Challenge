"""
Evaluation metric helpers.
"""

from sklearn.metrics import roc_auc_score


def calculate_roc_auc(y_true, y_pred):
    """Return ROC-AUC score."""
    return roc_auc_score(y_true, y_pred)
