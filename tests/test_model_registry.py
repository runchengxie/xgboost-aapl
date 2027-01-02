from xgboost import XGBClassifier

from xgboost_aapl.model import MODEL_REGISTRY


def test_tree_classifier_identity():
    assert "lightgbm" not in MODEL_REGISTRY
    assert isinstance(MODEL_REGISTRY["xgboost"][0]({}), XGBClassifier)
