"""ML pipeline leakage-free validation checks."""

from nassau.data_loader import build_clean_dataset
from nassau.modeling import ALL_FEATURES, train_and_evaluate_models


def test_no_leakage_features():
    forbidden = {"Ship Date", "ship_date_raw", "orig_ship_date", "raw_lead_time_days", "lead_time_days", "Order ID", "oid_year"}
    assert forbidden.isdisjoint(set(ALL_FEATURES))


def test_chronological_holdout_zero_overlap_and_metrics():
    df, _ = build_clean_dataset(save_outputs=False)
    art = train_and_evaluate_models(df, save_artifacts=False)
    assert art["validation_strategy"]["base_order_overlap"] == 0
    assert art["validation_strategy"]["train_rows"] + art["validation_strategy"]["test_rows"] == len(df)
    for name in ["Ship-Mode Baseline", "Linear Regression", "Random Forest", "Gradient Boosting"]:
        assert name in art["models"]
        r2 = art["models"][name]["holdout_2024"]["r2"]
        assert 0.55 <= r2 <= 0.80  # Realistic band; >0.80 would indicate leakage
