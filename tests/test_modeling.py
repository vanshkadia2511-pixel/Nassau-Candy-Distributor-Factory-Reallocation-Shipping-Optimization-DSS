"""ML pipeline leakage-free validation checks."""

from nassau.data_loader import build_clean_dataset
from nassau.modeling import ALL_FEATURES, train_and_evaluate_models


def test_no_leakage_features():
    forbidden = {"Ship Date", "ship_date_raw", "orig_ship_date", "raw_lead_time_days", "lead_time_days", "Order ID", "oid_year"}
    assert forbidden.isdisjoint(set(ALL_FEATURES))


def test_chronological_holdout_zero_overlap_and_metrics():
    df, _ = build_clean_dataset(save_outputs=False)
    art = train_and_evaluate_models(df, save_artifacts=False, remove_extreme_outliers=True)
    oh = art["outlier_handling"]
    assert oh["raw_rows"] == len(df)
    assert oh["extreme_outliers_removed"] == 2
    assert oh["modeling_rows"] == len(df) - 2
    assert art["validation_strategy"]["base_order_overlap"] == 0
    assert art["validation_strategy"]["train_rows"] + art["validation_strategy"]["test_rows"] == oh["modeling_rows"]
    assert art["best_ml_model_holdout"] in {"Linear Regression", "Random Forest", "Gradient Boosting"}
    assert "interpretability" in art["selection_criterion"].lower()
    for name in ["Ship-Mode Baseline", "Linear Regression", "Random Forest", "Gradient Boosting"]:
        assert name in art["models"]
        r2 = art["models"][name]["holdout_2024"]["r2"]
        assert 0.55 <= r2 <= 0.80  # Realistic band; >0.80 would indicate leakage


def test_outlier_removal_toggle_false_keeps_all_rows():
    df, _ = build_clean_dataset(save_outputs=False)
    art = train_and_evaluate_models(df, save_artifacts=False, remove_extreme_outliers=False)
    assert art["outlier_handling"]["extreme_outliers_removed"] == 0
    assert art["outlier_handling"]["modeling_rows"] == len(df)
    assert art["validation_strategy"]["train_rows"] + art["validation_strategy"]["test_rows"] == len(df)


def test_outlier_bounds_fit_strictly_on_training_split():
    df, _ = build_clean_dataset(save_outputs=False)
    df_mut = df.copy()
    test_idx = df_mut.index[df_mut["order_year"] == 2024][0]
    df_mut.loc[test_idx, "lead_time_days"] = 99.0
    base_test_rows = int((df["order_year"] == 2024).sum())

    art = train_and_evaluate_models(df_mut, save_artifacts=False, remove_extreme_outliers=True)
    # 2024 holdout row must NOT be dropped or used to widen IQR bounds
    assert art["validation_strategy"]["test_rows"] == base_test_rows
    assert art["outlier_handling"]["extreme_outliers_removed"] == 2
    assert art["outlier_handling"]["iqr_upper_bound_days"] == 8.0
