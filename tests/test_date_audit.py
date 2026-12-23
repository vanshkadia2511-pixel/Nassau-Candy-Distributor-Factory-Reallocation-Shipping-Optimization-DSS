"""Date corruption detection and reconstruction invariants."""

from nassau.data_loader import build_clean_dataset


def test_date_shift_detected_and_reconstructed():
    df, qr = build_clean_dataset(save_outputs=False)
    da = qr["date_audit"]
    assert da["date_shift_detected"] is True
    assert da["inferred_ship_date_shift_days"] == 2000
    assert da["order_date_year_collapse_collisions"] == 525

    # Reconstructed lead times must be realistic & non-negative
    assert (df["lead_time_days"] >= 0).all()
    assert (df["lead_time_days"] <= 11).all()

    # Same Day orders must land strictly in [0, 1] days
    sd = df[df["Ship Mode"] == "Same Day"]["lead_time_days"]
    assert sd.min() == 0
    assert sd.max() == 1
    assert df["order_year"].nunique() == 4
