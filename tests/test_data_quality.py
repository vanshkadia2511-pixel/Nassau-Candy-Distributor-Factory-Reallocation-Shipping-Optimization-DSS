"""Data quality and schema integrity tests."""

from nassau.data_loader import build_clean_dataset, load_reference_tables


def test_clean_dataset_integrity():
    df, qr = build_clean_dataset(save_outputs=False)
    assert len(df) == 10194
    assert qr["total_nulls_raw"] == 0
    assert qr["unmapped_product_rows"] == 0
    assert qr["financial_integrity"]["max_abs_gp_discrepancy"] < 1e-6
    assert qr["financial_integrity"]["total_sales"] == 141783.63
    assert qr["financial_integrity"]["total_gross_profit"] == 93442.80

    # Ensure 'Wonka Bar -Scrumdiddlyumptious' (2,064 rows) mapped properly via Product ID
    scrum = df[df["Product ID"] == "CHO-SCR-58000"]
    assert len(scrum) == 2064
    assert (scrum["current_factory"] == "Lot's O' Nuts").all()

    # Ensure US postal codes zero-padded to 5 digits & Canada kept as 3-char FSA
    us_pc = df.loc[df["Country/Region"] == "United States", "postal_code_clean"]
    ca_pc = df.loc[df["Country/Region"] == "Canada", "postal_code_clean"]
    assert (us_pc.str.len() == 5).all()
    assert (ca_pc.str.len() == 3).all()

    # Ensure coordinates populated for every row
    assert df["dest_lat"].notna().all()
    assert df["factory_lat"].notna().all()

    # Ensure Tukey 1.5x IQR extreme lead-time outliers are flagged (not dropped from accounting totals)
    assert "is_lead_time_outlier" in df.columns
    oa = qr["outlier_audit"]
    assert oa["lead_time_outlier_count"] == int(df["is_lead_time_outlier"].sum()) == 2
    assert oa["lead_time_outlier_row_ids"] == [1699, 1700]


def test_reference_tables_complete():
    fac, pmap = load_reference_tables()
    assert len(fac) == 5
    assert len(pmap) == 15
    assert pmap["product_id"].nunique() == 15
