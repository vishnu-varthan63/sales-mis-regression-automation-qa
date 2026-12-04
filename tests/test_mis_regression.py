"""Automated Regression & Data Quality Pytest Suite for Sales MIS Pipeline."""

from pathlib import Path
import pandas as pd
import pytest
from src.mis_validator import classify_abc, validate_sales_frame

DATA_DIR = Path(r"f:\resume\BA\sales-mis-excel-python-automation\data")


@pytest.fixture(scope="module")
def sample_inputs():
    sku_master = pd.DataFrame([
        {"sku_id": "SKU-1", "category": "Electronics", "list_price": 1000.0, "unit_cost": 700.0, "lead_time_days": 5},
        {"sku_id": "SKU-2", "category": "Accessories", "list_price": 200.0, "unit_cost": 100.0, "lead_time_days": 4},
        {"sku_id": "SKU-3", "category": "Home Care", "list_price": 100.0, "unit_cost": 50.0, "lead_time_days": 6},
    ])
    raw = pd.DataFrame([
        {"tx_id": "TX-1", "region": "South", "sku_id": "SKU-1", "units_sold": 5, "unit_selling_price": 950.0, "revenue": 4750.0},
        {"tx_id": "TX-1", "region": "South", "sku_id": "SKU-1", "units_sold": 5, "unit_selling_price": 950.0, "revenue": 4750.0},  # Dup
        {"tx_id": "TX-2", "region": "West", "sku_id": None, "units_sold": 1, "unit_selling_price": 200.0, "revenue": 200.0},     # Null SKU
        {"tx_id": "TX-3", "region": "East", "sku_id": "SKU-2", "units_sold": 2, "unit_selling_price": -50.0, "revenue": -100.0}, # Neg price
        {"tx_id": "TX-4", "region": "North", "sku_id": "SKU-2", "units_sold": 1, "unit_selling_price": 900.0, "revenue": 900.0}, # >2.5x outlier
        {"tx_id": "TX-5", "region": "South", "sku_id": "SKU-2", "units_sold": 3, "unit_selling_price": 200.0, "revenue": 600.0},
        {"tx_id": "TX-6", "region": "East", "sku_id": "SKU-3", "units_sold": 2, "unit_selling_price": 100.0, "revenue": 200.0},
    ])
    return raw, sku_master


def test_quarantines_all_four_anomaly_types(sample_inputs):
    raw, sku_master = sample_inputs
    clean, anomalies = validate_sales_frame(raw, sku_master)
    assert len(anomalies) == 4
    assert len(clean) == 3
    flags = " | ".join(anomalies["validation_flag"].tolist())
    for expected in ("DUPLICATE_TX_ID", "MISSING_SKU", "NEGATIVE_OR_ZERO_PRICE", "PRICE_OUTLIER_>2.5X_LIST"):
        assert expected in flags


def test_gross_margin_formula_reconciliation(sample_inputs):
    raw, sku_master = sample_inputs
    clean, _ = validate_sales_frame(raw, sku_master)
    # TX-1: 4750 - (5 * 700) = 1250
    row1 = clean[clean["tx_id"] == "TX-1"].iloc[0]
    assert row1["gross_margin"] == 1250.0


def test_abc_pareto_classification(sample_inputs):
    raw, sku_master = sample_inputs
    clean, _ = validate_sales_frame(raw, sku_master)
    abc = classify_abc(clean)
    assert abc.iloc[0]["sku_id"] == "SKU-1"
    assert abc.iloc[0]["abc_class"] in ("A", "B")  # 4750 / 5550 = 85.5% -> B boundary or A
    assert set(abc["abc_class"]).issubset({"A", "B", "C"})


@pytest.mark.parametrize("price,list_p,expect_clean", [
    (2500.0, 1000.0, True),   # Exact 2.5x boundary allowed
    (2500.01, 1000.0, False), # 2.5x + 0.01 flagged outlier
    (0.0, 1000.0, False),     # Zero boundary flagged
    (0.01, 1000.0, True),     # Min positive boundary allowed
])
def test_price_boundary_values(price, list_p, expect_clean):
    sku = pd.DataFrame([{"sku_id": "S1", "category": "C", "list_price": list_p, "unit_cost": 10.0, "lead_time_days": 5}])
    raw = pd.DataFrame([{"tx_id": "T1", "region": "South", "sku_id": "S1", "units_sold": 1, "unit_selling_price": price, "revenue": price}])
    clean, _ = validate_sales_frame(raw, sku)
    assert (len(clean) == 1) is expect_clean


def test_full_16k_dataset_regression_if_present():
    if not (DATA_DIR / "raw_sales_mis.csv").exists():
        pytest.skip("Full 16k dataset CSV not present in workspace")
    raw = pd.read_csv(DATA_DIR / "raw_sales_mis.csv")
    sku = pd.read_csv(DATA_DIR / "sku_master.csv")
    clean, anomalies = validate_sales_frame(raw, sku)
    assert len(raw) == 16640
    assert len(anomalies) == 398
    assert len(clean) == 16242
    assert clean["tx_id"].is_unique
    assert (clean["unit_selling_price"] > 0).all()
