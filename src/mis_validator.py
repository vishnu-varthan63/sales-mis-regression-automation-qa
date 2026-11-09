"""Sales MIS validation & ABC Pareto calculation helper for regression testing."""

import numpy as np
import pandas as pd


def validate_sales_frame(raw_df: pd.DataFrame, sku_master: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    merged = raw_df.merge(
        sku_master[["sku_id", "category", "list_price", "unit_cost", "lead_time_days"]],
        on="sku_id",
        how="left",
    )
    is_null = merged["sku_id"].isna()
    is_dup = merged.duplicated(subset=["tx_id"], keep="first")
    is_bad_price = merged["unit_selling_price"] <= 0
    is_outlier = merged["unit_selling_price"] > (merged["list_price"] * 2.5)

    flags = []
    for n, d, bp, o in zip(is_null, is_dup, is_bad_price, is_outlier):
        reasons = []
        if n:
            reasons.append("MISSING_SKU")
        if d:
            reasons.append("DUPLICATE_TX_ID")
        if bp:
            reasons.append("NEGATIVE_OR_ZERO_PRICE")
        if o:
            reasons.append("PRICE_OUTLIER_>2.5X_LIST")
        flags.append("; ".join(reasons))

    merged["validation_flag"] = flags
    anomalies = merged[merged["validation_flag"] != ""].copy()
    clean = merged[merged["validation_flag"] == ""].drop(columns=["validation_flag"]).copy()
    clean["gross_margin"] = np.round(clean["revenue"] - (clean["units_sold"] * clean["unit_cost"]), 2)
    return clean, anomalies


def classify_abc(clean_df: pd.DataFrame) -> pd.DataFrame:
    perf = (
        clean_df.groupby("sku_id", as_index=False)
        .agg(total_revenue=("revenue", "sum"))
        .sort_values("total_revenue", ascending=False)
        .reset_index(drop=True)
    )
    perf["cum_pct"] = 100.0 * perf["total_revenue"].cumsum() / perf["total_revenue"].sum()
    perf["abc_class"] = np.where(
        perf["cum_pct"] <= 70.0, "A",
        np.where(perf["cum_pct"] <= 90.0, "B", "C")
    )
    return perf
