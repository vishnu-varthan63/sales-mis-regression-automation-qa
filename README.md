# Sales MIS & Inventory Regression Automation Suite

**Role:** Application Test Engineer (QA) | **Stack:** Python `pytest`, Pandas Validation, Boundary Testing, Automated Data QA

![Sales MIS Regression Summary](./charts/qa_regression_pipeline.png)

## Coverage Summary
- **Data Quality Guard (`test_mis_regression.py`):** Tests duplicate transaction ID detection (`240`), missing SKUs (`95`), negative/zero pricing (`34`), and `>2.5x` price outliers (`29`)—quarantining **398 corrupted rows** across **16,640 raw SKU records**.
- **Boundary & Formula Verification:** Validates exact `2.5x` price thresholds, `0.00`/`0.01` price boundaries, gross margin math reconciliation, and ABC Pareto inventory logic.

## Run Locally
```bash
pytest -v
```
