# Data Schema — Supply Chain Intelligence Platform

This document describes the database and CSV schema used for suppliers and ML data. Use it to prepare external or real datasets (e.g. from ERP exports) for loading via `data/load_external_data.py`. For the **LangGraph** orchestration layer (not the DB), see `LANGGRAPH_WORKFLOW.md` in the same folder.

---

## 1. Database: `data/suppliers.db` (SQLite)

### Table: `suppliers`

| Column | Type | Description |
|--------|------|--------------|
| `supplier_id` | INTEGER | Primary key. Unique identifier. |
| `name` | TEXT | Supplier display name (e.g. `Supplier_1_steel_Maharashtra_IN`). |
| `category` | TEXT | Product category. Must be one of: `steel`, `electronics`, `chemicals`, `machinery`, `packaging`, `textiles`. |
| `region` | TEXT | Indian state/region. Supported: `Maharashtra`, `Gujarat`, `Tamil Nadu`, `Karnataka`, `Delhi`, `West Bengal`, `Rajasthan`, `Uttar Pradesh`. |
| *(40 feature columns)* | REAL | See **Feature columns** below. |

**Indexes:** `category`, `region`.

### Feature columns (40 total)

These columns must match the Trust API (btp shap) expectations. All are numeric (REAL).

| Name | Typical range / meaning |
|------|-------------------------|
| revenue_m | Revenue (e.g. millions) |
| profit_margin | Percentage |
| operational_eff | 0–1 |
| compliance_score | 0–100 |
| cust_rating | 1–5 |
| cust_feedback_count | Count |
| sustainability_idx | 0–1 |
| innovation_idx | 0–1 |
| delivery_timeliness | 0–1 |
| after_sales | Score |
| debt_to_equity | Ratio |
| roa | Return on assets (%) |
| defect_rate | 0–1 |
| capacity_util | 0–1 |
| on_time_delivery | 0–1 |
| warranty_claim_rate | 0–1 |
| reg_violation_count | Count |
| certifications_count | Count |
| market_share | 0–1 |
| employee_count | Count |
| training_hours_per_emp | Hours |
| it_system_maturity | 0–1 |
| supplier_diversity | 0–1 |
| supply_chain_resilience | 0–1 |
| carbon_intensity | Metric |
| renewable_energy_ratio | 0–1 |
| region_risk_index | 0–1 |
| currency_volatility | 0–1 |
| avg_lead_time_days | Days |
| expedite_ratio | 0–1 |
| it_incident_rate | Rate |
| data_quality_score | 0–1 |
| contract_breach_count | Count |
| legal_dispute_count | Count |
| brand_reputation | Score |
| partnership_years | Years |
| mgmt_stability_index | 0–1 |
| innovation_pipeline_strength | 0–1 |
| cybersecurity_maturity | 0–1 |
| digitization_level | 0–1 |

### Table: `demand_history`

| Column | Type | Description |
|--------|------|--------------|
| category | TEXT | Same categories as in `suppliers`. |
| week_id | INTEGER | Week index (e.g. 0–51 for one year). |
| demand_quantity | REAL | Demand in units. |
| *(composite)* | | PRIMARY KEY (category, week_id). |

### Table: `orders`

| Column | Type | Description |
|--------|------|--------------|
| order_id | INTEGER | Primary key. |
| supplier_id | INTEGER | References `suppliers.supplier_id`. |
| category | TEXT | Product category. |
| quantity | REAL | Order quantity. |
| order_date | TEXT | Date in `YYYY-MM-DD` format. |

**Index:** `supplier_id`.

---

## 2. CSV format for external supplier data

For `data/load_external_data.py`, the CSV must have a header row with columns (in any order):

- **Required:** `supplier_id`, `name`, `category`, `region`
- **Optional but recommended:** All 40 feature names (see list above). If a feature is missing, it will be set to `0` or a default.

**Example header:**

```text
supplier_id,name,category,region,revenue_m,profit_margin,operational_eff,...
```

**Allowed categories:** steel, electronics, chemicals, machinery, packaging, textiles.

**Allowed regions:** Maharashtra, Gujarat, Tamil Nadu, Karnataka, Delhi, West Bengal, Rajasthan, Uttar Pradesh.

Use `data/export_sample_csv.py` to generate a sample CSV from the current DB; then edit or replace rows to use your own data and reload with `data/load_external_data.py`.

---

## 3. Generating and loading data

| Step | Command | Purpose |
|------|---------|---------|
| 1 | `python data/generate_data.py` | Create `suppliers.db` with 600 synthetic suppliers. |
| 2 | `python data/generate_ml_data.py` | Add `demand_history` and `orders`. |
| 3 | `python data/export_sample_csv.py` | Export first 50 suppliers to `data/sample_suppliers.csv`. |
| 4 | Edit `data/sample_suppliers.csv` (or provide your own CSV). | Replace/augment with real or external data. |
| 5 | `python data/load_external_data.py data/sample_suppliers.csv` | Load CSV into DB (append/update). Use `--replace` to clear suppliers first. |
| 6 | `python models/train_ml_models.py` | Retrain ML models after data changes. |

---

*End of schema documentation.*
