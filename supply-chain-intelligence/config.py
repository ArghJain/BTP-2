"""
Configuration for Supply Chain Intelligence Platform.
Compatible with Python 3.11.2.
"""

import os
from pathlib import Path

# Load .env from project root if present (optional)
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass

# Base paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "suppliers.db"
MODELS_DIR = BASE_DIR / "models"

# Trust API (your existing backend)
TRUST_API_URL = os.environ.get("TRUST_API_URL", "http://localhost:5000")

# LLM: groq | gemini (both have free tiers)
# Set via: (1) environment variables, or (2) .env file in project root (see .env.example)
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "groq")


GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", os.environ.get("GOOGLE_API_KEY"))


# Model names
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
# Default matches current Gemini API model IDs (gemini-1.5-flash returns 404 on v1beta).
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

# Timeouts
TRUST_API_TIMEOUT = int(os.environ.get("TRUST_API_TIMEOUT", "30"))
LLM_TIMEOUT = int(os.environ.get("LLM_TIMEOUT", "60"))

# 40 features expected by trust model (must match btp shap backend)
FEATURE_NAMES = [
    "revenue_m", "profit_margin", "operational_eff", "compliance_score",
    "cust_rating", "cust_feedback_count", "sustainability_idx", "innovation_idx",
    "delivery_timeliness", "after_sales", "debt_to_equity", "roa",
    "defect_rate", "capacity_util", "on_time_delivery", "warranty_claim_rate",
    "reg_violation_count", "certifications_count", "market_share", "employee_count",
    "training_hours_per_emp", "it_system_maturity", "supplier_diversity",
    "supply_chain_resilience", "carbon_intensity", "renewable_energy_ratio",
    "region_risk_index", "currency_volatility", "avg_lead_time_days", "expedite_ratio",
    "it_incident_rate", "data_quality_score", "contract_breach_count", "legal_dispute_count",
    "brand_reputation", "partnership_years", "mgmt_stability_index",
    "innovation_pipeline_strength", "cybersecurity_maturity", "digitization_level",
]

CATEGORIES = ["steel", "electronics", "chemicals", "machinery", "packaging", "textiles"]
# Indian states/regions for supplier dataset (India-focused)
REGIONS = ["Maharashtra", "Gujarat", "Tamil Nadu", "Karnataka", "Delhi", "West Bengal", "Rajasthan", "Uttar Pradesh"]
