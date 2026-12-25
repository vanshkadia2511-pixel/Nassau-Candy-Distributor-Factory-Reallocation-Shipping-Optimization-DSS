"""Central configuration and default scenario parameters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
_RAW_IN_DATA_DIR = ROOT_DIR / "data" / "raw" / "Nassau Candy Distributor.csv"
RAW_CSV_PATH = _RAW_IN_DATA_DIR if _RAW_IN_DATA_DIR.exists() else ROOT_DIR / "Nassau Candy Distributor.csv"
REFERENCE_DIR = ROOT_DIR / "data" / "reference"
FACTORY_COORDS_PATH = REFERENCE_DIR / "factory_coords.csv"
PRODUCT_FACTORY_MAP_PATH = REFERENCE_DIR / "product_factory_map.csv"

PROCESSED_DIR = ROOT_DIR / "data" / "processed"
CLEAN_PARQUET_PATH = PROCESSED_DIR / "orders_clean.parquet"
QUALITY_REPORT_PATH = PROCESSED_DIR / "data_quality_report.json"
EDA_SUMMARY_PATH = PROCESSED_DIR / "eda_summary.json"
MODEL_METRICS_PATH = ROOT_DIR / "models" / "metrics.json"
MODELS_DIR = ROOT_DIR / "models"

SHIP_MODE_ORDER = ["Same Day", "First Class", "Second Class", "Standard Class"]
EXPECTED_SHIP_DAY_SHIFT_FALLBACK = 2000

DEFAULT_DETOUR_FACTOR = 1.30  # Industry midpoint between highway (1.15) and urban (1.45)
DEFAULT_FREIGHT_COST_PER_UNIT_1000KM = 0.25  # $/unit per 1,000 road-km (scenario assumption)
DEFAULT_CAPACITY_MULTIPLIER = 1.35  # Max factory capacity relative to current volume
DEFAULT_ALPHA_SPEED = 0.50  # 1.0 = pure distance/speed minimization, 0.0 = pure cost minimization
MIN_SAMPLE_HIGH_CONFIDENCE = 30
RANDOM_SEED = 42


@dataclass(frozen=True)
class ScenarioConfig:
    """User-configurable assumptions for unobserved operational parameters."""

    alpha_speed: float = DEFAULT_ALPHA_SPEED
    detour_factor: float = DEFAULT_DETOUR_FACTOR
    freight_cost_per_unit_1000km: float = DEFAULT_FREIGHT_COST_PER_UNIT_1000KM
    capacity_multiplier: float = DEFAULT_CAPACITY_MULTIPLIER
    enforce_compatibility: bool = False
    single_source_per_sku: bool = False
    allow_cross_factory_penalty_usd: float = 0.0  # Extra handling/transfer cost per reassigned unit
