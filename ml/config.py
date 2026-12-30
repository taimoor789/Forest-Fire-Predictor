import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))  # so `import fire_risk` / `collect_weather_grid_eccc` work from ml/ scripts

_LAZY_SOURCE_CONSTANTS = {
    "GAP_REINIT_DAYS": ("fire_risk", "GAP_REINIT_DAYS"),
    "TREND_HISTORY_DAYS": ("fire_risk", "TREND_HISTORY_DAYS"),
    "HRDPS_LAT_CUTOFF": ("collect_weather_grid_eccc", "HRDPS_LAT_CUTOFF"),
}


def __getattr__(name):
    if name in _LAZY_SOURCE_CONSTANTS:
        import importlib
        module_name, attr_name = _LAZY_SOURCE_CONSTANTS[name]
        return getattr(importlib.import_module(module_name), attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

SEED = 42

GRID_MIN_LAT, GRID_MAX_LAT = 41.0, 83.0
GRID_MIN_LON, GRID_MAX_LON = -141.0, -52.0
GRID_STEP_DEG = 0.5

LAND_MASK_BUFFER_KM = 10
CELL_ID_FMT = "{lat:.4f}_{lon:.4f}"  # matches FireWeatherProcessor._cell_key in fire_risk.py,
                                      # so grid_domain joins directly to data/fwi_state.json

SPATIAL_BLOCK_SIZE_DEG = 4.0
SPATIAL_BLOCK_BUFFER_RING = 1  # exclude cells in blocks adjacent to a held-out
N_SPATIAL_FOLDS = 5  # group-k-fold over block_id (ml/splits.py) -- fold 0 is

NFDB_FULL_ARCHIVE_URL = "https://cwfis.cfs.nrcan.gc.ca/downloads/nfdb/fire_point/current_version/NFDB_point.zip"
HISTORICAL_FIRE_LOOKBACK_YEARS = 20  # log1p(count of fires in the prior 20 years) is primary;
                                       # see ml/build_historical_fire.py for the sensitivity variants
HISTORICAL_FIRE_MIN_YEAR = 1980       # NFDB reporting is considered reasonably complete from here

GROUND_TRUTH_MAX_ATTRIBUTION_KM = 60.0   # cap beyond which a fire is unattributed, not forced to a distant cell
GROUND_TRUTH_SENSITIVITY_BUFFER_KM = 30.0  # secondary buffer-join variant, reported not primary

LABEL_WINDOWS_DAYS = [0, 1, 2]  # all three emitted as separate columns; label_w2 is primary
PRIMARY_LABEL_WINDOW = 2

TRAINING_YEARS = [2019, 2020, 2021, 2022, 2023]
HOLDOUT_YEAR = 2023  # most recent -- Stage 8's temporal regime holds this out entirely

REPLAY_WARMUP_DAYS = 75  # days of weather to replay before the modelling window starts,

FIRE_SEASON_START_MD = (4, 1)   # Apr 1 -- modelling ROWS are restricted to this window;
FIRE_SEASON_END_MD = (10, 31)   # Oct 31 -- the full year is still replayed for accumulation state

TOP_K_FRACTIONS = [0.01, 0.05]  # precision/recall@top-1%, @top-5%
N_BOOTSTRAP = 1000               # block bootstrap (over block_id, never rows) for CIs

GATE_MIN_RELATIVE_PR_AUC_LIFT_VS_RAW_FWI = 0.25
GATE_MAX_CALIBRATION_ECE = 0.02

DATA_DIR = REPO_ROOT / "data"
REFERENCE_DIR = DATA_DIR / "reference"
DOCS_DIR = REPO_ROOT / "docs"
RESULTS_DIR = REPO_ROOT / "results"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"  # manifest.json only -- not for model binaries, see MODEL_COMPONENTS_DIR
ARCHIVE_DIR = REPO_ROOT / "archive"
MANIFEST_PATH = ARTIFACTS_DIR / "manifest.json"

MODEL_COMPONENTS_DIR = REPO_ROOT / "model_components"

GRID_DOMAIN_PATH = DATA_DIR / "grid_domain_v1.parquet"


def cell_id(lat: float, lon: float) -> str:
    return CELL_ID_FMT.format(lat=lat, lon=lon)
