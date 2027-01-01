import sys
from datetime import date, timedelta
from pathlib import Path

import cdsapi

from ml import config
from collect_weather_grid_eccc import PROVINCE_UTC_OFFSET, target_utc_hour_for_offset

RAW_DIR = config.REFERENCE_DIR / "era5"

HOURLY_VARIABLES = [
    "2m_temperature",
    "2m_dewpoint_temperature",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "surface_pressure",
]
PRECIP_VARIABLE = "total_precipitation"

TARGET_UTC_HOURS = sorted(set(target_utc_hour_for_offset(off) for off in PROVINCE_UTC_OFFSET.values()))

AREA = [config.GRID_MAX_LAT, config.GRID_MIN_LON, config.GRID_MIN_LAT, config.GRID_MAX_LON]  # N, W, S, E
GRID = [config.GRID_STEP_DEG, config.GRID_STEP_DEG]

CHUNK_MAX_DAYS = 150  # comfortably under the 214-day request size already verified to work


def season_day_range(year: int, lead_in_days: int = 1):
    start = date(year, *config.FIRE_SEASON_START_MD) - timedelta(days=lead_in_days)
    end = date(year, *config.FIRE_SEASON_END_MD)
    days = []
    d = start
    while d <= end:
        days.append(d)
        d += timedelta(days=1)
    return days


def _date_strings(days):
    return [d.isoformat() for d in days]


def _chunk_days(days, max_days=CHUNK_MAX_DAYS):
    return [days[i:i + max_days] for i in range(0, len(days), max_days)]


def chunk_paths(kind: str, year: int, n_chunks: int):
    return [RAW_DIR / f"{kind}_{year}_part{i}.grib" for i in range(n_chunks)]


def fetch_hourly(client: cdsapi.Client, year: int):
    days = season_day_range(year, lead_in_days=config.REPLAY_WARMUP_DAYS)
    chunks = _chunk_days(days)
    paths = chunk_paths("hourly", year, len(chunks))

    for chunk_days, out_path in zip(chunks, paths):
        if out_path.exists():
            print(f"  {out_path} already exists, skipping")
            continue
        print(f"  Requesting hourly vars for {year} [{chunk_days[0]}..{chunk_days[-1]}]: "
              f"{len(chunk_days)} days x {len(TARGET_UTC_HOURS)} hours x {len(HOURLY_VARIABLES)} vars")
        r = client.retrieve("reanalysis-era5-land", {
            "variable": HOURLY_VARIABLES,
            "date": _date_strings(chunk_days),
            "time": [f"{h:02d}:00" for h in TARGET_UTC_HOURS],
            "area": AREA,
            "grid": GRID,
            "data_format": "grib",
        })
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        r.download(str(out_path))
        print(f"  Wrote {out_path}")
    return paths


def fetch_precip(client: cdsapi.Client, year: int):
    days = season_day_range(year, lead_in_days=config.REPLAY_WARMUP_DAYS + 1)
    chunks = _chunk_days(days)
    paths = chunk_paths("precip", year, len(chunks))

    for chunk_days, out_path in zip(chunks, paths):
        if out_path.exists():
            print(f"  {out_path} already exists, skipping")
            continue
        print(f"  Requesting precip for {year} [{chunk_days[0]}..{chunk_days[-1]}]: "
              f"{len(chunk_days)} days x 24 hours = {len(chunk_days) * 24} fields")
        r = client.retrieve("reanalysis-era5-land", {
            "variable": [PRECIP_VARIABLE],
            "date": _date_strings(chunk_days),
            "time": [f"{h:02d}:00" for h in range(24)],
            "area": AREA,
            "grid": GRID,
            "data_format": "grib",
        })
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        r.download(str(out_path))
        print(f"  Wrote {out_path}")
    return paths


def fetch_all():
    client = cdsapi.Client()
    target_years = sorted(set(config.TRAINING_YEARS + [config.HOLDOUT_YEAR]))
    print(f"Fetching ERA5-Land for years: {target_years}")
    print(f"Target UTC hours (local noon somewhere in Canada): {TARGET_UTC_HOURS}")

    for year in target_years:
        print(f"\n=== {year} ===")
        fetch_hourly(client, year)
        fetch_precip(client, year)

    print("\nAll requests complete.")


if __name__ == "__main__":
    sys.exit(fetch_all())
