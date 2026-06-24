"""
pipeline/catalog_merger.py
==========================
Aggregates per-day pipeline outputs into master-level files.

Functions
---------
merge_daily_catalogs    — read all daily flare_catalog.csv files, add DATE
                          column, concatenate, sort, write master catalog
generate_statistics     — produce a per-day + totals classification table
write_processing_summary— serialise all DayResult dicts to JSON

Outputs written to outputs/master/
  master_flare_catalog.csv  — every detected flare, all days, sorted by time
  flare_statistics.csv      — per-day counts by classification + totals row
  processing_summary.json   — full DayResult records for every attempted day
"""

import json
import logging
import datetime
from pathlib import Path
from typing import Dict, List

import pandas as pd

logger = logging.getLogger(__name__)


# ===========================================================================
# Public API
# ===========================================================================

def merge_daily_catalogs(
    daily_dir: Path,
    master_dir: Path,
    day_results: List[Dict],
) -> pd.DataFrame:
    """
    Read every per-day flare_catalog.csv and concatenate into a master catalog.

    Only days whose DayResult status is "success" are included.  A DATE
    column (YYYYMMDD string) is prepended to every row so the source day is
    always traceable.  Rows are sorted chronologically by START_TIME_EPOCH.

    Parameters
    ----------
    daily_dir   : Path to outputs/daily/
    master_dir  : Path to outputs/master/  (created if absent)
    day_results : List of DayResult dicts from day_processor.process_day()

    Returns
    -------
    Combined DataFrame.  Empty DataFrame if no successful days exist.
    """
    master_dir = Path(master_dir)
    master_dir.mkdir(parents=True, exist_ok=True)

    successful_dates = sorted(
        r["date"] for r in day_results if r["status"] == "success"
    )

    frames = []
    for date_str in successful_dates:
        catalog_path = Path(daily_dir) / date_str / "flare_catalog.csv"

        if not catalog_path.exists():
            logger.warning(
                "[%s] flare_catalog.csv not found — skipping from master", date_str
            )
            continue

        try:
            df = pd.read_csv(catalog_path)
        except Exception as exc:
            logger.error("[%s] Cannot read catalog: %s", date_str, exc)
            continue

        if df.empty:
            # Zero-flare days: no rows to contribute, but the day is still noted
            logger.debug("[%s] Zero flares — contributing no rows to master", date_str)
            continue

        # Prepend DATE column so the source day is traceable
        df.insert(0, "DATE", date_str)
        frames.append(df)
        logger.debug("[%s] Loaded %d flare(s) from catalog", date_str, len(df))

    if frames:
        master_df = pd.concat(frames, ignore_index=True)
        master_df.sort_values("START_TIME_EPOCH", inplace=True, ignore_index=True)
        logger.info(
            "Master catalog: %d total flare(s) from %d successful day(s)",
            len(master_df), len(successful_dates),
        )
    else:
        logger.warning(
            "No flare events found across all days — "
            "master_flare_catalog.csv will be header-only"
        )
        # Emit an empty DataFrame with the expected columns so downstream
        # scripts (Milestone 5 feature engineering) can still open the file.
        master_df = pd.DataFrame(columns=[
            "DATE", "START_IDX", "END_IDX",
            "START_TIME_EPOCH", "START_TIME_UTC",
            "PEAK_TIME_EPOCH", "PEAK_TIME_UTC",
            "END_TIME_EPOCH", "END_TIME_UTC",
            "PEAK_RATE_RAW", "PEAK_RATE_SUB",
            "FLUENCE", "DURATION_SECONDS", "CLASSIFICATION",
        ])

    out_path = master_dir / "master_flare_catalog.csv"
    master_df.to_csv(out_path, index=False)
    logger.info("Wrote  master_flare_catalog.csv  (%d rows)", len(master_df))

    return master_df


def generate_statistics(
    master_df: pd.DataFrame,
    day_results: List[Dict],
    master_dir: Path,
) -> pd.DataFrame:
    """
    Build a per-day classification breakdown and write flare_statistics.csv.

    Columns
    -------
    DATE, STATUS, TOTAL_FLARES, WEAK, MODERATE, STRONG, PROCESSING_TIME_S, ERROR

    A TOTAL row is appended as the final row of the file.

    Parameters
    ----------
    master_df   : Combined flare DataFrame from merge_daily_catalogs().
    day_results : List of DayResult dicts.
    master_dir  : Path to outputs/master/.

    Returns
    -------
    Statistics DataFrame (includes the TOTAL row).
    """
    master_dir = Path(master_dir)
    master_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for result in sorted(day_results, key=lambda r: r["date"]):
        cl = result.get("classifications") or {"Weak": 0, "Moderate": 0, "Strong": 0}
        rows.append({
            "DATE":               result["date"],
            "STATUS":             result["status"],
            "TOTAL_FLARES":       result.get("n_flares", 0),
            "WEAK":               cl.get("Weak",     0),
            "MODERATE":           cl.get("Moderate", 0),
            "STRONG":             cl.get("Strong",   0),
            "PROCESSING_TIME_S":  round(result.get("duration_s", 0.0), 2),
            "ERROR":              result.get("error") or "",
        })

    stats_df = pd.DataFrame(rows)

    # Append a TOTAL summary row
    if not stats_df.empty:
        n_success = sum(1 for r in day_results if r["status"] == "success")
        n_failed  = sum(1 for r in day_results if r["status"] == "failed")
        n_skipped = sum(1 for r in day_results if r["status"] == "skipped")
        n_nodata  = sum(1 for r in day_results if r["status"] == "no_data")

        totals_row = {
            "DATE":              "TOTAL",
            "STATUS":            (
                f"{n_success} success  "
                f"{n_failed} failed  "
                f"{n_skipped} skipped  "
                f"{n_nodata} no_data"
            ),
            "TOTAL_FLARES":      int(stats_df["TOTAL_FLARES"].sum()),
            "WEAK":              int(stats_df["WEAK"].sum()),
            "MODERATE":          int(stats_df["MODERATE"].sum()),
            "STRONG":            int(stats_df["STRONG"].sum()),
            "PROCESSING_TIME_S": round(float(stats_df["PROCESSING_TIME_S"].sum()), 2),
            "ERROR":             "",
        }
        stats_df = pd.concat(
            [stats_df, pd.DataFrame([totals_row])], ignore_index=True
        )

    out_path = master_dir / "flare_statistics.csv"
    stats_df.to_csv(out_path, index=False)
    # Subtract 1 for the TOTAL row when reporting
    n_day_rows = max(0, len(stats_df) - 1)
    logger.info("Wrote  flare_statistics.csv  (%d day rows + TOTAL)", n_day_rows)

    return stats_df


def write_processing_summary(
    day_results: List[Dict],
    master_dir: Path,
) -> None:
    """
    Serialise all DayResult dicts to processing_summary.json.

    The JSON has two top-level keys:
      "run_info"  — timestamp and aggregate counts
      "days"      — list of individual DayResult dicts

    This file is the primary input for Milestone 5 forecasting feature
    engineering (duty cycles, flare rates, gap analysis, etc.).

    Parameters
    ----------
    day_results : List of DayResult dicts from day_processor.process_day().
    master_dir  : Path to outputs/master/.
    """
    master_dir = Path(master_dir)
    master_dir.mkdir(parents=True, exist_ok=True)

    n_success = sum(1 for r in day_results if r["status"] == "success")
    n_failed  = sum(1 for r in day_results if r["status"] == "failed")
    n_skipped = sum(1 for r in day_results if r["status"] == "skipped")
    n_nodata  = sum(1 for r in day_results if r["status"] == "no_data")

    document = {
        "run_info": {
            "generated_at":          datetime.datetime.utcnow().isoformat() + "Z",
            "total_days_attempted":  len(day_results),
            "successful":            n_success,
            "failed":                n_failed,
            "skipped":               n_skipped,
            "no_data":               n_nodata,
            "total_flares_detected": sum(
                r.get("n_flares", 0) for r in day_results if r["status"] == "success"
            ),
        },
        "days": sorted(day_results, key=lambda r: r["date"]),
    }

    out_path = master_dir / "processing_summary.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(document, fh, indent=4, default=str)

    logger.info(
        "Wrote  processing_summary.json  "
        "(%d/%d days successful, %d total flares)",
        n_success,
        len(day_results),
        document["run_info"]["total_flares_detected"],
    )
