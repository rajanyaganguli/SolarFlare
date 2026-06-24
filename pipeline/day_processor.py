"""
pipeline/day_processor.py
=========================
Orchestrates the complete detection pipeline for a single observation day.

Detection logic lives entirely inside flare_detection.py, which is imported
here as a library.  This module calls those functions with config-driven
parameters — it does NOT implement or modify any algorithm.

One corrupted or missing day raises an exception that is caught here and
logged; the batch loop in run_pipeline.py is never interrupted.

Forward-compatibility notes
---------------------------
- FlareEvent.spectrum is already defined as None in flare_detection.py.
  Milestone 2 will populate it by calling spectral analysis functions before
  save_intermediate_outputs().  No changes to this file are needed for that.
- The DayResult dict stores pi_path so Milestone 2 and 5 can locate the
  spectral data without re-scanning the extraction tree.
- Placeholder directories outputs/daily/YYYYMMDD/spectra/ and .../features/
  are created here so downstream milestones find a predictable layout.
"""

import sys
import time as _time
import logging
from pathlib import Path
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Locate and import the validated detection module without modifying it.
# The import-time sys.path manipulation runs once when this module is first
# loaded; subsequent imports of flare_detection anywhere in the process reuse
# the cached module object.
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DETECTION_DIR = (
    _PROJECT_ROOT
    / "aditya-l1-solar-flare-detection-main"
    / "aditya-l1-solar-flare-detection-main"
)

if str(_DETECTION_DIR) not in sys.path:
    sys.path.insert(0, str(_DETECTION_DIR))

# Set non-interactive matplotlib backend BEFORE pyplot is imported by
# flare_detection.  This prevents any attempt to open a display window
# during batch processing (critical on headless servers and in batch mode).
import matplotlib
matplotlib.use("Agg")

import flare_detection as fd  # noqa: E402  (must follow sys.path + backend setup)

logger = logging.getLogger(__name__)


# ===========================================================================
# Public API
# ===========================================================================

def should_skip(output_dir: Path, force: bool) -> bool:
    """
    Return True when a day's outputs already exist and force-reprocess is off.

    flare_catalog.csv is used as the sentinel because it is the last file
    written by flare_detection.save_intermediate_outputs().  Its presence
    means the previous run completed successfully.

    Parameters
    ----------
    output_dir : Expected per-day output directory (outputs/daily/YYYYMMDD/).
    force      : When True, always return False (process regardless).
    """
    if force:
        return False
    sentinel = output_dir / "flare_catalog.csv"
    return sentinel.exists()


def process_day(
    manifest: Dict,
    output_dir: Path,
    config: Dict,
    force: bool = False,
) -> Dict:
    """
    Run the full detection pipeline for one observation day.

    Steps (delegated entirely to flare_detection.py functions):
      1. Load SoLEXS light curve and GTI, apply authoritative GTI masking
      2. Adaptive rolling-median background estimation
      3. Rolling-MAD dynamic sigma estimation
      4. Consecutive-point trigger detection (>= 5 s above 5-sigma threshold)
      5. Gap bridging and minimum-duration event filtering
      6. Save per-day outputs (catalog, lightcurve, background CSV, plot)
      7. Create milestone placeholder directories (spectra/, features/)

    Parameters
    ----------
    manifest   : DayManifest dict from data_manager.resolve_input_files().
    output_dir : Target directory — outputs/daily/YYYYMMDD/.
    config     : PIPELINE_CONFIG dict from pipeline/config.py.
    force      : When True, overwrite existing outputs.

    Returns
    -------
    DayResult dict with keys: date, detector, status, n_flares,
    classifications, duration_s, output_dir, pi_path, error,
    skipped_reason, observation_meta.
    """
    date_str = manifest["date_str"]
    t0 = _time.monotonic()

    # -- Guard: skip if complete outputs exist and force is off ----------------
    if should_skip(output_dir, force):
        logger.info(
            "[%s] Skipped — outputs already exist "
            "(pass --force-reprocess to overwrite)",
            date_str,
        )
        return _build_result(
            date_str, manifest, "skipped", skipped_reason="outputs_exist"
        )

    # -- Guard: required FITS files must be present ----------------------------
    if not manifest["lc_found"] or not manifest["gti_found"]:
        missing = "lc" if not manifest["lc_found"] else "gti"
        logger.error(
            "[%s] Required input file missing — %s", date_str, missing
        )
        return _build_result(
            date_str, manifest, "no_data", error=f"missing_{missing}_file"
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        logger.info("[%s] --- Step 1/6: Loading data and applying GTI mask ---", date_str)
        time_arr, counts_raw, counts_cleaned, gti_starts, gti_stops, meta = (
            fd.load_solexs_data(manifest["lc_path"], manifest["gti_path"])
        )

        logger.info("[%s] --- Step 2/6: Adaptive background estimation --------", date_str)
        background = fd.estimate_background_adaptive(
            time_arr,
            counts_cleaned,
            default_window=config["default_bg_window_s"],
            active_window=config["adaptive_bg_window_s"],
            noise_threshold=config["noise_threshold"],
        )

        logger.info("[%s] --- Step 3/6: Rolling-MAD sigma estimation ----------", date_str)
        sigma = fd.estimate_dynamic_sigma(
            counts_cleaned,
            background,
            window=config["default_bg_window_s"],
        )
        threshold = background + config["n_sigma"] * sigma

        logger.info("[%s] --- Step 4/6: Consecutive-point trigger detection ----", date_str)
        trigger_mask = fd.detect_flares_consecutive(
            counts_cleaned,
            background,
            sigma,
            n_sigma=config["n_sigma"],
            min_trigger_duration=config["min_trigger_duration_s"],
        )

        logger.info("[%s] --- Step 5/6: Gap bridging and event filtering -------", date_str)
        events = fd.merge_and_filter_events(
            trigger_mask,
            time_arr,
            counts_cleaned,
            background,
            max_gap=config["max_gap_bridge_s"],
            min_duration=config["min_event_duration_s"],
        )

        logger.info("[%s] --- Step 6/6: Saving outputs -------------------------", date_str)
        fd.save_intermediate_outputs(
            time_arr,
            counts_raw,
            counts_cleaned,
            background,
            threshold,
            events,
            meta,
            str(output_dir),
        )

        # Create empty milestone placeholder directories
        _create_milestone_placeholders(output_dir)

        elapsed = round(_time.monotonic() - t0, 2)
        n_flares = len(events)
        classifications = _tally_classifications(events)

        logger.info(
            "[%s] Complete — %d flare(s) detected in %.1fs  "
            "[Weak=%d  Moderate=%d  Strong=%d]",
            date_str, n_flares, elapsed,
            classifications["Weak"],
            classifications["Moderate"],
            classifications["Strong"],
        )
        _log_event_table(date_str, events)

        return _build_result(
            date_str, manifest, "success",
            n_flares=n_flares,
            classifications=classifications,
            duration_s=elapsed,
            output_dir=str(output_dir),
            observation_meta=meta,
        )

    except Exception as exc:
        elapsed = round(_time.monotonic() - t0, 2)
        logger.exception(
            "[%s] FAILED after %.1fs: %s", date_str, elapsed, exc
        )
        return _build_result(
            date_str, manifest, "failed",
            error=str(exc),
            duration_s=elapsed,
        )


# ===========================================================================
# Internal helpers
# ===========================================================================

def _create_milestone_placeholders(output_dir: Path) -> None:
    """
    Create empty subdirectories for outputs from future milestones.

    outputs/daily/YYYYMMDD/
      spectra/   <- Milestone 2: per-flare spectral data from .pi.gz
      features/  <- Milestone 5: forecasting feature vectors
    """
    (output_dir / "spectra").mkdir(exist_ok=True)
    (output_dir / "features").mkdir(exist_ok=True)


def _tally_classifications(events: list) -> Dict[str, int]:
    """Count flare events by classification label."""
    tally: Dict[str, int] = {"Weak": 0, "Moderate": 0, "Strong": 0}
    for ev in events:
        if ev.classification in tally:
            tally[ev.classification] += 1
    return tally


def _log_event_table(date_str: str, events: list) -> None:
    """Log a compact summary table of detected events."""
    if not events:
        return
    logger.info("[%s]  #   Class      Start (UTC)               Peak (UTC)                Dur(s)  Fluence", date_str)
    logger.info("[%s]  %s", date_str, "-" * 85)
    for i, ev in enumerate(events, start=1):
        logger.info(
            "[%s]  %-3d %-10s %-26s %-26s %-7.0f %.1f",
            date_str, i,
            ev.classification,
            fd.epoch_to_utc(ev.start_time),
            fd.epoch_to_utc(ev.peak_time),
            ev.duration,
            ev.fluence,
        )


def _build_result(
    date_str: str,
    manifest: Dict,
    status: str,
    n_flares: int = 0,
    classifications: Optional[Dict] = None,
    duration_s: float = 0.0,
    output_dir: Optional[str] = None,
    error: Optional[str] = None,
    skipped_reason: Optional[str] = None,
    observation_meta: Optional[Dict] = None,
) -> Dict:
    """
    Construct a DayResult dictionary.

    status options
    --------------
    "success"  — pipeline ran and saved outputs
    "skipped"  — output already existed and force=False
    "failed"   — pipeline raised an exception
    "no_data"  — required input files (lc/gti) were missing
    """
    return {
        "date":             date_str,
        "detector":         manifest.get("detector", "SDD2"),
        "status":           status,
        "n_flares":         n_flares,
        "classifications":  classifications or {"Weak": 0, "Moderate": 0, "Strong": 0},
        "duration_s":       duration_s,
        "output_dir":       output_dir,
        # Milestone 2 hook: store pi_path so spectral analysis can locate data
        # without re-scanning the extraction tree.
        "pi_path":          manifest.get("pi_path"),
        "error":            error,
        "skipped_reason":   skipped_reason,
        "observation_meta": observation_meta,
    }
