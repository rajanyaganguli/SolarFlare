"""
run_pipeline.py
===============
SolarFlare 30-Day Batch Processing Pipeline — Top-Level Entry Point

Milestone 3: Multi-day flare detection across all available SoLEXS SDD2 data.
Detection logic is entirely contained in flare_detection.py and is not
modified by this script.

Usage
-----
  python run_pipeline.py                               # all available days
  python run_pipeline.py --date-from 20260517 --date-to 20260531
  python run_pipeline.py --force-reprocess             # overwrite existing
  python run_pipeline.py --skip-merge                  # per-day only, no master
  python run_pipeline.py --log-level DEBUG             # verbose output

On Windows, if Unicode characters cause codec errors in the console, run:
  python -X utf8 run_pipeline.py
"""

import sys
import argparse
import logging
import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Project root is the directory that contains this file.
# All relative paths in PIPELINE_CONFIG are resolved against it.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.config import PIPELINE_CONFIG
from pipeline import data_manager, day_processor, catalog_merger, spectral_processor


# ===========================================================================
# CLI
# ===========================================================================

def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_pipeline.py",
        description="SolarFlare 30-Day Batch Detection Pipeline (Milestone 3)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
--------
  # Process all available days (skip days that already have outputs)
  python run_pipeline.py

  # Process a specific date range
  python run_pipeline.py --date-from 20260517 --date-to 20260531

  # Overwrite outputs for a single day
  python run_pipeline.py --date-from 20260601 --date-to 20260601 --force-reprocess

  # Run without generating the master catalog
  python run_pipeline.py --skip-merge

  # Verbose debug output
  python run_pipeline.py --log-level DEBUG
""",
    )
    parser.add_argument(
        "--date-from",
        metavar="YYYYMMDD",
        default=None,
        help="First day to process, inclusive. Default: earliest ZIP found.",
    )
    parser.add_argument(
        "--date-to",
        metavar="YYYYMMDD",
        default=None,
        help="Last day to process, inclusive. Default: latest ZIP found.",
    )
    parser.add_argument(
        "--detector",
        default=PIPELINE_CONFIG["detector"],
        choices=["SDD1", "SDD2"],
        help=(
            "SoLEXS detector to process (default: %(default)s). "
            "SDD2 only for Milestone 3."
        ),
    )
    parser.add_argument(
        "--force-reprocess",
        action="store_true",
        default=False,
        help=(
            "Overwrite existing per-day outputs instead of skipping them. "
            "Without this flag, days whose outputs/daily/YYYYMMDD/flare_catalog.csv "
            "already exists are skipped."
        ),
    )
    parser.add_argument(
        "--skip-merge",
        action="store_true",
        default=False,
        help=(
            "Stop after per-day processing. "
            "Skip generating outputs/master/ files."
        ),
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Console logging verbosity (default: %(default)s).",
    )
    return parser


# ===========================================================================
# Logging
# ===========================================================================

def _configure_logging(log_dir: Path, console_level_str: str) -> tuple:
    """
    Configure root logger with two handlers:
      - File handler  : DEBUG level, UTF-8, timestamped filename
      - Console handler: respects --log-level

    Returns (module logger, Path to log file).
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"run_{timestamp}.log"

    fmt = logging.Formatter(
        fmt="%(asctime)s  %(levelname)-8s  %(name)-30s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)  # capture everything; handlers filter

    # File handler — always full DEBUG so nothing is lost
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    root_logger.addHandler(fh)

    # Console handler — filtered by --log-level
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(getattr(logging, console_level_str))
    ch.setFormatter(fmt)
    root_logger.addHandler(ch)

    return logging.getLogger("run_pipeline"), log_file


# ===========================================================================
# Date filtering
# ===========================================================================

def _apply_date_range(zip_list, date_from, date_to):
    """
    Filter a list of (date_str, zip_path) tuples to the requested date range.
    Both bounds are inclusive.  None means no bound.
    """
    result = []
    for date_str, zip_path in zip_list:
        if date_from and date_str < date_from:
            continue
        if date_to and date_str > date_to:
            continue
        result.append((date_str, zip_path))
    return result


# ===========================================================================
# Final summary
# ===========================================================================

def _print_run_summary(
    day_results: list,
    log_file: Path,
    logger: logging.Logger,
) -> None:
    """Print a formatted summary table of every day's outcome to the log."""
    col_w = 75
    header = (
        f"  {'DATE':<10} {'STATUS':<10} {'FLARES':>7}"
        f" {'WEAK':>6} {'MOD':>5} {'STRONG':>7} {'TIME(s)':>8}"
    )
    sep = "  " + "-" * (col_w - 2)

    lines = [
        "",
        "=" * col_w,
        "  PIPELINE RUN SUMMARY",
        "=" * col_w,
        header,
        sep,
    ]

    _STATUS_TAG = {
        "success": "[OK]",
        "skipped": "[--]",
        "failed":  "[!!]",
        "no_data": "[NA]",
    }

    n_success = n_failed = n_skipped = n_nodata = 0
    total_flares = 0

    for r in sorted(day_results, key=lambda x: x["date"]):
        tag = _STATUS_TAG.get(r["status"], "[??]")
        cl  = r.get("classifications") or {}
        line = (
            f"  {r['date']:<10} {tag} {r['status']:<6}"
            f" {r.get('n_flares', 0):>7}"
            f" {cl.get('Weak',     0):>6}"
            f" {cl.get('Moderate', 0):>5}"
            f" {cl.get('Strong',   0):>7}"
            f" {r.get('duration_s', 0.0):>8.1f}"
        )
        if r["status"] == "failed" and r.get("error"):
            line += f"   <- {r['error']}"
        lines.append(line)

        if   r["status"] == "success": n_success += 1
        elif r["status"] == "failed":  n_failed  += 1
        elif r["status"] == "skipped": n_skipped += 1
        else:                          n_nodata  += 1
        total_flares += r.get("n_flares", 0)

    lines += [
        sep,
        f"  {'TOTAL':<10} {'':10} {total_flares:>7}",
        "",
        f"  Success : {n_success}   Skipped : {n_skipped}"
        f"   Failed : {n_failed}   No data : {n_nodata}",
        f"  Log     : {log_file}",
        "=" * col_w,
        "",
    ]

    for line in lines:
        logger.info(line)


def _write_failed_days_file(day_results: list, log_dir: Path) -> None:
    """
    Write outputs/logs/failed_days.txt listing every day that errored or
    had missing data.  File is omitted if there are no failures.
    """
    failures = [
        r for r in day_results if r["status"] in ("failed", "no_data")
    ]
    if not failures:
        return

    out_path = log_dir / "failed_days.txt"
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(
            f"# Failed / no-data days — "
            f"generated {datetime.datetime.utcnow().isoformat()}Z\n"
        )
        fh.write("# DATE\tSTATUS\tREASON\n")
        for r in sorted(failures, key=lambda x: x["date"]):
            fh.write(f"{r['date']}\t{r['status']}\t{r.get('error', '')}\n")

    logging.getLogger("run_pipeline").warning(
        "%d failed day(s) written to %s", len(failures), out_path
    )


# ===========================================================================
# Main
# ===========================================================================

def main(argv=None) -> int:
    """
    Orchestrate the full 30-day batch pipeline.

    Returns
    -------
    0 — all attempted days succeeded (or were skipped)
    1 — one or more days failed
    """
    args = _build_arg_parser().parse_args(argv)

    # ── Resolve all directories against the project root ──────────────────────
    cfg = PIPELINE_CONFIG.copy()
    cfg["detector"] = args.detector   # allow CLI override

    raw_data_dir  = PROJECT_ROOT / cfg["raw_data_dir"]
    extracted_dir = PROJECT_ROOT / cfg["extracted_dir"]
    daily_dir     = PROJECT_ROOT / cfg["daily_outputs_dir"]
    master_dir    = PROJECT_ROOT / cfg["master_outputs_dir"]
    log_dir       = PROJECT_ROOT / cfg["logs_dir"]

    # ── Configure logging ─────────────────────────────────────────────────────
    logger, log_file = _configure_logging(log_dir, args.log_level)

    logger.info("=" * 70)
    logger.info("  SolarFlare Batch Pipeline — Milestone 3")
    logger.info("  Project root : %s", PROJECT_ROOT)
    logger.info("  Detector     : %s", cfg["detector"])
    logger.info("  Date from    : %s", args.date_from or "(earliest available)")
    logger.info("  Date to      : %s", args.date_to   or "(latest available)")
    logger.info("  Force reproc : %s", args.force_reprocess)
    logger.info("  Skip merge   : %s", args.skip_merge)
    logger.info("=" * 70)

    # ── Phase 1: Discover ZIP files ───────────────────────────────────────────
    logger.info("")
    logger.info("Phase 1/3 — Discovering ZIP archives")
    try:
        all_zips = data_manager.discover_zip_files(raw_data_dir)
    except FileNotFoundError as exc:
        logger.error("raw_data_dir not found: %s", exc)
        return 1

    if not all_zips:
        logger.error("No SoLEXS ZIP files found in %s", raw_data_dir)
        return 1

    selected_zips = _apply_date_range(all_zips, args.date_from, args.date_to)
    if not selected_zips:
        logger.error(
            "No ZIP files in the date range %s – %s",
            args.date_from or "any", args.date_to or "any",
        )
        return 1

    logger.info(
        "Selected %d day(s) to process  (of %d discovered)",
        len(selected_zips), len(all_zips),
    )

    # ── Phase 2: Extract ZIPs ─────────────────────────────────────────────────
    logger.info("")
    logger.info("Phase 2/3 — Extracting ZIP archives (idempotent)")
    extracted_roots: dict = {}   # date_str -> Path to per-day extraction root

    for date_str, zip_path in selected_zips:
        target = data_manager.extract_if_needed(zip_path, extracted_dir)
        if target is not None:
            extracted_roots[date_str] = target
        else:
            logger.error("[%s] Extraction failed — day will be marked failed", date_str)

    # ── Phase 3: Per-day detection ────────────────────────────────────────────
    logger.info("")
    logger.info("Phase 3/3 — Per-day flare detection  (%d day(s))", len(selected_zips))
    logger.info("")

    day_results = []
    total = len(selected_zips)

    for idx, (date_str, _zip_path) in enumerate(selected_zips, start=1):
        progress_tag = f"[{idx:>2}/{total}]"

        # Day failed at extraction stage
        if date_str not in extracted_roots:
            logger.error("%s %s  -- extraction failed", progress_tag, date_str)
            day_results.append(
                day_processor._build_result(
                    date_str,
                    {"date_str": date_str, "detector": cfg["detector"]},
                    "failed",
                    error="zip_extraction_failed",
                )
            )
            continue

        # Resolve .lc, .gti, .pi paths
        manifest = data_manager.resolve_input_files(
            target_dir=extracted_roots[date_str],
            date_str=date_str,
            detector=cfg["detector"],
            resolve_pi=cfg.get("resolve_pi_path", True),
        )

        output_dir = daily_dir / date_str

        # Quick skip check before handing off to day_processor
        # (avoids printing the step headers for already-done days)
        if day_processor.should_skip(output_dir, args.force_reprocess):
            logger.info(
                "%s %s  [--] skipped (outputs exist)", progress_tag, date_str
            )
            day_results.append({
                "date":             date_str,
                "detector":         cfg["detector"],
                "status":           "skipped",
                "n_flares":         0,
                "classifications":  {"Weak": 0, "Moderate": 0, "Strong": 0},
                "duration_s":       0.0,
                "output_dir":       str(output_dir),
                "pi_path":          manifest.get("pi_path"),
                "error":            None,
                "skipped_reason":   "outputs_exist",
                "observation_meta": None,
            })
            continue

        logger.info("%s %s  processing ...", progress_tag, date_str)
        result = day_processor.process_day(
            manifest=manifest,
            output_dir=output_dir,
            config=cfg,
            force=args.force_reprocess,
        )

        # Milestone 2: Spectral processing
        if result["status"] == "success" and result.get("pi_path"):
            try:
                spectral_processor.process_spectra(
                    pi_path=result["pi_path"],
                    output_dir=output_dir,
                    date_str=date_str
                )
            except Exception as e:
                logger.error("[%s] Spectral processing failed: %s", date_str, e)

        day_results.append(result)

        # Single-line progress summary after each day
        tag = "[OK]" if result["status"] == "success" else "[!!]"
        logger.info(
            "%s %s  %s  %d flare(s)  (%.1fs)",
            progress_tag, date_str, tag,
            result.get("n_flares", 0),
            result.get("duration_s", 0.0),
        )

    # ── Phase 4 (optional): Generate master catalog and statistics ─────────────
    if not args.skip_merge:
        logger.info("")
        logger.info("Phase 4 — Generating master outputs")
        master_df = catalog_merger.merge_daily_catalogs(
            daily_dir, master_dir, day_results
        )
        catalog_merger.generate_statistics(master_df, day_results, master_dir)
        catalog_merger.write_processing_summary(day_results, master_dir)
    else:
        logger.info("Skipping master catalog generation (--skip-merge)")

    # ── Final summary ─────────────────────────────────────────────────────────
    _print_run_summary(day_results, log_file, logger)
    _write_failed_days_file(day_results, log_dir)

    n_failed = sum(1 for r in day_results if r["status"] == "failed")
    return 0 if n_failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
