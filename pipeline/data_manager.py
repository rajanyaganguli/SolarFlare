"""
pipeline/data_manager.py
========================
Handles all data-layer concerns for the batch pipeline:

  discover_zip_files  — find and sort all SoLEXS ZIP archives in raw_data_dir
  extract_if_needed   — idempotent ZIP extraction (skip if already done)
  resolve_input_files — build a DayManifest dict with paths to lc, gti, pi files

Nothing in this module touches detection logic.
"""

import re
import logging
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Pattern for SoLEXS ZIP filenames: AL1_SLX_L1_YYYYMMDD_vX.Y.zip
# ---------------------------------------------------------------------------
_ZIP_DATE_RE = re.compile(
    r"^AL1_SLX_L1_(\d{8})_v\d+\.\d+\.zip$",
    re.IGNORECASE,
)


# ===========================================================================
# Public API
# ===========================================================================

def discover_zip_files(raw_data_dir: Path) -> List[Tuple[str, Path]]:
    """
    Discover all SoLEXS ZIP files in *raw_data_dir*, sorted chronologically.

    Filenames that do not match the expected pattern are logged and skipped.

    Parameters
    ----------
    raw_data_dir : Path
        Directory that contains AL1_SLX_L1_YYYYMMDD_vX.Y.zip files.

    Returns
    -------
    List of (date_str, zip_path) tuples, e.g. [("20260517", Path(...)), ...]
    sorted by date_str ascending.
    """
    raw_data_dir = Path(raw_data_dir)
    if not raw_data_dir.exists():
        raise FileNotFoundError(
            f"raw_data_dir does not exist: {raw_data_dir}"
        )

    found: List[Tuple[str, Path]] = []
    for zip_path in sorted(raw_data_dir.glob("*.zip")):
        m = _ZIP_DATE_RE.match(zip_path.name)
        if m:
            found.append((m.group(1), zip_path))
        else:
            logger.warning(
                "Unrecognised ZIP filename (skipping): %s", zip_path.name
            )

    logger.info(
        "Discovered %d SoLEXS ZIP file(s) in %s", len(found), raw_data_dir
    )
    return found


def extract_if_needed(zip_path: Path, extracted_dir: Path) -> Optional[Path]:
    """
    Extract *zip_path* into *extracted_dir*/<zip_stem>/ — idempotently.

    If the target directory already exists the extraction is skipped
    (resume-friendly behaviour).  A failed extraction returns None so the
    caller can record the day as "failed" without crashing the whole batch.

    Parameters
    ----------
    zip_path      : Path to a single SoLEXS ZIP file.
    extracted_dir : Root extraction directory (data/extracted/).

    Returns
    -------
    Path to the per-day extraction root, or None on failure.
    """
    zip_path = Path(zip_path)
    extracted_dir = Path(extracted_dir)

    # Each ZIP gets its own subdirectory: extracted/AL1_SLX_L1_YYYYMMDD_v1.0/
    target_dir = extracted_dir / zip_path.stem

    if target_dir.exists():
        logger.debug("Already extracted, skipping: %s", target_dir.name)
        return target_dir

    extracted_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Extracting  %s  ->  %s", zip_path.name, target_dir)

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(target_dir)
        logger.info("Extraction complete: %s", target_dir.name)
        return target_dir

    except zipfile.BadZipFile as exc:
        logger.error("Corrupt ZIP — %s: %s", zip_path.name, exc)
        return None
    except Exception as exc:
        logger.error("Extraction failed — %s: %s", zip_path.name, exc)
        return None


def resolve_input_files(
    target_dir: Path,
    date_str: str,
    detector: str,
    resolve_pi: bool = True,
) -> Dict:
    """
    Build a *DayManifest* dictionary for a single observation day.

    The manifest stores fully-resolved paths for the light-curve (.lc),
    Good Time Interval (.gti), and spectral (.pi) FITS files.  The .pi
    path is resolved but **not read** until Milestone 2.

    File resolution tries three storage patterns in order:
      1. sdd_dir/<base>.gz          — gzip-compressed directly in SDD dir
      2. sdd_dir/<base>/<base>      — uncompressed, nested inside a folder
      3. sdd_dir/<base>             — uncompressed, flat

    Parameters
    ----------
    target_dir  : Per-ZIP extraction root,
                  e.g. extracted/AL1_SLX_L1_20260517_v1.0/
    date_str    : Eight-digit date string, e.g. "20260517".
    detector    : "SDD2" (or "SDD1" for future use).
    resolve_pi  : Whether to attempt .pi file resolution (Milestone 2 hook).

    Returns
    -------
    DayManifest dict — see _build_manifest() for field descriptions.
    """
    target_dir = Path(target_dir)

    # The ZIP's internal root folder has the same name as the ZIP stem.
    # Extracted layout:
    #   extracted/AL1_SLX_L1_20260517_v1.0/      <- target_dir
    #     AL1_SLX_L1_20260517_v1.0/              <- zip_stem (internal root)
    #       SDD1/
    #       SDD2/
    #         AL1_SOLEXS_20260517_SDD2_L1.lc.gz
    #         AL1_SOLEXS_20260517_SDD2_L1.gti.gz
    #         AL1_SOLEXS_20260517_SDD2_L1.pi.gz
    zip_stem = target_dir.name
    sdd_dir = target_dir / zip_stem / detector

    if not sdd_dir.exists():
        logger.warning(
            "[%s] %s directory not found: %s", date_str, detector, sdd_dir
        )
        return _empty_manifest(date_str, detector, sdd_dir)

    lc_base  = f"AL1_SOLEXS_{date_str}_{detector}_L1.lc"
    gti_base = f"AL1_SOLEXS_{date_str}_{detector}_L1.gti"
    pi_base  = f"AL1_SOLEXS_{date_str}_{detector}_L1.pi"

    lc_path  = _find_file(sdd_dir, lc_base)
    gti_path = _find_file(sdd_dir, gti_base)
    pi_path  = _find_file(sdd_dir, pi_base) if resolve_pi else None

    manifest = _build_manifest(
        date_str=date_str,
        detector=detector,
        sdd_dir=sdd_dir,
        lc_path=lc_path,
        gti_path=gti_path,
        pi_path=pi_path,
    )

    # Log resolution results
    if not manifest["lc_found"]:
        logger.warning(
            "[%s] Light-curve file not found in %s", date_str, sdd_dir
        )
    if not manifest["gti_found"]:
        logger.warning(
            "[%s] GTI file not found in %s", date_str, sdd_dir
        )
    if resolve_pi and not manifest["pi_found"]:
        # Not an error — .pi may not ship in every delivery
        logger.debug(
            "[%s] Spectral (.pi) file not found in %s "
            "(will be needed for Milestone 2)",
            date_str, sdd_dir,
        )

    return manifest


# ===========================================================================
# Internal helpers
# ===========================================================================

def _find_file(sdd_dir: Path, base_name: str) -> Optional[Path]:
    """
    Try multiple storage patterns for a FITS file, returning the first hit.

    Patterns tried (in priority order):
      1. <base>.gz           — gzip directly in the SDD directory
      2. <base>/<base>       — uncompressed file inside a same-name folder
      3. <base>              — uncompressed file flat in the SDD directory
    """
    candidates = [
        sdd_dir / (base_name + ".gz"),   # most common in ISRO deliveries
        sdd_dir / base_name / base_name, # uncompressed nested folder
        sdd_dir / base_name,             # uncompressed flat
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _build_manifest(
    date_str: str,
    detector: str,
    sdd_dir: Path,
    lc_path: Optional[Path],
    gti_path: Optional[Path],
    pi_path: Optional[Path],
) -> Dict:
    """
    Assemble a DayManifest dictionary.

    Fields
    ------
    date_str   : "YYYYMMDD"
    detector   : "SDD2"
    sdd_dir    : Absolute path to the detector subdirectory (str)
    lc_path    : Resolved .lc or .lc.gz path (str or None)
    gti_path   : Resolved .gti or .gti.gz path (str or None)
    pi_path    : Resolved .pi or .pi.gz path (str or None) — Milestone 2 hook
    lc_found   : bool
    gti_found  : bool
    pi_found   : bool
    """
    return {
        "date_str":  date_str,
        "detector":  detector,
        "sdd_dir":   str(sdd_dir),
        "lc_path":   str(lc_path)  if lc_path  else None,
        "gti_path":  str(gti_path) if gti_path else None,
        "pi_path":   str(pi_path)  if pi_path  else None,   # Milestone 2
        "lc_found":  lc_path  is not None,
        "gti_found": gti_path is not None,
        "pi_found":  pi_path  is not None,
    }


def _empty_manifest(date_str: str, detector: str, sdd_dir: Path) -> Dict:
    """Return a manifest with all paths unresolved (used when SDD dir is missing)."""
    return _build_manifest(
        date_str=date_str,
        detector=detector,
        sdd_dir=sdd_dir,
        lc_path=None,
        gti_path=None,
        pi_path=None,
    )
