"""
pipeline/config.py
==================
Central configuration for the SolarFlare 30-day batch pipeline.

All tunable parameters live here.  No magic numbers appear anywhere else in
the codebase.  To change a threshold, window size, or path, edit only this
file.

Detection parameters reflect the validated Milestone 1 values and must NOT
be changed without re-validating against the confirmed test day (20260517).
"""

PIPELINE_CONFIG: dict = {

    # ── Detection parameters ───────────────────────────────────────────────────
    # Validated on 20260517 (SDD2).  Do not modify without re-running validation.

    # Number of sigma above background required to trigger a candidate event.
    "n_sigma": 5.0,

    # Minimum consecutive seconds the signal must stay above threshold to count
    # as a valid trigger (rejects cosmic-ray single-sample spikes).
    "min_trigger_duration_s": 5,

    # Maximum gap (seconds) between two trigger blocks that will be bridged
    # into a single merged event.
    "max_gap_bridge_s": 10,

    # Events shorter than this (seconds) after merging are discarded.
    "min_event_duration_s": 10,

    # Rolling window size (seconds) for the default background median.
    "default_bg_window_s": 3600,

    # Wider rolling window used when local residuals are noisy.
    "adaptive_bg_window_s": 7200,

    # Local-std threshold (cts/s) above which the wider window is selected.
    "noise_threshold": 4.0,

    # ── Instrument selector ────────────────────────────────────────────────────
    # SDD2 only for Milestone 3.
    # Reason: SDD1 had zero GTI intervals on the validated observation day.
    # HEL1OS integration will provide a second instrument stream in a later
    # milestone; multi-detector fusion is out of scope here.
    "detector": "SDD2",

    # ── Directory paths (relative to project root) ────────────────────────────
    "raw_data_dir":       "data/raw_data",
    "extracted_dir":      "data/extracted",
    "daily_outputs_dir":  "outputs/daily",
    "master_outputs_dir": "outputs/master",
    "logs_dir":           "outputs/logs",

    # ── Processing behaviour ──────────────────────────────────────────────────
    # True  → skip a day if outputs/daily/YYYYMMDD/flare_catalog.csv exists.
    # False → always reprocess (set via --force-reprocess CLI flag).
    "skip_existing": True,

    # ── Milestone 2 forward-compatibility ─────────────────────────────────────
    # When True, data_manager will attempt to resolve the .pi.gz (spectral)
    # file path and store it in the DayManifest.  The file is NOT read or
    # parsed until Milestone 2; this flag simply ensures the path is captured
    # so Milestone 2 has a ready-made reference without re-scanning the tree.
    "resolve_pi_path": True,
}
