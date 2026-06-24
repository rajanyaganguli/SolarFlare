"""
pipeline/spectral_processor.py
==============================
Milestone 2 implementation.
Processes SoLEXS .pi.gz spectral data.

Responsibilities:
1. Load .pi.gz files and read COUNTS array.
2. Compute Soft, Hard counts and Hardness Ratio.
3. Save daily spectral_timeseries.csv.
4. Extract per-flare spectra based on flare_catalog.csv intervals.
5. Save flare_<N>_spectrum.csv to spectra/ directory.
"""

import os
import csv
import logging
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits

logger = logging.getLogger(__name__)

def process_spectra(pi_path: str, output_dir: Path, date_str: str) -> None:
    """
    Process the .pi.gz file to generate spectral timeseries and per-flare spectra.
    """
    if not pi_path or not os.path.exists(pi_path):
        logger.warning("[%s] Spectral file not found: %s", date_str, pi_path)
        return

    output_dir = Path(output_dir)
    
    logger.info("[%s] Loading spectral data from %s", date_str, Path(pi_path).name)
    try:
        with fits.open(pi_path) as hdul:
            data = hdul[1].data
            tstart = np.array(data['TSTART']).astype(float)
            counts = np.array(data['COUNTS']).astype(float)
    except Exception as exc:
        logger.error("[%s] Failed to load .pi.gz: %s", date_str, exc)
        return
        
    # 1. Compute soft, hard, and hardness ratio
    # Soft: channels 0-99 (inclusive) -> indices 0:100
    # Hard: channels 100-339 (inclusive) -> indices 100:340
    soft_counts = np.sum(counts[:, 0:100], axis=1)
    hard_counts = np.sum(counts[:, 100:340], axis=1)
    
    total_sh = soft_counts + hard_counts
    # Avoid division by zero warnings
    with np.errstate(divide='ignore', invalid='ignore'):
        hardness_ratio = hard_counts / total_sh
        hardness_ratio = np.nan_to_num(hardness_ratio, nan=0.0)

    # Save spectral timeseries
    ts_path = output_dir / "spectral_timeseries.csv"
    with open(ts_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["TIME", "SOFT_COUNTS", "HARD_COUNTS", "HARDNESS_RATIO"])
        for t, s, h, hr in zip(tstart, soft_counts, hard_counts, hardness_ratio):
            writer.writerow([t, s, h, hr])
    
    logger.info("[%s] Wrote spectral_timeseries.csv", date_str)

    # 2. Per-flare spectra
    catalog_path = output_dir / "flare_catalog.csv"
    if catalog_path.exists():
        df = pd.read_csv(catalog_path)
        if not df.empty:
            spectra_dir = output_dir / "spectra"
            spectra_dir.mkdir(parents=True, exist_ok=True)
            
            for idx, row in df.iterrows():
                flare_num = idx + 1
                # Ensure we handle START_IDX and END_IDX safely
                start_idx = int(row['START_IDX'])
                end_idx = int(row['END_IDX'])
                
                # Extract flare interval and sum over time (axis=0)
                flare_counts = counts[start_idx:end_idx+1, :]
                total_counts = np.nansum(flare_counts, axis=0)
                
                flare_spec_path = spectra_dir / f"flare_{flare_num}_spectrum.csv"
                with open(flare_spec_path, 'w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(["CHANNEL", "TOTAL_COUNTS"])
                    for ch, tc in enumerate(total_counts):
                        writer.writerow([ch, tc])
                        
            logger.info("[%s] Saved %d per-flare spectra", date_str, len(df))
