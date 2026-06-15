import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime, timezone, timedelta

# Adjust path to import src
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ingestion.real_data_loader import load_solexs_data, load_hel1os_data
from src.ingestion.contracts import CalibratedFrame
from src.preprocessing.processor import TelemetryProcessor
from src.preprocessing.aligner import StreamAligner
from src.nowcasting.detector import NowcastingDetector
from src.forecasting.features import FeatureExtractor
from src.forecasting.model import SolarFlareForecaster
from src.storage.db import SolarFlareDatabase

def main():
    print("=== Aditya-L1 Solar Flare Detection Pipeline Ingestion Daemon ===")
    
    # 1. Define Paths
    solexs_file = os.path.join("data", "AL1_SOLEXS_20260612_SDD2_L1.lc.gz")
    hel1os_files = [
        os.path.join("data", "hel1os_20260612_czt1_00h.fits"),
        os.path.join("data", "hel1os_20260612_czt1_12h.fits")
    ]
    
    # Verify file paths exist
    if not os.path.exists(solexs_file):
        print(f"Error: SoLEXS file not found: {solexs_file}")
        sys.exit(1)
    for fp in hel1os_files:
        if not os.path.exists(fp):
            print(f"Error: HEL1OS file not found: {fp}")
            sys.exit(1)
            
    # 2. Parse Telemetry
    print("\n--- Step 1: Parsing FITS Telemetry Files ---")
    df_slx = load_solexs_data(solexs_file, scale_factor=1e-9)
    df_h1o = load_hel1os_data(hel1os_files, extension_idx=5) # CZT1 18-160 keV
    
    # 3. Preprocess Telemetry (Denoising, dead-time correction, background subtraction)
    print("\n--- Step 2: Preprocessing and Denoising ---")
    processor = TelemetryProcessor()
    df_slx_clean = processor.process_telemetry_batch(df_slx)
    df_h1o_clean = processor.process_telemetry_batch(df_h1o)
    
    # 4. Stream Alignment and Resampling to 1 Hz
    print("\n--- Step 3: Stream Alignment and 1 Hz Resampling ---")
    # Initialize with 120s buffer age to optimize search speed (max gap is 15s)
    aligner = StreamAligner(max_buffer_age_seconds=120)
    
    # Create lookup dicts by timestamp for O(1) frame lookup
    print("Indexing telemetry frames...")
    slx_dict = {row["timestamp"]: row for _, row in df_slx_clean.iterrows()}
    h1o_dict = {row["timestamp"]: row for _, row in df_h1o_clean.iterrows()}
    
    start_time = min(df_slx_clean["timestamp"].min(), df_h1o_clean["timestamp"].min())
    end_time = max(df_slx_clean["timestamp"].max(), df_h1o_clean["timestamp"].max())
    print(f"Alignment grid: {start_time.isoformat()} to {end_time.isoformat()}")
    
    aligned_states = []
    curr_time = start_time
    total_seconds = int((end_time - start_time).total_seconds()) + 1
    
    print("Resampling time series step-by-step...")
    for i in range(total_seconds):
        # Push frame if present in SoLEXS at this second
        if curr_time in slx_dict:
            row = slx_dict[curr_time]
            frame_slx = CalibratedFrame(
                instrument="SOLEXS",
                timestamp=curr_time,
                flux_measured=row["solexs_flux_measured"],
                flux_corrected=row["solexs_flux_clean"],
                flux_clean=row["solexs_flux_clean"],
                background_flux=row["solexs_bg_flux"],
                background_sigma=row["solexs_bg_sigma"],
                is_saturated=bool(row["solexs_saturated"]),
                is_interpolated=False,
                quality_status=row["system_status"]
            )
            aligner.push_frame(frame_slx)
            
        # Push frame if present in HEL1OS at this second
        if curr_time in h1o_dict:
            row = h1o_dict[curr_time]
            frame_h1o = CalibratedFrame(
                instrument="HEL1OS",
                timestamp=curr_time,
                flux_measured=row["hel1os_flux_measured"],
                flux_corrected=row["hel1os_flux_clean"],
                flux_clean=row["hel1os_flux_clean"],
                background_flux=row["hel1os_bg_flux"],
                background_sigma=row["hel1os_bg_sigma"],
                is_saturated=bool(row["hel1os_saturated"]),
                is_interpolated=False,
                quality_status=row["system_status"]
            )
            aligner.push_frame(frame_h1o)
            
        aligned = aligner.align_and_resample(curr_time)
        if aligned:
            aligned_states.append(aligned)
            
        curr_time += timedelta(seconds=1)
        if i % 20000 == 0 and i > 0:
            print(f"Processed {i}/{total_seconds} seconds...")
            
    print(f"Aligned state grid has {len(aligned_states)} seconds of telemetry.")
    if len(aligned_states) == 0:
        print("Error: No overlapping aligned states found!")
        sys.exit(1)
        
    aligned_df = pd.DataFrame([s.to_dict() for s in aligned_states])
    aligned_df["timestamp"] = pd.to_datetime(aligned_df["timestamp"])
    
    # 5. Nowcasting (Flare Catalogue Matching)
    print("\n--- Step 4: Nowcasting and Flare Event Detection ---")
    nowcaster = NowcastingDetector()
    detected_flares = []
    
    db = SolarFlareDatabase()
    
    # Log flare events sequentially
    for idx, row in aligned_df.iterrows():
        nowcaster.compute_neupert_index(row["hel1os_flux"], row["hel1os_bg"], dt=1.0)
        event_summary, nowcast_triggered = nowcaster.process_data_point(row.to_dict())
        if event_summary:
            detected_flares.append(event_summary)
            # Register flare event directly to database
            db.register_flare_event(
                start_time=event_summary["start_time"],
                peak_time=event_summary["peak_time"],
                end_time=event_summary["end_time"],
                peak_flux=event_summary["peak_flux"],
                flare_class=event_summary["flare_class"],
                confidence=event_summary["confidence"],
                temperature_mk=None,
                hardness_ratio=row["hardness_ratio"],
                hxr_peak_flux=event_summary.get("hxr_peak_flux"),
                hxr_peak_time=event_summary.get("hxr_peak_time"),
                hxr_sxr_peak_offset_seconds=event_summary.get("hxr_sxr_peak_offset_seconds"),
                neupert_index=nowcaster._neupert_integral
            )
            
    print(f"Detected {len(detected_flares)} flare event(s):")
    for idx, flare in enumerate(detected_flares):
        print(f"[{idx+1}] Start: {flare['start_time']} | Peak: {flare['peak_time']} | End: {flare['end_time']}")
        print(f"    Peak SXR Flux: {flare['peak_flux']:.3e} (Class {flare['flare_class']}) | Confidence: {flare['confidence']}")
        if flare['hxr_peak_flux'] > 0:
            print(f"    HXR Peak: {flare['hxr_peak_flux']:.1f} counts/s | Peak offset: {flare['hxr_sxr_peak_offset_seconds']}s")
            
    # 6. Forecasting Features & Model Prediction
    print("\n--- Step 5: Feature Engineering & Forecasting ---")
    extractor = FeatureExtractor()
    feats_df = extractor.compute_features(aligned_df)
    
    forecaster = SolarFlareForecaster()
    probs = forecaster.predict_probability(feats_df)
    feats_df["forecast_prob"] = probs
    
    print("Forecasting summary:")
    print(f"Peak Warning Probability: {feats_df['forecast_prob'].max():.4f}")
    high_prob_times = feats_df[feats_df["forecast_prob"] > 0.5]
    print(f"Time steps with forecast probability > 50%: {len(high_prob_times)} seconds.")
    
    # 7. Write Aligned Telemetry to DB in Batch
    print("\n--- Step 6: Persisting Aligned Telemetry to DB ---")
    db_df = feats_df.rename(columns={
        "solexs_flux": "solexs_flux_clean",
        "solexs_bg": "solexs_bg_flux",
        "hel1os_flux": "hel1os_flux_clean",
        "hel1os_bg": "hel1os_bg_flux"
    })
    
    db.write_aligned_states_batch(db_df)
    print("Database write complete.")
    print("=== Pipeline Execution Successful ===")

if __name__ == "__main__":
    main()
