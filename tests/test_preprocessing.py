#!/usr/bin/env python3
"""
Test preprocessing pipeline with mock data.
"""

import sys
from pathlib import Path
sys.path.append('src')

from pipeline.preprocess import load_and_clean, extract_features, compute_zone_statistics
from loguru import logger

def main():
    """Test the preprocessing pipeline."""
    logger.info("Testing preprocessing pipeline with mock data...")
    
    # Load mock data
    csv_path = Path("data/raw/chicago_crimes_mock.csv")
    logger.info(f"Loading mock data from {csv_path}")
    
    df = load_and_clean(csv_path)
    logger.info(f"Loaded {len(df):,} records")
    
    # Extract features
    df_features = extract_features(df)
    logger.info(f"Extracted features for {len(df_features):,} records")
    
    # Compute zone statistics
    zone_stats = compute_zone_statistics(df_features)
    logger.info(f"Computed statistics for {len(zone_stats):,} zones")
    
    # Save processed data
    processed_dir = Path("data/processed")
    processed_dir.mkdir(exist_ok=True)
    
    df_features.to_csv(processed_dir / "chicago_crime_processed.csv", index=False)
    zone_stats.to_csv(processed_dir / "zone_statistics.csv", index=False)
    
    logger.info(f"Saved processed data to {processed_dir}")
    
    # Print summary
    print("\n" + "="*60)
    print("✅ PREPROCESSING PIPELINE TEST COMPLETE")
    print("="*60)
    print(f"✅ Loaded crimes:        {len(df):,} records")
    print(f"✅ Processed features:   {len(df_features):,} records")
    print(f"✅ Unique zones:         {df_features['zone_id'].nunique():,}")
    print(f"✅ Date range:           {df_features['Date'].min()} to {df_features['Date'].max()}")
    print(f"✅ Crime types:          {df_features['Primary Type'].nunique()}")
    print(f"✅ Processed data saved: {processed_dir}")
    print("="*60)

if __name__ == "__main__":
    main()
