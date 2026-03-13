#!/usr/bin/env python3
"""
Standalone test for mock data preprocessing.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from loguru import logger


def load_and_clean(csv_path: Path) -> pd.DataFrame:
    """Load and clean mock crime data."""
    logger.info(f"Loading mock data from {csv_path}")
    
    df = pd.read_csv(csv_path)
    logger.info(f"Loaded {len(df):,} records")
    
    # Parse date column
    df['Date'] = pd.to_datetime(df['Date'], format='%m/%d/%Y %I:%M:%S %p')
    logger.info("Parsed date column")
    
    return df


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract temporal and spatial features."""
    logger.info("Extracting features...")
    
    df = df.copy()
    
    # Temporal features
    df['hour_of_day'] = df['Date'].dt.hour
    df['day_of_week'] = df['Date'].dt.dayofweek
    df['month'] = df['Date'].dt.month
    df['is_weekend'] = df['day_of_week'] >= 5
    df['is_night'] = (df['hour_of_day'] < 6) | (df['hour_of_day'] >= 20)
    
    # Spatial features
    df['zone_id'] = df['Latitude'].round(3).astype(str) + '_' + df['Longitude'].round(3).astype(str)
    
    # Severity scoring
    severity_map = {
        'HOMICIDE': 1.0,
        'ROBBERY': 0.9,
        'ASSAULT': 0.8,
        'BATTERY': 0.7,
        'BURGLARY': 0.6,
        'MOTOR VEHICLE THEFT': 0.6,
        'THEFT': 0.5,
        'ARSON': 0.8,
        'CRIMINAL DAMAGE': 0.4,
        'NARCOTICS': 0.5,
        'WEAPONS VIOLATION': 0.7,
        'DECEPTIVE PRACTICE': 0.3,
        'OTHER OFFENSE': 0.3
    }
    
    df['severity_score'] = df['Primary Type'].map(severity_map).fillna(0.3)
    
    logger.info(f"Extracted features for {len(df):,} records")
    logger.info(f"Unique zones: {df['zone_id'].nunique():,}")
    
    return df


def compute_zone_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute zone-level statistics."""
    logger.info("Computing zone statistics...")
    
    zone_stats = df.groupby('zone_id').agg({
        'ID': 'count',
        'Date': ['min', 'max'],
        'Latitude': 'mean',
        'Longitude': 'mean',
        'severity_score': 'mean',
        'Arrest': 'mean',
        'Primary Type': lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'Unknown',
        'hour_of_day': lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 12
    }).reset_index()
    
    # Flatten column names
    zone_stats.columns = [
        'zone_id', 'total_crimes', 'first_crime', 'last_crime',
        'center_latitude', 'center_longitude', 'avg_severity',
        'arrest_rate', 'most_common_crime', 'peak_hour'
    ]
    
    # Compute crimes per day
    zone_stats['days_active'] = (zone_stats['last_crime'] - zone_stats['first_crime']).dt.days + 1
    zone_stats['crimes_per_day'] = zone_stats['total_crimes'] / zone_stats['days_active']
    
    # Risk level
    zone_stats['risk_level'] = pd.cut(
        zone_stats['crimes_per_day'] * zone_stats['avg_severity'],
        bins=[0, 0.1, 0.3, 0.6, 1.0],
        labels=['low', 'medium', 'high', 'critical']
    )
    
    logger.info(f"Computed statistics for {len(zone_stats):,} zones")
    
    return zone_stats


def main():
    """Test the mock data processing."""
    logger.info("Testing mock data processing...")
    
    # Load mock data
    csv_path = Path("data/raw/chicago_crimes_mock.csv")
    df = load_and_clean(csv_path)
    
    # Extract features
    df_features = extract_features(df)
    
    # Compute zone statistics
    zone_stats = compute_zone_statistics(df_features)
    
    # Save processed data
    processed_dir = Path("data/processed")
    processed_dir.mkdir(exist_ok=True)
    
    df_features.to_csv(processed_dir / "chicago_crime_processed.csv", index=False)
    zone_stats.to_csv(processed_dir / "zone_statistics.csv", index=False)
    
    # Print summary
    print("\n" + "="*60)
    print("✅ MOCK DATA PROCESSING COMPLETE")
    print("="*60)
    print(f"✅ Loaded crimes:        {len(df):,} records")
    print(f"✅ Processed features:   {len(df_features):,} records")
    print(f"✅ Unique zones:         {df_features['zone_id'].nunique():,}")
    print(f"✅ Date range:           {df_features['Date'].min().strftime('%Y-%m-%d')} to {df_features['Date'].max().strftime('%Y-%m-%d')}")
    print(f"✅ Crime types:          {df_features['Primary Type'].nunique()}")
    print(f"✅ Risk level distribution:")
    for risk_level, count in zone_stats['risk_level'].value_counts().items():
        percentage = (count / len(zone_stats)) * 100
        print(f"    {risk_level:10s}: {count:4,} zones ({percentage:5.1f}%)")
    print(f"✅ Processed data saved: {processed_dir}")
    print("="*60)
    
    # Show sample data
    print("\n📊 Sample Crime Records:")
    print(df_features[['Date', 'Primary Type', 'zone_id', 'severity_score']].head(3))
    
    print("\n📊 Sample Zone Statistics:")
    print(zone_stats[['zone_id', 'total_crimes', 'crimes_per_day', 'risk_level']].head(3))


if __name__ == "__main__":
    main()
