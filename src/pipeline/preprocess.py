"""Hyderabad Crime Dataset preprocessing pipeline."""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, Tuple
from datetime import datetime
from loguru import logger
from tqdm import tqdm

from ..graph.htcg_builder import GraphBuilder
from ..utils import Timer, setup_logging


def load_and_clean(csv_path: Path) -> pd.DataFrame:
    """
    Load and clean Hyderabad Crime CSV dataset.
    
    Args:
        csv_path: Path to Hyderabad crime CSV
        
    Returns:
        Cleaned DataFrame
    """
    logger.info(f"Loading Hyderabad crime data from {csv_path}")
    
    # Load CSV with dtype optimization
    dtypes = {
        'incident_id': 'str',
        'accused_count': 'int8',
        'arrested': 'bool',
        'weapon_used': 'bool',
        'vehicle_involved': 'bool',
        'severity': 'float32',
        'is_festival_day': 'bool'
    }
    
    try:
        df = pd.read_csv(csv_path, dtype=dtypes, low_memory=False)
        logger.info(f"Loaded {len(df):,} records with {len(df.columns)} columns")
        
        # Drop rows with missing latitude or longitude
        initial_count = len(df)
        df = df.dropna(subset=['latitude', 'longitude'])
        logger.info(f"Dropped {initial_count - len(df):,} rows with missing coordinates")
        
        # Drop duplicate incident_id rows
        initial_count = len(df)
        df = df.drop_duplicates(subset=['incident_id'])
        logger.info(f"Dropped {initial_count - len(df):,} duplicate rows")
        
        # Parse 'date_time' column to datetime
        df['date_time'] = pd.to_datetime(df['date_time'])
        logger.info("Parsed date_time column to datetime")
        
        # Basic validation
        logger.info(f"Date range: {df['date_time'].min()} to {df['date_time'].max()}")
        logger.info(f"Unique locations: {df[['latitude', 'longitude']].drop_duplicates().shape[0]:,}")
        
        return df
        
    except Exception as e:
        logger.error(f"Error loading/cleaning data: {e}")
        raise


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract temporal and spatial features from cleaned data.
    
    Args:
        df: Cleaned DataFrame
        
    Returns:
        DataFrame with extracted features
    """
    logger.info("Extracting features...")
    
    df = df.copy()
    
    # Temporal features
    df['hour_of_day'] = df['date_time'].dt.hour  # 0-23
    df['day_of_week'] = df['date_time'].dt.dayofweek  # 0=Monday, 6=Sunday
    df['month'] = df['date_time'].dt.month  # 1-12
    df['is_weekend'] = df['day_of_week'] >= 5  # Saturday, Sunday
    df['is_night'] = (df['hour_of_day'] < 6) | (df['hour_of_day'] >= 20)  # Night hours
    
    # Spatial features - create zone_id by area name + coordinates
    df['zone_id'] = df['area_name'] + '_' + df['latitude'].round(3).astype(str)
    
    # Severity scoring (India-specific)
    severity_map = {
        # Violent crimes
        'MURDER': 1.0,
        'ROBBERY': 0.9,
        'CHAIN SNATCHING': 0.8,
        'ASSAULT': 0.7,
        'MOBILE SNATCHING': 0.6,
        
        # Property crimes
        'VEHICLE THEFT': 0.6,
        'THEFT': 0.5,
        'BURGLARY': 0.6,
        'HOUSE BREAKING': 0.7,
        
        # Other crimes
        'CYBERCRIME': 0.4,
        'FRAUD': 0.3,
        'DRUG OFFENSE': 0.5,
        'HARASSMENT': 0.4,
        'DRUNK DRIVING': 0.3,
        'EVE TEASING': 0.4,
        'KIDNAPPING': 0.9,
        
        # Default
        'OTHER': 0.3
    }
    
    df['severity_score'] = df['crime_type'].map(severity_map).fillna(0.3)
    
    # Crime categorization (India-specific categories)
    crime_category_map = {
        # Violent crimes
        'MURDER': 'Homicide',
        'ROBBERY': 'Robbery',
        'ASSAULT': 'Assault',
        'CHAIN SNATCHING': 'Theft',
        'MOBILE SNATCHING': 'Theft',
        'KIDNAPPING': 'Kidnapping',
        
        # Property crimes
        'VEHICLE THEFT': 'Vehicle Theft',
        'THEFT': 'Theft',
        'HOUSE BREAKING': 'Burglary',
        
        # Drug crimes
        'DRUG OFFENSE': 'Drug Offense',
        
        # Public order
        'CYBERCRIME': 'Cyber Crime',
        'FRAUD': 'Economic Offense',
        'HARASSMENT': 'Public Order',
        'DRUNK DRIVING': 'Regulatory',
        'EVE TEASING': 'Public Order',
        
        # Other
        'OTHER': 'Other'
    }
    
    df['crime_category'] = df['crime_type'].map(crime_category_map).fillna('Other')
    
    # Log feature statistics
    logger.info(f"Extracted features:")
    logger.info(f"  - Zones: {df['zone_id'].nunique():,}")
    logger.info(f"  - Crime categories: {df['crime_category'].nunique()}")
    logger.info(f"  - Hour distribution: {df['hour_of_day'].value_counts().sort_index().head()}")
    logger.info(f"  - Severity distribution: {df['severity_score'].describe()}")
    
    return df


def compute_zone_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute zone-level statistics.
    
    Args:
        df: DataFrame with extracted features
        
    Returns:
        Zone-level summary DataFrame
    """
    logger.info("Computing zone statistics...")
    
    # Group by zone_id
    zone_stats = df.groupby('zone_id').agg({
        'ID': 'count',  # Total crimes
        'Date': ['min', 'max'],  # Time range
        'Latitude': 'mean',  # Center coordinates
        'Longitude': 'mean',
        'severity_score': 'mean',  # Average severity
        'Arrest': 'mean',  # Arrest rate
        'Primary Type': lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'Unknown',  # Most common
        'hour_of_day': lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 12  # Peak hour
    }).reset_index()
    
    # Flatten column names
    zone_stats.columns = [
        'zone_id',
        'total_crimes',
        'first_crime',
        'last_crime',
        'center_latitude',
        'center_longitude',
        'avg_severity',
        'arrest_rate',
        'most_common_crime',
        'peak_hour'
    ]
    
    # Compute crimes per day
    zone_stats['days_active'] = (zone_stats['last_crime'] - zone_stats['first_crime']).dt.days + 1
    zone_stats['crimes_per_day'] = zone_stats['total_crimes'] / zone_stats['days_active']
    
    # Compute risk level based on crime density and severity
    zone_stats['risk_level'] = pd.cut(
        zone_stats['crimes_per_day'] * zone_stats['avg_severity'],
        bins=[0, 0.1, 0.3, 0.6, 1.0],
        labels=['low', 'medium', 'high', 'critical']
    )
    
    logger.info(f"Computed statistics for {len(zone_stats):,} zones")
    logger.info(f"Risk level distribution: {zone_stats['risk_level'].value_counts()}")
    
    return zone_stats


def create_hourly_sequences(df: pd.DataFrame, zone_id: str) -> np.ndarray:
    """
    Create 24-hour crime count sequence for a zone.
    
    Args:
        df: Full DataFrame
        zone_id: Zone identifier
        
    Returns:
        24-length array of average crimes per hour
    """
    zone_data = df[df['zone_id'] == zone_id].copy()
    
    if zone_data.empty:
        return np.zeros(24)
    
    # Extract hour
    zone_data['hour'] = zone_data['Date'].dt.hour
    
    # Count crimes per hour
    hourly_counts = zone_data.groupby('hour').size()
    
    # Create complete 24-hour sequence
    sequence = np.zeros(24)
    for hour in range(24):
        if hour in hourly_counts:
            sequence[hour] = hourly_counts[hour]
    
    return sequence


def populate_neo4j_from_csv(csv_path: Path, graph_builder: GraphBuilder, batch_size: int = 1000) -> None:
    """
    Populate Neo4j database from CSV data.
    
    Args:
        csv_path: Path to Hyderabad crime CSV
        graph_builder: GraphBuilder instance
        batch_size: Batch size for insertion
    """
    logger.info(f"Populating Neo4j from {csv_path}")
    
    with Timer("Neo4j Population"):
        # Load and clean data
        df = load_and_clean(csv_path)
        
        # Extract features
        df = extract_features(df)
        
        logger.info(f"Processing {len(df):,} crime records")
        
        # Process in batches
        total_batches = (len(df) // batch_size) + 1
        
        for batch_idx in tqdm(range(total_batches), desc="Processing batches"):
            start_idx = batch_idx * batch_size
            end_idx = min((batch_idx + 1) * batch_size, len(df))
            batch_df = df.iloc[start_idx:end_idx]
            
            # Insert batch into Neo4j
            for _, row in batch_df.iterrows():
                event_data = {
                    'event_id': f"hyd_{row['incident_id']}",
                    'crime_type': row['crime_type'],
                    'severity': row['risk_level'] if 'risk_level' in row else 'medium',
                    'timestamp': row['date_time'].isoformat(),
                    'latitude': row['latitude'],
                    'longitude': row['longitude'],
                    'arrest': row['arrested'],
                    'area': row['area_name'],
                    'police_station': row['police_station'],
                    'police_zone': row['police_zone'],
                    'severity_score': row['severity']
                }
                
                try:
                    graph_builder.add_crime_event(event_data)
                except Exception as e:
                    logger.warning(f"Failed to add event {row['incident_id']}: {e}")
        
        logger.info("Creating temporal and spatial edges...")
        
        # Create temporal edges
        temporal_edges = graph_builder.add_temporal_edges(time_window_hours=1)
        logger.info(f"Created {temporal_edges:,} temporal edges")
        
        # Create spatial edges
        spatial_edges = graph_builder.add_spatial_edges(radius_meters=500)
        logger.info(f"Created {spatial_edges:,} spatial edges")
        
        logger.info("Neo4j population completed")


if __name__ == "__main__":
    """Test the preprocessing pipeline."""
    setup_logging("INFO")
    
    # Test with sample data
    csv_path = Path("data/raw/hyderabad_crimes_mock.csv")
    
    if not csv_path.exists():
        logger.warning(f"Hyderabad crime data not found at {csv_path}")
        logger.info("Run: python scripts/generate_hyderabad_mock.py")
    else:
        try:
            # Load and clean
            df_clean = load_and_clean(csv_path)
            
            # Extract features
            df_features = extract_features(df_clean)
            
            # Compute zone statistics
            zone_stats = compute_zone_statistics(df_features)
            
            # Save processed data
            processed_dir = Path("data/processed")
            processed_dir.mkdir(exist_ok=True)
            
            df_features.to_csv(processed_dir / "hyderabad_crime_processed.csv", index=False)
            zone_stats.to_csv(processed_dir / "zone_statistics.csv", index=False)
            
            logger.info(f"Saved processed data to {processed_dir}")
            
            # Test hourly sequence creation
            sample_zone = zone_stats['zone_id'].iloc[0]
            sequence = create_hourly_sequences(df_features, sample_zone)
            logger.info(f"Sample zone {sample_zone}: sequence shape {sequence.shape}")
            
            # Test Neo4j population (optional)
            populate_neo4j = input("Populate Neo4j? (y/n): ").lower() == 'y'
            if populate_neo4j:
                graph = GraphBuilder()
                graph.create_schema()
                populate_neo4j_from_csv(csv_path, graph)
                graph.close()
            
        except Exception as e:
            logger.error(f"Error in preprocessing pipeline: {e}")
            raise
