#!/usr/bin/env python3
"""
Mock data generation for testing the Real-Time Crime Prediction System.
Generates realistic fake data matching real dataset schemas.
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path
from datetime import datetime, timedelta
import random
from typing import List, Dict
from PIL import Image, ImageDraw
import cv2
from loguru import logger


def generate_mock_crimes(n_records: int = 10000) -> pd.DataFrame:
    """
    Generate realistic fake crime records for Chicago area.
    
    Args:
        n_records: Number of crime records to generate
        
    Returns:
        DataFrame with mock crime data matching Chicago Crime CSV schema
    """
    logger.info(f"Generating {n_records} mock crime records...")
    
    # Chicago bounds
    lat_min, lat_max = 41.64, 42.02
    lon_min, lon_max = -87.94, -87.52
    
    # Crime types with realistic weights
    crime_types = [
        'THEFT', 'BATTERY', 'ASSAULT', 'BURGLARY', 'ROBBERY',
        'NARCOTICS', 'CRIMINAL DAMAGE', 'DECEPTIVE PRACTICE',
        'HOMICIDE', 'WEAPONS VIOLATION'
    ]
    
    # Crime type weights (based on Chicago crime statistics)
    crime_weights = [0.25, 0.20, 0.15, 0.10, 0.08, 0.07, 0.05, 0.04, 0.03, 0.03]
    
    # Description templates for each crime type
    descriptions = {
        'THEFT': ['RETAIL THEFT', 'POCKET-PICKING', 'PURSE SNATCHING', 'THEFT FROM BUILDING'],
        'BATTERY': ['DOMESTIC BATTERY', 'AGGRAVATED BATTERY', 'BATTERY - SIMPLE'],
        'ASSAULT': ['AGGRAVATED ASSAULT', 'SIMPLE ASSAULT', 'ASSAULT WITH DEADLY WEAPON'],
        'BURGLARY': ['RESIDENTIAL BURGLARY', 'COMMERCIAL BURGLARY', 'BURGLARY - FORCIBLE ENTRY'],
        'ROBBERY': ['ARMED ROBBERY', 'STRONG ARM ROBBERY', 'HIGHWAY ROBBERY'],
        'NARCOTICS': ['POSSESSION OF CANNABIS', 'HEROIN POSSESSION', 'COCAINE POSSESSION'],
        'CRIMINAL DAMAGE': ['CRIMINAL DAMAGE TO PROPERTY', 'CRIMINAL DAMAGE TO VEHICLE'],
        'DECEPTIVE PRACTICE': ['FRAUD', 'CREDIT CARD FRAUD', 'IDENTITY THEFT'],
        'HOMICIDE': ['FIRST DEGREE MURDER', 'SECOND DEGREE MURDER', 'MANSLAUGHTER'],
        'WEAPONS VIOLATION': ['UNLAWFUL USE OF WEAPON', 'POSSESSION OF FIREARM']
    }
    
    # Generate data
    np.random.seed(42)
    random.seed(42)
    
    data = []
    start_date = datetime(2020, 1, 1)
    end_date = datetime(2023, 12, 31)
    
    for i in range(n_records):
        # Random timestamp with realistic hour distribution
        random_days = np.random.randint(0, (end_date - start_date).days)
        base_date = start_date + timedelta(days=random_days)
        
        # Weighted hour distribution (more crimes 9pm-2am)
        hour_weights = [0.5, 0.4, 0.3, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1,
                       1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 1.8, 1.6, 1.4]
        hour = np.random.choice(24, p=np.array(hour_weights)/sum(hour_weights))
        
        timestamp = base_date.replace(hour=hour, minute=np.random.randint(0, 60))
        
        # Random crime type
        crime_type = np.random.choice(crime_types, p=crime_weights)
        description = random.choice(descriptions[crime_type])
        
        # Random location within Chicago bounds
        lat = np.random.uniform(lat_min, lat_max)
        lon = np.random.uniform(lon_min, lon_max)
        
        # Random administrative data
        beat = np.random.randint(100, 3000)
        district = np.random.randint(1, 25)
        ward = np.random.randint(1, 50)
        
        # Random boolean fields
        arrest = np.random.choice([True, False], p=[0.2, 0.8])
        domestic = np.random.choice([True, False], p=[0.1, 0.9])
        
        data.append({
            'ID': i + 1,
            'Date': timestamp.strftime('%m/%d/%Y %I:%M:%S %p'),
            'Primary Type': crime_type,
            'Description': description,
            'Latitude': lat,
            'Longitude': lon,
            'Arrest': arrest,
            'Domestic': domestic,
            'Beat': beat,
            'District': district,
            'Ward': ward,
            'Year': timestamp.year
        })
    
    df = pd.DataFrame(data)
    logger.info(f"Generated {len(df)} mock crime records")
    return df


def generate_mock_camera_events(n_events: int = 200) -> List[Dict]:
    """
    Generate fake camera events simulating UCF-Crime video feed.
    
    Args:
        n_events: Number of camera events to generate
        
    Returns:
        List of camera event dictionaries
    """
    logger.info(f"Generating {n_events} mock camera events...")
    
    # Chicago bounds
    lat_min, lat_max = 41.64, 42.02
    lon_min, lon_max = -87.94, -87.52
    
    # Behavior types
    behaviors = ['loitering', 'running', 'crouching', 'normal']
    
    # Generate events
    np.random.seed(42)
    random.seed(42)
    
    events = []
    now = datetime.now()
    
    for i in range(n_events):
        # Random timestamp within last 24 hours
        hours_ago = np.random.uniform(0, 24)
        timestamp = now - timedelta(hours=hours_ago)
        
        # Random camera ID
        camera_id = f"CAM_{np.random.randint(1, 11):03d}"
        
        # Random location
        lat = np.random.uniform(lat_min, lat_max)
        lon = np.random.uniform(lon_min, lon_max)
        
        # Random metrics
        behavior_score = np.random.uniform(0.1, 0.95)
        crowd_density = np.random.uniform(0.0, 1.0)
        person_count = int(crowd_density * 20)  # Max 20 people
        
        # Random behavior
        detected_behavior = random.choice(behaviors)
        
        # Suspicious activity threshold
        has_suspicious_activity = behavior_score > 0.6
        
        event = {
            'event_id': f'event_{i:06d}',
            'camera_id': camera_id,
            'timestamp': timestamp.isoformat(),
            'latitude': lat,
            'longitude': lon,
            'person_count': person_count,
            'behavior_score': behavior_score,
            'crowd_density': crowd_density,
            'detected_behavior': detected_behavior,
            'has_suspicious_activity': has_suspicious_activity,
            'frame_id': f'frame_{np.random.randint(1, 1000):06d}'
        }
        
        events.append(event)
    
    logger.info(f"Generated {len(events)} mock camera events")
    return events


def generate_mock_weather(n_records: int = 500) -> pd.DataFrame:
    """
    Generate hourly weather data for Chicago over last 30 days.
    
    Args:
        n_records: Number of weather records to generate
        
    Returns:
        DataFrame with mock weather data
    """
    logger.info(f"Generating {n_records} mock weather records...")
    
    # Weather conditions
    conditions = ['Clear', 'Cloudy', 'Rain', 'Snow', 'Fog']
    condition_weights = [0.4, 0.3, 0.15, 0.1, 0.05]  # Chicago weather distribution
    
    # Generate data
    np.random.seed(42)
    random.seed(42)
    
    data = []
    now = datetime.now()
    
    for i in range(n_records):
        # Random timestamp within last 30 days
        hours_ago = np.random.uniform(0, 30 * 24)
        timestamp = now - timedelta(hours=hours_ago)
        
        # Random weather metrics with seasonal variation
        month = timestamp.month
        if month in [12, 1, 2]:  # Winter
            temp_base = -5
            temp_range = 15
            snow_prob = 0.3
        elif month in [3, 4, 5]:  # Spring
            temp_base = 10
            temp_range = 20
            snow_prob = 0.05
        elif month in [6, 7, 8]:  # Summer
            temp_base = 25
            temp_range = 15
            snow_prob = 0
        else:  # Fall
            temp_base = 15
            temp_range = 20
            snow_prob = 0.1
        
        temperature = np.random.uniform(temp_base, temp_base + temp_range)
        humidity = np.random.uniform(30, 90)
        wind_speed = np.random.uniform(0, 40)
        
        # Adjust condition probabilities based on season
        season_weights = condition_weights.copy()
        if month in [12, 1, 2]:
            season_weights[3] = snow_prob  # Snow probability
            season_weights = [w/sum(season_weights) for w in season_weights]
        
        condition = np.random.choice(conditions, p=season_weights)
        
        data.append({
            'timestamp': timestamp.isoformat(),
            'temperature_c': round(temperature, 1),
            'humidity_pct': round(humidity, 1),
            'wind_speed_kmh': round(wind_speed, 1),
            'condition': condition
        })
    
    df = pd.DataFrame(data)
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    logger.info(f"Generated {len(df)} mock weather records")
    return df


def generate_mock_video_frames(n_frames: int = 100) -> None:
    """
    Generate fake video frames simulating UCF-Crime dataset.
    
    Args:
        n_frames: Number of frames to generate
    """
    logger.info(f"Generating {n_frames} mock video frames...")
    
    np.random.seed(42)
    
    # Create output directory
    frames_dir = Path("data/raw/mock_frames")
    frames_dir.mkdir(parents=True, exist_ok=True)
    
    frame_size = (640, 480)
    
    for i in range(n_frames):
        # Create black frame
        frame = np.zeros((frame_size[1], frame_size[0], 3), dtype=np.uint8)
        
        # Add random white rectangles to simulate people
        num_people = np.random.randint(0, 5)
        
        for _ in range(num_people):
            # Random person size and position
            person_width = np.random.randint(10, 30)
            person_height = np.random.randint(20, 50)
            x = np.random.randint(0, frame_size[0] - person_width)
            y = np.random.randint(0, frame_size[1] - person_height)
            
            # Draw white rectangle for person
            frame[y:y+person_height, x:x+person_width] = 255
        
        # Add some noise for realism
        noise = np.random.randint(0, 50, frame.shape, dtype=np.uint8)
        frame = np.clip(frame.astype(int) + noise - 25, 0, 255).astype(np.uint8)
        
        # Save frame
        frame_filename = frames_dir / f"frame_{i+1:04d}.jpg"
        cv2.imwrite(str(frame_filename), frame)
    
    logger.info(f"Generated {n_frames} mock video frames in {frames_dir}")


def main():
    """Main function to generate all mock data."""
    logger.info("Starting mock data generation...")
    
    # Create directories
    data_dir = Path("data/raw")
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate mock crimes
    crimes_df = generate_mock_crimes(n_records=10000)
    crimes_path = data_dir / "chicago_crimes_mock.csv"
    crimes_df.to_csv(crimes_path, index=False)
    
    # Generate mock camera events
    camera_events = generate_mock_camera_events(n_events=200)
    camera_path = data_dir / "mock_camera_events.json"
    with open(camera_path, 'w') as f:
        json.dump(camera_events, f, indent=2)
    
    # Generate mock weather
    weather_df = generate_mock_weather(n_records=500)
    weather_path = data_dir / "mock_weather.csv"
    weather_df.to_csv(weather_path, index=False)
    
    # Generate mock video frames
    generate_mock_video_frames(n_frames=100)
    
    # Print summary
    print("\n" + "="*60)
    print("✅ MOCK DATA GENERATION COMPLETE")
    print("="*60)
    print(f"✅ Mock crimes:         {crimes_path}")
    print(f"✅ Mock camera events:  {camera_path}")
    print(f"✅ Mock weather:        {weather_path}")
    print(f"✅ Mock video frames:   data/raw/mock_frames/ (100 frames)")
    print("\nYou can now run the full pipeline without any real datasets.")
    print("When ready for real data, run: scripts/download_datasets.py")
    print("="*60)


if __name__ == "__main__":
    main()
