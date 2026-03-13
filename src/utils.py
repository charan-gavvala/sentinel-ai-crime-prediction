"""Utility functions for the Real-Time Crime Prediction System."""

import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Dict, Any
from loguru import logger
import json
import pickle
from datetime import datetime, timedelta


def blur_faces(image: np.ndarray, blur_radius: int = 25) -> np.ndarray:
    """
    Apply Gaussian blur to detected faces in the image.
    
    Args:
        image: Input image as numpy array
        blur_radius: Radius for Gaussian blur
        
    Returns:
        Image with faces blurred
    """
    try:
        # Load face cascade classifier
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        if face_cascade.empty():
            logger.warning("Face cascade classifier not found. Skipping face blur.")
            return image
        
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        
        # Apply blur to each face
        for (x, y, w, h) in faces:
            # Extract face region
            face_region = image[y:y+h, x:x+w]
            
            # Apply Gaussian blur
            blurred_face = cv2.GaussianBlur(face_region, (blur_radius*2+1, blur_radius*2+1), 0)
            
            # Replace face region with blurred version
            image[y:y+h, x:x+w] = blurred_face
            
        return image
        
    except Exception as e:
        logger.error(f"Error in face blurring: {e}")
        return image


def create_directory_structure(base_path: Path, structure: Dict[str, Any]) -> None:
    """
    Create directory structure from a nested dictionary.
    
    Args:
        base_path: Base path for creating directories
        structure: Nested dictionary representing directory structure
    """
    try:
        for name, content in structure.items():
            current_path = base_path / name
            
            if isinstance(content, dict):
                current_path.mkdir(exist_ok=True)
                create_directory_structure(current_path, content)
            else:
                current_path.mkdir(parents=True, exist_ok=True)
                
    except Exception as e:
        logger.error(f"Error creating directory structure: {e}")


def save_json(data: Dict[str, Any], file_path: Path) -> bool:
    """
    Save dictionary data to JSON file.
    
    Args:
        data: Dictionary data to save
        file_path: Path to save the JSON file
        
    Returns:
        True if successful, False otherwise
    """
    try:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(file_path, 'w') as f:
            json.dump(data, f, indent=2, default=str)
            
        logger.info(f"JSON data saved to {file_path}")
        return True
        
    except Exception as e:
        logger.error(f"Error saving JSON to {file_path}: {e}")
        return False


def load_json(file_path: Path) -> Optional[Dict[str, Any]]:
    """
    Load dictionary data from JSON file.
    
    Args:
        file_path: Path to the JSON file
        
    Returns:
        Dictionary data if successful, None otherwise
    """
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
            
        logger.info(f"JSON data loaded from {file_path}")
        return data
        
    except Exception as e:
        logger.error(f"Error loading JSON from {file_path}: {e}")
        return None


def save_pickle(data: Any, file_path: Path) -> bool:
    """
    Save data to pickle file.
    
    Args:
        data: Data to save
        file_path: Path to save the pickle file
        
    Returns:
        True if successful, False otherwise
    """
    try:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(file_path, 'wb') as f:
            pickle.dump(data, f)
            
        logger.info(f"Data saved to pickle file {file_path}")
        return True
        
    except Exception as e:
        logger.error(f"Error saving pickle to {file_path}: {e}")
        return False


def load_pickle(file_path: Path) -> Optional[Any]:
    """
    Load data from pickle file.
    
    Args:
        file_path: Path to the pickle file
        
    Returns:
        Data if successful, None otherwise
    """
    try:
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
            
        logger.info(f"Data loaded from pickle file {file_path}")
        return data
        
    except Exception as e:
        logger.error(f"Error loading pickle from {file_path}: {e}")
        return None


def calculate_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Calculate the great circle distance between two points on earth.
    
    Args:
        lat1, lon1: Latitude and longitude of point 1
        lat2, lon2: Latitude and longitude of point 2
        
    Returns:
        Distance in meters
    """
    from math import radians, cos, sin, asin, sqrt
    
    # Convert decimal degrees to radians
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    
    # Haversine formula
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a))
    
    # Radius of earth in meters
    r = 6371000
    
    return c * r


def get_time_slot(timestamp: datetime, slot_duration_minutes: int = 30) -> str:
    """
    Get time slot for a given timestamp.
    
    Args:
        timestamp: Datetime object
        slot_duration_minutes: Duration of each time slot in minutes
        
    Returns:
        Time slot string (e.g., "2024-01-01_14:30")
    """
    total_minutes = timestamp.hour * 60 + timestamp.minute
    slot_start = (total_minutes // slot_duration_minutes) * slot_duration_minutes
    slot_hour = slot_start // 60
    slot_minute = slot_start % 60
    
    return timestamp.strftime(f"%Y-%m-%d_{slot_hour:02d}:{slot_minute:02d}")


def is_within_time_window(timestamp: datetime, reference: datetime, window_hours: int = 24) -> bool:
    """
    Check if timestamp is within time window from reference.
    
    Args:
        timestamp: Timestamp to check
        reference: Reference timestamp
        window_hours: Time window in hours
        
    Returns:
        True if within window, False otherwise
    """
    delta = abs(timestamp - reference)
    return delta.total_seconds() <= window_hours * 3600


def format_timestamp(timestamp: datetime) -> str:
    """
    Format timestamp for consistent string representation.
    
    Args:
        timestamp: Datetime object
        
    Returns:
        Formatted timestamp string
    """
    return timestamp.strftime("%Y-%m-%d %H:%M:%S")


def validate_coordinates(lat: float, lon: float) -> bool:
    """
    Validate latitude and longitude coordinates.
    
    Args:
        lat: Latitude
        lon: Longitude
        
    Returns:
        True if valid, False otherwise
    """
    return -90 <= lat <= 90 and -180 <= lon <= 180


def setup_logging(log_level: str = "INFO", log_file: Optional[Path] = None) -> None:
    """
    Setup logging configuration.
    
    Args:
        log_level: Logging level
        log_file: Optional log file path
    """
    try:
        logger.remove()  # Remove default handler
        
        # Add console handler
        logger.add(
            sink=lambda msg: print(msg, end=""),
            level=log_level,
            format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
        )
        
        # Add file handler if specified
        if log_file:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            logger.add(
                sink=str(log_file),
                level=log_level,
                format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
                rotation="10 MB",
                retention="7 days"
            )
            
    except Exception as e:
        logger.error(f"Error setting up logging: {e}")


class Timer:
    """Context manager for timing operations."""
    
    def __init__(self, operation_name: str = "Operation"):
        self.operation_name = operation_name
        self.start_time = None
        self.end_time = None
        
    def __enter__(self):
        self.start_time = datetime.now()
        logger.info(f"Starting {self.operation_name}")
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_time = datetime.now()
        duration = (self.end_time - self.start_time).total_seconds()
        logger.info(f"Completed {self.operation_name} in {duration:.2f} seconds")
