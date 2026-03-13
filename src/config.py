"""Configuration settings for the Real-Time Crime Prediction System."""

from pathlib import Path
from typing import Dict, Any
import torch


class Config:
    """Configuration class with all system settings."""
    
    # Project paths
    PROJECT_ROOT = Path(__file__).parent.parent
    DATA_DIR = PROJECT_ROOT / "data"
    RAW_DATA_DIR = DATA_DIR / "raw"
    PROCESSED_DATA_DIR = DATA_DIR / "processed"
    NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
    
    # Database connections
    KAFKA_BOOTSTRAP_SERVERS = "localhost:9092"
    NEO4J_URI = "bolt://localhost:7687"
    NEO4J_AUTH = ("neo4j", "crimepred2024")
    POSTGRES_URI = "postgresql://crimeuser:crimepass2024@localhost:5432/crime_prediction"
    
    # Kafka topics
    KAFKA_TOPICS = {
        "camera_frames": "camera-frames",
        "weather_data": "weather-data",
        "crime_events": "crime-events",
        "processed_events": "processed-events"
    }
    
    # PyTorch device (Apple Silicon MPS support)
    DEVICE = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    
    # Computer Vision settings
    CAMERA_SETTINGS = {
        "frame_rate": 30,
        "resolution": (1920, 1080),
        "face_blur_radius": 25,
        "detection_confidence": 0.5,
        "pose_confidence": 0.5
    }
    
    # YOLOv8 model
    YOLO_MODEL_PATH = "yolov8n.pt"  # Will be downloaded automatically
    
    # Graph settings
    GRAPH_SETTINGS = {
        "node_types": ["CrimeEvent", "Location", "TimeSlot", "Camera", "WeatherState", "CrimeHotspot"],
        "edge_types": ["OCCURRED_AT", "TEMPORALLY_CLOSE", "SPATIALLY_CLOSE", "OBSERVED_BY", 
                      "WEATHER_INFLUENCED", "HOTSPOT_CONTAINS", "CAMERA_COVERS", "TIME_PERIOD"],
        "temporal_window_hours": 24,
        "spatial_radius_meters": 500
    }
    
    # ML Model settings
    MODEL_SETTINGS = {
        "gat_hidden_dim": 128,
        "gat_num_heads": 8,
        "gat_num_layers": 3,
        "tgn_hidden_dim": 256,
        "tgn_num_heads": 4,
        "lstm_hidden_dim": 128,
        "lstm_num_layers": 2,
        "batch_size": 32,
        "learning_rate": 0.001,
        "epochs": 100
    }
    
    # API settings
    API_SETTINGS = {
        "host": "0.0.0.0",
        "port": 8000,
        "debug": False
    }
    
    # Dashboard settings
    DASHBOARD_SETTINGS = {
        "host": "localhost",
        "port": 8501,
        "map_center": [41.8781, -87.6298],  # Chicago coordinates
        "map_zoom": 12
    }
    
    @classmethod
    def get_device(cls) -> torch.device:
        """Get the appropriate PyTorch device."""
        return cls.DEVICE
    
    @classmethod
    def get_kafka_config(cls) -> Dict[str, Any]:
        """Get Kafka configuration."""
        return {
            "bootstrap_servers": cls.KAFKA_BOOTSTRAP_SERVERS,
            "auto_offset_reset": "latest",
            "enable_auto_commit": True,
            "value_serializer": lambda x: x.encode('utf-8') if isinstance(x, str) else x,
            "key_serializer": lambda x: x.encode('utf-8') if isinstance(x, str) else x
        }
