#!/usr/bin/env python3
"""
Main entry point for the Real-Time Crime Prediction System.

This script provides a unified interface to run different components
of the crime prediction system.
"""

import argparse
import sys
import os
from pathlib import Path
from loguru import logger
import asyncio

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.config import Config
from src.utils import setup_logging


def run_dashboard():
    """Run the Streamlit dashboard."""
    logger.info("Starting Streamlit dashboard...")
    
    import subprocess
    subprocess.run([
        "streamlit", "run", 
        "src/dashboard/streamlit_app.py",
        "--server.port", str(Config.DASHBOARD_SETTINGS["port"]),
        "--server.address", Config.DASHBOARD_SETTINGS["host"]
    ])


def run_api():
    """Run the FastAPI server."""
    logger.info("Starting FastAPI server...")
    
    from src.api.fastapi_app import main
    main()


def run_camera_pipeline():
    """Run the camera processing pipeline."""
    logger.info("Starting camera pipeline...")
    
    from src.camera import MultiCameraManager, YOLODetector, MediaPipePoseAnalyzer
    from src.pipeline import ProducerManager
    import time
    
    # Initialize components
    camera_manager = MultiCameraManager()
    detector = YOLODetector()
    pose_analyzer = MediaPipePoseAnalyzer()
    producer_manager = ProducerManager()
    
    # Load models
    if not detector.load_model():
        logger.error("Failed to load YOLO model")
        return
    
    if not pose_analyzer.initialize():
        logger.error("Failed to initialize MediaPipe")
        return
    
    if not producer_manager.initialize_all_producers():
        logger.error("Failed to initialize Kafka producers")
        return
    
    # Add simulated cameras (for demonstration)
    video_dir = Path("data/raw/videos")
    if video_dir.exists():
        camera_manager.add_simulated_camera("cam_001", video_dir)
        camera_manager.start_all_cameras()
        
        logger.info("Camera pipeline started. Press Ctrl+C to stop.")
        
        try:
            while True:
                # Process frames and send to Kafka
                frames = camera_manager.get_all_frames()
                for camera_id, frame_data in frames.items():
                    if frame_data:
                        # Object detection
                        detection_results = detector.detect_objects(
                            frame_data['frame'], 
                            camera_id, 
                            frame_data['timestamp']
                        )
                        
                        # Send detection to Kafka
                        if detection_results:
                            producer_manager.send_detection_data(detection_results)
                
                time.sleep(0.1)
                
        except KeyboardInterrupt:
            logger.info("Stopping camera pipeline...")
            camera_manager.stop_all_cameras()
            producer_manager.close_all()


def run_spark_processing():
    """Run PySpark streaming processing."""
    logger.info("Starting PySpark streaming processing...")
    
    from src.pipeline import StreamManager
    
    stream_manager = StreamManager()
    
    if not stream_manager.initialize_all_processors():
        logger.error("Failed to initialize stream processors")
        return
    
    try:
        stream_manager.start_all_streams()
    except KeyboardInterrupt:
        logger.info("Stopping Spark processing...")
        stream_manager.stop_all_streams()


def run_model_training():
    """Run model training."""
    logger.info("Starting model training...")
    
    from src.models import CrimeGAT, CrimeTGN, BaselineComparator
    from src.graph import HTCGGraphManager
    import torch
    
    # Initialize graph manager for data
    graph_manager = HTCGGraphManager()
    if not graph_manager.initialize():
        logger.error("Failed to initialize graph manager")
        return
    
    # Create models
    input_dim = 128  # Adjust based on your feature dimension
    gat_model = CrimeGAT(input_dim=input_dim)
    tgn_model = CrimeTGN(
        node_dim=input_dim, 
        edge_dim=64, 
        time_dim=32
    )
    
    logger.info("Models created. Training would require data loaders...")
    logger.info("GAT model:", gat_model)
    logger.info("TGN model:", tgn_model)


def run_system_test():
    """Run system integration test."""
    logger.info("Starting system integration test...")
    
    from src.graph import HTCGGraphManager
    from src.models import CrimeGAT, GATPredictor
    
    # Test graph manager
    graph_manager = HTCGGraphManager()
    if graph_manager.initialize():
        logger.info("✅ Graph manager initialized successfully")
        
        # Test adding a crime event
        test_event = {
            'crime_type': 'theft',
            'severity': 'medium',
            'description': 'Test theft event',
            'confidence': 0.85,
            'camera_id': 'test_cam_001',
            'person_count': 2,
            'high_risk_objects': ['knife'],
            'location': {
                'latitude': 41.8781,
                'longitude': -87.6298,
                'address': 'Test Address'
            }
        }
        
        event_id = graph_manager.add_crime_event(test_event)
        if event_id:
            logger.info(f"✅ Test crime event added: {event_id}")
        
        # Test prediction
        location = {'latitude': 41.8781, 'longitude': -87.6298}
        prediction = graph_manager.get_crime_prediction(location)
        if prediction:
            logger.info(f"✅ Prediction generated: {prediction.get('risk_level', 'unknown')}")
        
        # Get statistics
        stats = graph_manager.get_graph_statistics()
        logger.info(f"✅ Graph statistics: {stats}")
        
        graph_manager.close()
    else:
        logger.error("❌ Failed to initialize graph manager")


def setup_project():
    """Setup project directories and initial configuration."""
    logger.info("Setting up project...")
    
    # Create data directories
    data_dirs = [
        "data/raw/videos",
        "data/raw/chicago_crime",
        "data/processed/features",
        "data/processed/models",
        "notebooks/experiments",
        "logs"
    ]
    
    for dir_path in data_dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        logger.info(f"✅ Created directory: {dir_path}")
    
    # Create sample configuration files
    config_files = [
        ("data/raw/.gitkeep", "# Keep this directory\n"),
        ("data/processed/.gitkeep", "# Keep this directory\n"),
        ("notebooks/.gitkeep", "# Keep this directory\n"),
        ("logs/.gitkeep", "# Keep this directory\n")
    ]
    
    for file_path, content in config_files:
        Path(file_path).write_text(content)
        logger.info(f"✅ Created file: {file_path}")
    
    logger.info("✅ Project setup completed")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Real-Time Crime Prediction System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py dashboard                    # Run Streamlit dashboard
  python main.py api                          # Run FastAPI server
  python main.py camera                       # Run camera pipeline
  python main.py spark                        # Run Spark processing
  python main.py train                        # Run model training
  python main.py test                         # Run system test
  python main.py setup                        # Setup project
        """
    )
    
    parser.add_argument(
        "command",
        choices=["dashboard", "api", "camera", "spark", "train", "test", "setup"],
        help="Command to run"
    )
    
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level"
    )
    
    parser.add_argument(
        "--config",
        type=str,
        help="Path to configuration file"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.log_level, Path("logs"))
    
    logger.info(f"🚀 Starting Real-Time Crime Prediction System")
    logger.info(f"Command: {args.command}")
    logger.info(f"Device: {Config.get_device()}")
    
    try:
        if args.command == "dashboard":
            run_dashboard()
        elif args.command == "api":
            run_api()
        elif args.command == "camera":
            run_camera_pipeline()
        elif args.command == "spark":
            run_spark_processing()
        elif args.command == "train":
            run_model_training()
        elif args.command == "test":
            run_system_test()
        elif args.command == "setup":
            setup_project()
        else:
            parser.print_help()
            
    except KeyboardInterrupt:
        logger.info("👋 System stopped by user")
    except Exception as e:
        logger.error(f"❌ System error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
