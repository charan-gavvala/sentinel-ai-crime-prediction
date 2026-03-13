"""Frame capture module for processing video feeds from CCTV cameras."""

import cv2
import numpy as np
from pathlib import Path
from typing import Generator, Optional, Tuple, Dict, Any
from loguru import logger
from datetime import datetime
import threading
import queue
import time

from ..config import Config
from ..utils import blur_faces, Timer, format_timestamp


class FrameCapture:
    """Handles video frame capture from various sources."""
    
    def __init__(self, source: str, camera_id: str):
        """
        Initialize frame capture.
        
        Args:
            source: Video source (file path, camera index, or RTSP stream)
            camera_id: Unique identifier for the camera
        """
        self.source = source
        self.camera_id = camera_id
        self.cap = None
        self.is_running = False
        self.frame_queue = queue.Queue(maxsize=30)
        self.capture_thread = None
        
    def initialize(self) -> bool:
        """
        Initialize video capture.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            if self.source.isdigit():
                # Camera index
                self.cap = cv2.VideoCapture(int(self.source))
            elif self.source.startswith(('rtsp://', 'http://', 'https://')):
                # RTSP stream or URL
                self.cap = cv2.VideoCapture(self.source)
            else:
                # Video file
                self.cap = cv2.VideoCapture(self.source)
            
            if not self.cap.isOpened():
                logger.error(f"Failed to open video source: {self.source}")
                return False
            
            # Set camera properties
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, Config.CAMERA_SETTINGS["resolution"][0])
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.CAMERA_SETTINGS["resolution"][1])
            self.cap.set(cv2.CAP_PROP_FPS, Config.CAMERA_SETTINGS["frame_rate"])
            
            logger.info(f"Camera {self.camera_id} initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error initializing camera {self.camera_id}: {e}")
            return False
    
    def start_capture(self) -> None:
        """Start frame capture in a separate thread."""
        if self.is_running:
            logger.warning(f"Camera {self.camera_id} is already running")
            return
            
        self.is_running = True
        self.capture_thread = threading.Thread(target=self._capture_frames)
        self.capture_thread.daemon = True
        self.capture_thread.start()
        logger.info(f"Started frame capture for camera {self.camera_id}")
    
    def stop_capture(self) -> None:
        """Stop frame capture."""
        self.is_running = False
        if self.capture_thread:
            self.capture_thread.join(timeout=5)
        
        if self.cap:
            self.cap.release()
            
        logger.info(f"Stopped frame capture for camera {self.camera_id}")
    
    def _capture_frames(self) -> None:
        """Capture frames continuously in a separate thread."""
        while self.is_running:
            try:
                ret, frame = self.cap.read()
                if not ret:
                    logger.warning(f"Failed to read frame from camera {self.camera_id}")
                    time.sleep(0.1)
                    continue
                
                # Apply face blur for privacy
                frame = blur_faces(frame, Config.CAMERA_SETTINGS["face_blur_radius"])
                
                # Create frame metadata
                frame_data = {
                    "frame": frame,
                    "timestamp": datetime.now(),
                    "camera_id": self.camera_id,
                    "frame_number": int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
                }
                
                # Add to queue (non-blocking)
                try:
                    self.frame_queue.put(frame_data, timeout=0.1)
                except queue.Full:
                    # Drop oldest frame if queue is full
                    try:
                        self.frame_queue.get_nowait()
                        self.frame_queue.put(frame_data, timeout=0.1)
                    except (queue.Empty, queue.Full):
                        pass
                        
            except Exception as e:
                logger.error(f"Error capturing frame from camera {self.camera_id}: {e}")
                time.sleep(0.1)
    
    def get_frame(self) -> Optional[Dict[str, Any]]:
        """
        Get the latest frame from the queue.
        
        Returns:
            Frame data dictionary or None if no frame available
        """
        try:
            return self.frame_queue.get_nowait()
        except queue.Empty:
            return None
    
    def get_frames_generator(self) -> Generator[Dict[str, Any], None, None]:
        """
        Generator that yields frames continuously.
        
        Yields:
            Frame data dictionaries
        """
        while self.is_running:
            frame_data = self.get_frame()
            if frame_data:
                yield frame_data
            else:
                time.sleep(0.01)  # Small delay to prevent busy waiting


class VideoSimulator:
    """Simulates video feeds for testing using UCF-Crime dataset."""
    
    def __init__(self, video_dir: Path):
        """
        Initialize video simulator.
        
        Args:
            video_dir: Directory containing video files
        """
        self.video_dir = Path(video_dir)
        self.current_video_index = 0
        self.video_files = self._get_video_files()
        
    def _get_video_files(self) -> list:
        """Get list of video files in directory."""
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv']
        video_files = []
        
        if self.video_dir.exists():
            for ext in video_extensions:
                video_files.extend(self.video_dir.glob(f"*{ext}"))
        
        return sorted(video_files)
    
    def simulate_camera_feed(self, camera_id: str) -> Generator[Dict[str, Any], None, None]:
        """
        Simulate camera feed by cycling through video files.
        
        Args:
            camera_id: Camera identifier
            
        Yields:
            Frame data dictionaries
        """
        if not self.video_files:
            logger.error(f"No video files found in {self.video_dir}")
            return
        
        while True:
            video_file = self.video_files[self.current_video_index]
            logger.info(f"Simulating camera {camera_id} with video: {video_file}")
            
            try:
                cap = cv2.VideoCapture(str(video_file))
                if not cap.isOpened():
                    logger.error(f"Failed to open video file: {video_file}")
                    continue
                
                frame_count = 0
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    # Apply face blur
                    frame = blur_faces(frame, Config.CAMERA_SETTINGS["face_blur_radius"])
                    
                    # Create frame data
                    frame_data = {
                        "frame": frame,
                        "timestamp": datetime.now(),
                        "camera_id": camera_id,
                        "frame_number": frame_count,
                        "source_file": str(video_file)
                    }
                    
                    yield frame_data
                    frame_count += 1
                    
                    # Control playback speed
                    time.sleep(1.0 / Config.CAMERA_SETTINGS["frame_rate"])
                
                cap.release()
                
            except Exception as e:
                logger.error(f"Error simulating camera feed: {e}")
            
            # Move to next video
            self.current_video_index = (self.current_video_index + 1) % len(self.video_files)
            time.sleep(2)  # Brief pause between videos


class MultiCameraManager:
    """Manages multiple camera feeds."""
    
    def __init__(self):
        self.cameras = {}
        self.simulators = {}
        
    def add_camera(self, camera_id: str, source: str) -> bool:
        """
        Add a new camera.
        
        Args:
            camera_id: Unique camera identifier
            source: Video source
            
        Returns:
            True if successful, False otherwise
        """
        try:
            camera = FrameCapture(source, camera_id)
            if camera.initialize():
                self.cameras[camera_id] = camera
                logger.info(f"Added camera {camera_id}")
                return True
            else:
                logger.error(f"Failed to initialize camera {camera_id}")
                return False
                
        except Exception as e:
            logger.error(f"Error adding camera {camera_id}: {e}")
            return False
    
    def add_simulated_camera(self, camera_id: str, video_dir: Path) -> bool:
        """
        Add a simulated camera.
        
        Args:
            camera_id: Unique camera identifier
            video_dir: Directory with video files
            
        Returns:
            True if successful, False otherwise
        """
        try:
            simulator = VideoSimulator(video_dir)
            self.simulators[camera_id] = simulator
            logger.info(f"Added simulated camera {camera_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error adding simulated camera {camera_id}: {e}")
            return False
    
    def start_all_cameras(self) -> None:
        """Start all camera captures."""
        for camera_id, camera in self.cameras.items():
            camera.start_capture()
            logger.info(f"Started camera {camera_id}")
    
    def stop_all_cameras(self) -> None:
        """Stop all camera captures."""
        for camera_id, camera in self.cameras.items():
            camera.stop_capture()
            logger.info(f"Stopped camera {camera_id}")
    
    def get_all_frames(self) -> Dict[str, Optional[Dict[str, Any]]]:
        """
        Get latest frames from all cameras.
        
        Returns:
            Dictionary mapping camera IDs to frame data
        """
        frames = {}
        for camera_id, camera in self.cameras.items():
            frames[camera_id] = camera.get_frame()
        return frames
    
    def get_simulated_frames(self) -> Dict[str, Generator[Dict[str, Any], None, None]]:
        """
        Get frame generators for all simulated cameras.
        
        Returns:
            Dictionary mapping camera IDs to frame generators
        """
        generators = {}
        for camera_id, simulator in self.simulators.items():
            generators[camera_id] = simulator.simulate_camera_feed(camera_id)
        return generators
