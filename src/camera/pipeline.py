"""Complete camera processing pipeline for real-time crime detection."""

import cv2
import numpy as np
import mediapipe as mp
from ultralytics import YOLO
from typing import Generator, List, Dict, Any, Tuple, Union
from datetime import datetime
import time
import json
import math
from scipy.stats import gaussian_kde
from kafka import KafkaProducer
from loguru import logger

from ..config import Config
from ..utils import Timer, format_timestamp


def capture_frames(video_source: Union[str, int], fps: int = 5) -> Generator[Tuple[np.ndarray, float], None, None]:
    """
    Capture frames from video source at specified FPS.
    
    Args:
        video_source: Video file path or camera index
        fps: Target frames per second
        
    Yields:
        Tuple of (frame, timestamp)
    """
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        logger.error(f"Failed to open video source: {video_source}")
        return
    
    # Get video properties
    original_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = max(1, int(original_fps / fps)) if original_fps > 0 else 1
    
    logger.info(f"Capturing from {video_source} at {fps} FPS (original: {original_fps}, interval: {frame_interval})")
    
    frame_count = 0
    last_time = time.time()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                if isinstance(video_source, str):
                    logger.info("Video file ended")
                break
            
            # Skip frames to maintain target FPS
            if frame_count % frame_interval == 0:
                current_time = time.time()
                timestamp = current_time
                
                # Check if we're maintaining the target FPS
                time_diff = current_time - last_time
                if time_diff < (1.0 / fps):
                    time.sleep((1.0 / fps) - time_diff)
                
                yield frame, timestamp
                last_time = time.time()
            
            frame_count += 1
            
    except KeyboardInterrupt:
        logger.info("Frame capture interrupted")
    finally:
        cap.release()
        logger.info("Frame capture completed")


def detect_objects(frame: np.ndarray, model: YOLO, conf_threshold: float = 0.6) -> List[Dict[str, Any]]:
    """
    Run YOLOv8 detection on frame and return person detections.
    
    Args:
        frame: Input frame
        model: YOLOv8 model
        conf_threshold: Confidence threshold
        
    Returns:
        List of detection dictionaries
    """
    try:
        # Run inference
        results = model(frame, verbose=False, conf=conf_threshold)
        
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Get detection info
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = float(box.conf[0].cpu().numpy())
                    class_id = int(box.cls[0].cpu().numpy())
                    
                    # Only return person detections (class_id = 0 in COCO)
                    if class_id == 0:  # person class
                        detections.append({
                            'class_name': 'person',
                            'confidence': confidence,
                            'bbox': [int(x1), int(y1), int(x2-x1), int(y2-y1)],  # [x, y, w, h]
                            'center': [int((x1 + x2) / 2), int((y1 + y2) / 2)]
                        })
        
        return detections
        
    except Exception as e:
        logger.error(f"Error in object detection: {e}")
        return []


def analyze_behavior(frame: np.ndarray, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Analyze behavior of detected persons using MediaPipe Pose.
    
    Args:
        frame: Input frame
        detections: List of person detections
        
    Returns:
        Detections with behavior analysis added
    """
    try:
        # Initialize MediaPipe Pose
        mp_pose = mp.solutions.pose
        pose = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        analyzed_detections = []
        
        for detection in detections:
            bbox = detection['bbox']
            x, y, w, h = bbox
            
            # Extract person crop
            person_crop = frame[y:y+h, x:x+w]
            
            # Convert to RGB
            rgb_crop = cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB)
            
            # Run pose estimation
            results = pose.process(rgb_crop)
            
            behavior_score = 0.0
            behavior_flags = []
            
            if results.pose_landmarks:
                landmarks = results.pose_landmarks.landmark
                
                # Analyze pose for behaviors
                behavior_score, behavior_flags = _analyze_pose_behaviors(landmarks)
            
            # Add behavior analysis to detection
            detection['behavior_score'] = behavior_score
            detection['behavior_flags'] = behavior_flags
            
            analyzed_detections.append(detection)
        
        pose.close()
        return analyzed_detections
        
    except Exception as e:
        logger.error(f"Error in behavior analysis: {e}")
        # Return original detections without behavior analysis
        return detections


def _analyze_pose_behaviors(landmarks) -> Tuple[float, List[str]]:
    """
    Analyze pose landmarks for specific behaviors.
    
    Args:
        landmarks: MediaPipe pose landmarks
        
    Returns:
        Tuple of (behavior_score, behavior_flags)
    """
    behavior_score = 0.0
    behavior_flags = []
    
    try:
        # Key landmark indices
        hip_center_y = (landmarks[mp.solutions.pose.PoseLandmark.LEFT_HIP].y + 
                       landmarks[mp.solutions.pose.PoseLandmark.RIGHT_HIP].y) / 2
        shoulder_center_y = (landmarks[mp.solutions.pose.PoseLandmark.LEFT_SHOULDER].y + 
                           landmarks[mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER].y) / 2
        
        knee_center_y = (landmarks[mp.solutions.pose.PoseLandmark.LEFT_KNEE].y + 
                        landmarks[mp.solutions.pose.PoseLandmark.RIGHT_KNEE].y) / 2
        
        # Detect crouching (low body position)
        body_height = shoulder_center_y - hip_center_y
        if body_height < 0.15:  # Threshold for crouching
            behavior_score += 0.3
            behavior_flags.append('crouching')
        
        # Detect running (knees high relative to hips)
        knee_lift = abs(knee_center_y - hip_center_y)
        if knee_lift > 0.2:  # Threshold for running
            behavior_score += 0.4
            behavior_flags.append('running')
        
        # Detect loitering (minimal movement over time - would need temporal analysis)
        # For now, use static pose features
        arm_swing = abs(landmarks[mp.solutions.pose.PoseLandmark.LEFT_WRIST].y - 
                       landmarks[mp.solutions.pose.PoseLandmark.RIGHT_WRIST].y)
        if arm_swing < 0.1 and body_height > 0.2:  # Arms still, standing
            behavior_score += 0.3
            behavior_flags.append('loitering')
        
        # Cap behavior score at 1.0
        behavior_score = min(behavior_score, 1.0)
        
    except Exception as e:
        logger.error(f"Error analyzing pose behaviors: {e}")
    
    return behavior_score, behavior_flags


def blur_faces(frame: np.ndarray) -> np.ndarray:
    """
    Detect and blur faces in frame for privacy protection.
    
    Args:
        frame: Input frame
        
    Returns:
        Frame with faces blurred
    """
    try:
        # Initialize MediaPipe Face Detection
        mp_face_detection = mp.solutions.face_detection
        face_detection = mp_face_detection.FaceDetection(
            model_selection=1,  # 0 for short-range, 1 for long-range
            min_detection_confidence=0.5
        )
        
        # Convert to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Detect faces
        results = face_detection.process(rgb_frame)
        
        blurred_frame = frame.copy()
        
        if results.detections:
            for detection in results.detections:
                # Get bounding box
                bbox = detection.location_data.relative_bounding_box
                h, w, _ = frame.shape
                
                x = int(bbox.xmin * w)
                y = int(bbox.ymin * h)
                width = int(bbox.width * w)
                height = int(bbox.height * h)
                
                # Ensure coordinates are within frame bounds
                x = max(0, x)
                y = max(0, y)
                width = min(width, w - x)
                height = min(height, h - y)
                
                if width > 0 and height > 0:
                    # Apply Gaussian blur to face region
                    face_region = blurred_frame[y:y+height, x:x+width]
                    blurred_face = cv2.GaussianBlur(face_region, (51, 51), 0)
                    blurred_frame[y:y+height, x:x+width] = blurred_face
        
        face_detection.close()
        return blurred_frame
        
    except Exception as e:
        logger.error(f"Error in face blurring: {e}")
        return frame


def compute_crowd_density(detections: List[Dict[str, Any]], frame_shape: Tuple[int, int, int]) -> float:
    """
    Compute crowd density using Gaussian KDE over person centroids.
    
    Args:
        detections: List of person detections
        frame_shape: Frame shape (height, width, channels)
        
    Returns:
        Normalized density score 0.0-1.0
    """
    try:
        if not detections:
            return 0.0
        
        h, w, _ = frame_shape
        
        # Extract person centroids
        centroids = []
        for detection in detections:
            center = detection['center']
            # Normalize coordinates to [0, 1]
            centroids.append([center[0] / w, center[1] / h])
        
        if len(centroids) < 2:
            return len(centroids) / 10.0  # Simple scaling for few people
        
        centroids = np.array(centroids)
        
        # Compute KDE
        kde = gaussian_kde(centroids.T, bw_method='scott')
        
        # Create grid for evaluation
        grid_points = 50
        x_grid = np.linspace(0, 1, grid_points)
        y_grid = np.linspace(0, 1, grid_points)
        xx, yy = np.meshgrid(x_grid, y_grid)
        grid_positions = np.vstack([xx.ravel(), yy.ravel()])
        
        # Evaluate KDE on grid
        density_values = kde(grid_positions)
        
        # Normalize density score
        max_density = np.max(density_values)
        normalized_density = min(max_density / 100.0, 1.0)  # Normalize to 0-1 range
        
        return float(normalized_density)
        
    except Exception as e:
        logger.error(f"Error computing crowd density: {e}")
        return 0.0


def create_kafka_event(camera_id: str, timestamp: float, detections: List[Dict[str, Any]], 
                      density: float, location: Dict[str, Any] = None) -> Dict[str, Any]:
    """
    Create a JSON-serializable event matching HTCG schema.
    
    Args:
        camera_id: Camera identifier
        timestamp: Unix timestamp
        detections: List of person detections with behavior analysis
        density: Crowd density score
        location: Location information (lat, lon, zone)
        
    Returns:
        Event dictionary
    """
    try:
        # Generate event ID
        event_id = f"event_{camera_id}_{int(timestamp)}"
        
        # Convert timestamp to ISO format
        iso_timestamp = datetime.fromtimestamp(timestamp).isoformat()
        
        # Determine if there's suspicious activity
        max_behavior_score = max([d['behavior_score'] for d in detections], default=0.0)
        has_suspicious_activity = max_behavior_score > 0.6
        
        # Create event
        event = {
            'event_id': event_id,
            'camera_id': camera_id,
            'timestamp': iso_timestamp,
            'unix_timestamp': timestamp,
            'event_type': 'camera_observation',
            'location': location or {
                'latitude': 17.3850,  # Default Hyderabad coordinates
                'longitude': 78.4867,
                'zone_id': '17.385_78.487'
            },
            'detections': detections,
            'person_count': len(detections),
            'crowd_density': density,
            'max_behavior_score': max_behavior_score,
            'has_suspicious_activity': has_suspicious_activity,
            'suspicious_behaviors': [
                d['behavior_flags'] for d in detections 
                if d['behavior_score'] > 0.6
            ],
            'processing_metadata': {
                'frame_shape': None,  # Would be added by caller
                'processing_time': None  # Would be added by caller
            }
        }
        
        return event
        
    except Exception as e:
        logger.error(f"Error creating Kafka event: {e}")
        return {}


def run_full_pipeline(video_source: Union[str, int], camera_id: str, 
                     kafka_producer: KafkaProducer = None) -> None:
    """
    Run the complete camera processing pipeline.
    
    Args:
        video_source: Video file path or camera index
        camera_id: Camera identifier
        kafka_producer: Kafka producer for publishing events
    """
    logger.info(f"Starting full pipeline for camera {camera_id}")
    
    # Initialize YOLO model
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    yolo_model = YOLO('yolov8n.pt')  # Will download automatically
    yolo_model.to(device)
    
    # Initialize Kafka producer if not provided
    if kafka_producer is None:
        kafka_producer = KafkaProducer(
            bootstrap_servers='localhost:9092',
            value_serializer=lambda v: json.dumps(v).encode('utf-8'),
            key_serializer=lambda k: k.encode('utf-8') if isinstance(k, str) else k
        )
    
    frame_count = 0
    processing_times = []
    
    try:
        for frame, timestamp in capture_frames(video_source, fps=5):
            start_time = time.time()
            
            # Step 1: Blur faces for privacy
            blurred_frame = blur_faces(frame)
            
            # Step 2: Detect persons
            detections = detect_objects(blurred_frame, yolo_model, conf_threshold=0.6)
            
            # Step 3: Analyze behavior
            detections = analyze_behavior(blurred_frame, detections)
            
            # Step 4: Compute crowd density
            density = compute_crowd_density(detections, frame.shape)
            
            # Step 5: Create Kafka event
            event = create_kafka_event(camera_id, timestamp, detections, density)
            event['processing_metadata']['frame_shape'] = frame.shape
            
            # Step 6: Publish to Kafka
            if kafka_producer:
                try:
                    kafka_producer.send('camera-events', key=camera_id, value=event)
                    kafka_producer.flush()
                except Exception as e:
                    logger.error(f"Error publishing to Kafka: {e}")
            
            # Log statistics
            processing_time = time.time() - start_time
            processing_times.append(processing_time)
            frame_count += 1
            
            if frame_count % 10 == 0:
                avg_time = np.mean(processing_times[-10:])
                logger.info(f"Processed {frame_count} frames, avg time: {avg_time:.3f}s, "
                          f"detections: {len(detections)}, density: {density:.3f}")
            
    except KeyboardInterrupt:
        logger.info("Pipeline interrupted by user")
    except Exception as e:
        logger.error(f"Pipeline error: {e}")
    finally:
        if kafka_producer:
            kafka_producer.close()
        logger.info(f"Pipeline completed. Processed {frame_count} frames")


if __name__ == "__main__":
    """Test the full pipeline on a sample video."""
    
    # Import torch for device detection
    import torch
    
    logger.info("Testing camera processing pipeline...")
    
    # Test with a sample video (you would need to provide one)
    test_video = "data/raw/videos/sample.mp4"  # Replace with actual video path
    
    # Check if video exists
    import os
    if not os.path.exists(test_video):
        logger.warning(f"Test video not found: {test_video}")
        logger.info("To test the pipeline, place a video file at data/raw/videos/sample.mp4")
        
        # Test with webcam if available
        logger.info("Testing with webcam (index 0)...")
        test_video = 0
    else:
        logger.info(f"Testing with video file: {test_video}")
    
    # Run pipeline
    run_full_pipeline(test_video, "test_camera_001")
