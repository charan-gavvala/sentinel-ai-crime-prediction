"""Object detection module using YOLOv8."""

import cv2
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from loguru import logger
from datetime import datetime
import torch

from ultralytics import YOLO
from ..config import Config
from ..utils import Timer, format_timestamp


class YOLODetector:
    """YOLOv8 object detector for crime-related object detection."""
    
    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize YOLO detector.
        
        Args:
            model_path: Path to YOLO model file (if None, uses default)
        """
        self.model_path = model_path or Config.YOLO_MODEL_PATH
        self.model = None
        self.device = Config.get_device()
        self.confidence_threshold = Config.CAMERA_SETTINGS["detection_confidence"]
        
        # Crime-relevant classes (COCO dataset)
        self.crime_relevant_classes = {
            0: 'person',
            1: 'bicycle', 
            2: 'car',
            3: 'motorcycle',
            5: 'bus',
            7: 'truck',
            11: 'stop sign',
            13: 'fire hydrant',
            27: 'tie',
            28: 'suitcase',
            31: 'handbag',
            32: 'umbrella',
            33: 'handbag',
            36: 'sports ball',
            39: 'bottle',
            40: 'wine glass',
            41: 'cup',
            42: 'fork',
            43: 'knife',
            44: 'spoon',
            45: 'bowl',
            46: 'banana',
            47: 'apple',
            48: 'sandwich',
            49: 'orange',
            50: 'broccoli',
            51: 'carrot',
            52: 'hot dog',
            53: 'pizza',
            54: 'donut',
            55: 'cake',
            56: 'chair',
            57: 'couch',
            58: 'potted plant',
            59: 'bed',
            60: 'dining table',
            61: 'toilet',
            62: 'tv',
            63: 'laptop',
            64: 'mouse',
            65: 'remote',
            66: 'keyboard',
            67: 'cell phone',
            68: 'microwave',
            69: 'oven',
            70: 'toaster',
            71: 'sink',
            72: 'refrigerator',
            73: 'book',
            74: 'clock',
            75: 'vase',
            76: 'scissors',
            77: 'teddy bear',
            78: 'hair drier',
            79: 'toothbrush'
        }
        
        # High-risk objects for crime detection
        self.high_risk_objects = {
            'knife', 'scissors', 'bottle', 'wine glass', 'cell phone', 
            'laptop', 'handbag', 'suitcase', 'umbrella'
        }
        
    def load_model(self) -> bool:
        """
        Load YOLO model.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            with Timer("YOLO model loading"):
                self.model = YOLO(self.model_path)
                self.model.to(self.device)
                
            logger.info(f"YOLO model loaded successfully on {self.device}")
            return True
            
        except Exception as e:
            logger.error(f"Error loading YOLO model: {e}")
            return False
    
    def detect_objects(self, frame: np.ndarray, camera_id: str, 
                      timestamp: datetime) -> Dict[str, Any]:
        """
        Detect objects in frame.
        
        Args:
            frame: Input image frame
            camera_id: Camera identifier
            timestamp: Frame timestamp
            
        Returns:
            Detection results dictionary
        """
        if self.model is None:
            logger.error("YOLO model not loaded")
            return {}
        
        try:
            # Run inference
            results = self.model(frame, conf=self.confidence_threshold, verbose=False)
            
            detections = []
            high_risk_detections = []
            person_count = 0
            
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        # Get detection info
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        confidence = float(box.conf[0].cpu().numpy())
                        class_id = int(box.cls[0].cpu().numpy())
                        
                        if class_id in self.crime_relevant_classes:
                            class_name = self.crime_relevant_classes[class_id]
                            
                            detection = {
                                'bbox': [int(x1), int(y1), int(x2), int(y2)],
                                'confidence': confidence,
                                'class_id': class_id,
                                'class_name': class_name,
                                'center': [(int(x1) + int(x2)) // 2, (int(y1) + int(y2)) // 2],
                                'area': int((x2 - x1) * (y2 - y1))
                            }
                            
                            detections.append(detection)
                            
                            # Count persons
                            if class_name == 'person':
                                person_count += 1
                            
                            # Track high-risk objects
                            if class_name in self.high_risk_objects:
                                high_risk_detections.append(detection)
            
            # Create detection summary
            detection_summary = {
                'timestamp': timestamp,
                'camera_id': camera_id,
                'total_detections': len(detections),
                'person_count': person_count,
                'high_risk_count': len(high_risk_detections),
                'detections': detections,
                'high_risk_detections': high_risk_detections,
                'objects_detected': list(set([d['class_name'] for d in detections]))
            }
            
            # Log suspicious activity
            if person_count > 5 or len(high_risk_detections) > 2:
                logger.warning(f"Suspicious activity detected - Camera {camera_id}: "
                             f"{person_count} persons, {len(high_risk_detections)} high-risk objects")
            
            return detection_summary
            
        except Exception as e:
            logger.error(f"Error in object detection: {e}")
            return {}
    
    def draw_detections(self, frame: np.ndarray, detections: List[Dict[str, Any]]) -> np.ndarray:
        """
        Draw detection bounding boxes on frame.
        
        Args:
            frame: Input frame
            detections: List of detection dictionaries
            
        Returns:
            Frame with drawn detections
        """
        annotated_frame = frame.copy()
        
        for detection in detections:
            bbox = detection['bbox']
            class_name = detection['class_name']
            confidence = detection['confidence']
            
            # Choose color based on risk level
            if class_name in self.high_risk_objects:
                color = (0, 0, 255)  # Red for high risk
            elif class_name == 'person':
                color = (0, 255, 0)  # Green for persons
            else:
                color = (255, 255, 0)  # Yellow for other objects
            
            # Draw bounding box
            cv2.rectangle(annotated_frame, 
                         (bbox[0], bbox[1]), 
                         (bbox[2], bbox[3]), 
                         color, 2)
            
            # Draw label
            label = f"{class_name}: {confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            
            # Background for label
            cv2.rectangle(annotated_frame,
                         (bbox[0], bbox[1] - label_size[1] - 10),
                         (bbox[0] + label_size[0], bbox[1]),
                         color, -1)
            
            # Text
            cv2.putText(annotated_frame, label,
                       (bbox[0], bbox[1] - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        return annotated_frame
    
    def get_detection_statistics(self, detections: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Calculate detection statistics.
        
        Args:
            detections: List of detection dictionaries
            
        Returns:
            Statistics dictionary
        """
        if not detections:
            return {}
        
        # Count by class
        class_counts = {}
        for detection in detections:
            class_name = detection['class_name']
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        # Calculate average confidence
        avg_confidence = sum([d['confidence'] for d in detections]) / len(detections)
        
        # Calculate object density (detections per frame area)
        total_area = sum([d['area'] for d in detections])
        
        return {
            'class_counts': class_counts,
            'average_confidence': avg_confidence,
            'total_objects': len(detections),
            'total_area_coverage': total_area,
            'high_risk_ratio': len([d for d in detections if d['class_name'] in self.high_risk_objects]) / len(detections)
        }


class SuspiciousActivityDetector:
    """Detects suspicious activities based on object patterns."""
    
    def __init__(self):
        self.activity_patterns = {
            'crowd_gathering': {'min_persons': 5, 'time_window': 30},
            'loitering': {'person_duration': 60, 'movement_threshold': 0.1},
            'abandoned_object': {'object_duration': 120, 'high_risk_only': True},
            'weapon_detected': {'weapon_classes': ['knife', 'scissors']},
            'unusual_behavior': {'person_count_change': 3, 'object_appearance': 'sudden'}
        }
    
    def analyze_activity(self, detection_history: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Analyze detection history for suspicious activities.
        
        Args:
            detection_history: List of recent detection summaries
            
        Returns:
            Activity analysis results
        """
        if not detection_history:
            return {}
        
        try:
            current_time = datetime.now()
            suspicious_activities = []
            
            # Check for crowd gathering
            recent_detections = [d for d in detection_history 
                               if (current_time - d['timestamp']).seconds < 30]
            
            if recent_detections:
                avg_person_count = sum([d['person_count'] for d in recent_detections]) / len(recent_detections)
                if avg_person_count >= self.activity_patterns['crowd_gathering']['min_persons']:
                    suspicious_activities.append({
                        'type': 'crowd_gathering',
                        'severity': 'medium',
                        'description': f'Average of {avg_person_count:.1f} persons detected in last 30 seconds',
                        'timestamp': current_time
                    })
            
            # Check for high-risk objects
            high_risk_detections = [d for d in recent_detections if d['high_risk_count'] > 0]
            if high_risk_detections:
                max_high_risk = max([d['high_risk_count'] for d in high_risk_detections])
                if max_high_risk >= 2:
                    suspicious_activities.append({
                        'type': 'multiple_high_risk_objects',
                        'severity': 'high',
                        'description': f'{max_high_risk} high-risk objects detected',
                        'timestamp': current_time
                    })
            
            # Check for weapons
            for detection in recent_detections:
                weapon_objects = [obj for obj in detection['objects_detected'] 
                                if obj in self.activity_patterns['weapon_detected']['weapon_classes']]
                if weapon_objects:
                    suspicious_activities.append({
                        'type': 'weapon_detected',
                        'severity': 'critical',
                        'description': f'Weapon detected: {", ".join(weapon_objects)}',
                        'timestamp': detection['timestamp']
                    })
            
            return {
                'suspicious_activities': suspicious_activities,
                'risk_level': self._calculate_risk_level(suspicious_activities),
                'analysis_timestamp': current_time
            }
            
        except Exception as e:
            logger.error(f"Error in activity analysis: {e}")
            return {}
    
    def _calculate_risk_level(self, activities: List[Dict[str, Any]]) -> str:
        """
        Calculate overall risk level from activities.
        
        Args:
            activities: List of suspicious activities
            
        Returns:
            Risk level string
        """
        if not activities:
            return 'low'
        
        severity_counts = {'critical': 0, 'high': 0, 'medium': 0, 'low': 0}
        for activity in activities:
            severity_counts[activity['severity']] += 1
        
        if severity_counts['critical'] > 0:
            return 'critical'
        elif severity_counts['high'] >= 2:
            return 'high'
        elif severity_counts['high'] > 0 or severity_counts['medium'] >= 3:
            return 'medium'
        else:
            return 'low'
