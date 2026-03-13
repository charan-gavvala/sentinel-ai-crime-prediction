"""Behavior analysis module using MediaPipe for pose estimation."""

import cv2
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from loguru import logger
from datetime import datetime
import math

import mediapipe as mp
from ..config import Config
from ..utils import Timer, format_timestamp


class MediaPipePoseAnalyzer:
    """MediaPipe pose estimator for behavior analysis."""
    
    def __init__(self):
        """Initialize MediaPipe pose analyzer."""
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.pose = None
        self.confidence_threshold = Config.CAMERA_SETTINGS["pose_confidence"]
        
        # Pose landmarks for behavior analysis
        self.key_landmarks = {
            'nose': 0,
            'left_eye': 1, 'right_eye': 2,
            'left_shoulder': 11, 'right_shoulder': 12,
            'left_elbow': 13, 'right_elbow': 14,
            'left_wrist': 15, 'right_wrist': 16,
            'left_hip': 23, 'right_hip': 24,
            'left_knee': 25, 'right_knee': 26,
            'left_ankle': 27, 'right_ankle': 28
        }
        
        # Behavior patterns
        self.behavior_patterns = {
            'running': {'speed_threshold': 2.0, 'arm_movement': True},
            'fighting': {'rapid_arm_movement': True, 'close_proximity': True},
            'falling': {'vertical_drop': True, 'sudden_change': True},
            'suspicious_movement': {'erratic_motion': True, 'direction_changes': True},
            'loitering': {'minimal_movement': True, 'duration_threshold': 60}
        }
        
    def initialize(self) -> bool:
        """
        Initialize MediaPipe pose detection.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            self.pose = self.mp_pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                enable_segmentation=False,
                min_detection_confidence=self.confidence_threshold,
                min_tracking_confidence=self.confidence_threshold
            )
            
            logger.info("MediaPipe pose analyzer initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error initializing MediaPipe pose analyzer: {e}")
            return False
    
    def analyze_pose(self, frame: np.ndarray, person_bbox: List[int]) -> Dict[str, Any]:
        """
        Analyze pose for a detected person.
        
        Args:
            frame: Input frame
            person_bbox: Bounding box [x1, y1, x2, y2] for the person
            
        Returns:
            Pose analysis results
        """
        if self.pose is None:
            logger.error("MediaPipe pose not initialized")
            return {}
        
        try:
            # Extract person region
            x1, y1, x2, y2 = person_bbox
            person_region = frame[y1:y2, x1:x2]
            
            # Convert to RGB
            rgb_frame = cv2.cvtColor(person_region, cv2.COLOR_BGR2RGB)
            
            # Process pose
            results = self.pose.process(rgb_frame)
            
            pose_data = {
                'landmarks': [],
                'pose_detected': False,
                'keypoints': {},
                'behaviors': []
            }
            
            if results.pose_landmarks:
                pose_data['pose_detected'] = True
                landmarks = results.pose_landmarks.landmark
                
                # Extract key landmarks
                for name, idx in self.key_landmarks.items():
                    if idx < len(landmarks):
                        landmark = landmarks[idx]
                        pose_data['keypoints'][name] = {
                            'x': landmark.x * (x2 - x1) + x1,  # Convert to frame coordinates
                            'y': landmark.y * (y2 - y1) + y1,
                            'z': landmark.z,
                            'visibility': landmark.visibility
                        }
                
                # Store all landmarks
                for landmark in landmarks:
                    pose_data['landmarks'].append({
                        'x': landmark.x,
                        'y': landmark.y,
                        'z': landmark.z,
                        'visibility': landmark.visibility
                    })
                
                # Analyze behaviors
                pose_data['behaviors'] = self._analyze_behaviors(pose_data['keypoints'])
            
            return pose_data
            
        except Exception as e:
            logger.error(f"Error in pose analysis: {e}")
            return {}
    
    def _analyze_behaviors(self, keypoints: Dict[str, Dict[str, float]]) -> List[Dict[str, Any]]:
        """
        Analyze behaviors from pose keypoints.
        
        Args:
            keypoints: Dictionary of pose keypoints
            
        Returns:
            List of detected behaviors
        """
        behaviors = []
        
        try:
            # Check for fighting (rapid arm movements)
            if self._detect_fighting_behavior(keypoints):
                behaviors.append({
                    'type': 'fighting',
                    'confidence': 0.8,
                    'description': 'Rapid arm movements detected'
                })
            
            # Check for running
            if self._detect_running_behavior(keypoints):
                behaviors.append({
                    'type': 'running',
                    'confidence': 0.7,
                    'description': 'Running motion detected'
                })
            
            # Check for falling
            if self._detect_falling_behavior(keypoints):
                behaviors.append({
                    'type': 'falling',
                    'confidence': 0.9,
                    'description': 'Falling motion detected'
                })
            
            # Check for suspicious movements
            if self._detect_suspicious_behavior(keypoints):
                behaviors.append({
                    'type': 'suspicious_movement',
                    'confidence': 0.6,
                    'description': 'Erratic movement patterns detected'
                })
            
        except Exception as e:
            logger.error(f"Error in behavior analysis: {e}")
        
        return behaviors
    
    def _detect_fighting_behavior(self, keypoints: Dict[str, Dict[str, float]]) -> bool:
        """
        Detect fighting behavior based on arm movements.
        
        Args:
            keypoints: Pose keypoints
            
        Returns:
            True if fighting behavior detected
        """
        try:
            # Check if arms are raised and in close proximity
            left_shoulder = keypoints.get('left_shoulder', {})
            right_shoulder = keypoints.get('right_shoulder', {})
            left_wrist = keypoints.get('left_wrist', {})
            right_wrist = keypoints.get('right_wrist', {})
            
            if not all([left_shoulder, right_shoulder, left_wrist, right_wrist]):
                return False
            
            # Check if wrists are above shoulders (arms raised)
            arms_raised = (left_wrist['y'] < left_shoulder['y'] and 
                          right_wrist['y'] < right_shoulder['y'])
            
            # Check if wrists are close together (fighting position)
            wrist_distance = math.sqrt(
                (left_wrist['x'] - right_wrist['x'])**2 + 
                (left_wrist['y'] - right_wrist['y'])**2
            )
            arms_close = wrist_distance < 0.3  # Normalized distance
            
            return arms_raised and arms_close
            
        except Exception:
            return False
    
    def _detect_running_behavior(self, keypoints: Dict[str, Dict[str, float]]) -> bool:
        """
        Detect running behavior based on leg and arm positions.
        
        Args:
            keypoints: Pose keypoints
            
        Returns:
            True if running behavior detected
        """
        try:
            left_hip = keypoints.get('left_hip', {})
            right_hip = keypoints.get('right_hip', {})
            left_knee = keypoints.get('left_knee', {})
            right_knee = keypoints.get('right_knee', {})
            
            if not all([left_hip, right_hip, left_knee, right_knee]):
                return False
            
            # Check if knees are raised (running motion)
            left_knee_raised = left_knee['y'] < left_hip['y']
            right_knee_raised = right_knee['y'] < right_hip['y']
            
            return left_knee_raised or right_knee_raised
            
        except Exception:
            return False
    
    def _detect_falling_behavior(self, keypoints: Dict[str, Dict[str, float]]) -> bool:
        """
        Detect falling behavior based on body orientation.
        
        Args:
            keypoints: Pose keypoints
            
        Returns:
            True if falling behavior detected
        """
        try:
            nose = keypoints.get('nose', {})
            left_shoulder = keypoints.get('left_shoulder', {})
            right_shoulder = keypoints.get('right_shoulder', {})
            
            if not all([nose, left_shoulder, right_shoulder]):
                return False
            
            # Check if body is horizontal (falling)
            shoulder_center_y = (left_shoulder['y'] + right_shoulder['y']) / 2
            body_tilt = abs(nose['y'] - shoulder_center_y)
            
            # Large tilt indicates falling
            return body_tilt > 0.4  # Normalized threshold
            
        except Exception:
            return False
    
    def _detect_suspicious_behavior(self, keypoints: Dict[str, Dict[str, float]]) -> bool:
        """
        Detect suspicious behavior patterns.
        
        Args:
            keypoints: Pose keypoints
            
        Returns:
            True if suspicious behavior detected
        """
        try:
            # Check for unusual body positions
            left_wrist = keypoints.get('left_wrist', {})
            right_wrist = keypoints.get('right_wrist', {})
            left_hip = keypoints.get('left_hip', {})
            right_hip = keypoints.get('right_hip', {})
            
            if not all([left_wrist, right_wrist, left_hip, right_hip]):
                return False
            
            # Check if hands are near hips (possible concealed object)
            hands_near_hips = (
                abs(left_wrist['y'] - left_hip['y']) < 0.2 or
                abs(right_wrist['y'] - right_hip['y']) < 0.2
            )
            
            return hands_near_hips
            
        except Exception:
            return False
    
    def draw_pose(self, frame: np.ndarray, pose_data: Dict[str, Any]) -> np.ndarray:
        """
        Draw pose landmarks on frame.
        
        Args:
            frame: Input frame
            pose_data: Pose analysis results
            
        Returns:
            Frame with pose drawn
        """
        if not pose_data.get('pose_detected', False):
            return frame
        
        try:
            annotated_frame = frame.copy()
            
            # Convert keypoints back to MediaPipe format for drawing
            if pose_data['landmarks']:
                # Create MediaPipe pose landmarks object
                pose_landmarks = self.mp_pose.PoseLandmark
                
                # Draw landmarks
                for landmark in pose_data['landmarks']:
                    if landmark['visibility'] > 0.5:
                        x = int(landmark['x'] * frame.shape[1])
                        y = int(landmark['y'] * frame.shape[0])
                        cv2.circle(annotated_frame, (x, y), 3, (0, 255, 0), -1)
                
                # Draw connections (simplified)
                connections = [
                    (11, 13), (13, 15),  # Left arm
                    (12, 14), (14, 15),  # Right arm
                    (11, 12),  # Shoulders
                    (11, 23), (12, 24),  # Torso
                    (23, 25), (25, 27),  # Left leg
                    (24, 26), (26, 28)   # Right leg
                ]
                
                for start_idx, end_idx in connections:
                    if start_idx < len(pose_data['landmarks']) and end_idx < len(pose_data['landmarks']):
                        start = pose_data['landmarks'][start_idx]
                        end = pose_data['landmarks'][end_idx]
                        
                        if start['visibility'] > 0.5 and end['visibility'] > 0.5:
                            start_x = int(start['x'] * frame.shape[1])
                            start_y = int(start['y'] * frame.shape[0])
                            end_x = int(end['x'] * frame.shape[1])
                            end_y = int(end['y'] * frame.shape[0])
                            
                            cv2.line(annotated_frame, (start_x, start_y), (end_x, end_y), (0, 255, 0), 2)
            
            return annotated_frame
            
        except Exception as e:
            logger.error(f"Error drawing pose: {e}")
            return frame


class BehaviorTracker:
    """Tracks behavior patterns over time for individuals."""
    
    def __init__(self):
        """Initialize behavior tracker."""
        self.tracked_behaviors = {}
        self.behavior_history = {}
        self.tracking_timeout = 30  # seconds
        
    def update_behavior_tracking(self, person_id: str, pose_data: Dict[str, Any], 
                               timestamp: datetime) -> Dict[str, Any]:
        """
        Update behavior tracking for a person.
        
        Args:
            person_id: Unique identifier for the person
            pose_data: Current pose analysis results
            timestamp: Current timestamp
            
        Returns:
            Updated behavior summary
        """
        try:
            # Initialize tracking for new person
            if person_id not in self.tracked_behaviors:
                self.tracked_behaviors[person_id] = {
                    'first_seen': timestamp,
                    'last_seen': timestamp,
                    'behaviors': [],
                    'behavior_counts': {},
                    'suspicious_score': 0.0
                }
                self.behavior_history[person_id] = []
            
            # Update tracking data
            tracking_data = self.tracked_behaviors[person_id]
            tracking_data['last_seen'] = timestamp
            
            # Add current behaviors
            current_behaviors = pose_data.get('behaviors', [])
            for behavior in current_behaviors:
                behavior_type = behavior['type']
                tracking_data['behaviors'].append({
                    'type': behavior_type,
                    'confidence': behavior['confidence'],
                    'timestamp': timestamp
                })
                
                # Update behavior counts
                tracking_data['behavior_counts'][behavior_type] = \
                    tracking_data['behavior_counts'].get(behavior_type, 0) + 1
            
            # Add to history
            self.behavior_history[person_id].append({
                'timestamp': timestamp,
                'behaviors': current_behaviors,
                'pose_detected': pose_data.get('pose_detected', False)
            })
            
            # Calculate suspicious score
            tracking_data['suspicious_score'] = self._calculate_suspicious_score(
                tracking_data['behavior_counts']
            )
            
            # Clean old data
            self._cleanup_old_data(person_id, timestamp)
            
            return tracking_data
            
        except Exception as e:
            logger.error(f"Error updating behavior tracking: {e}")
            return {}
    
    def _calculate_suspicious_score(self, behavior_counts: Dict[str, int]) -> float:
        """
        Calculate suspicious behavior score.
        
        Args:
            behavior_counts: Dictionary of behavior type counts
            
        Returns:
            Suspicious score (0.0 to 1.0)
        """
        suspicious_weights = {
            'fighting': 0.9,
            'suspicious_movement': 0.7,
            'running': 0.3,
            'falling': 0.5
        }
        
        total_score = 0.0
        total_weight = 0.0
        
        for behavior_type, count in behavior_counts.items():
            weight = suspicious_weights.get(behavior_type, 0.1)
            total_score += weight * min(count / 5, 1.0)  # Cap at 5 occurrences
            total_weight += weight
        
        return total_score / total_weight if total_weight > 0 else 0.0
    
    def _cleanup_old_data(self, person_id: str, current_time: datetime) -> None:
        """
        Clean up old tracking data.
        
        Args:
            person_id: Person identifier
            current_time: Current timestamp
        """
        try:
            # Remove old behaviors
            if person_id in self.tracked_behaviors:
                tracking_data = self.tracked_behaviors[person_id]
                cutoff_time = current_time - datetime.timedelta(seconds=self.tracking_timeout)
                
                tracking_data['behaviors'] = [
                    b for b in tracking_data['behaviors'] 
                    if b['timestamp'] > cutoff_time
                ]
            
            # Remove old history
            if person_id in self.behavior_history:
                self.behavior_history[person_id] = [
                    h for h in self.behavior_history[person_id]
                    if h['timestamp'] > cutoff_time
                ]
                
        except Exception as e:
            logger.error(f"Error cleaning up behavior data: {e}")
    
    def get_behavior_summary(self, person_id: str) -> Dict[str, Any]:
        """
        Get behavior summary for a person.
        
        Args:
            person_id: Person identifier
            
        Returns:
            Behavior summary dictionary
        """
        if person_id not in self.tracked_behaviors:
            return {}
        
        tracking_data = self.tracked_behaviors[person_id]
        
        return {
            'person_id': person_id,
            'tracking_duration': (tracking_data['last_seen'] - tracking_data['first_seen']).total_seconds(),
            'total_behaviors': len(tracking_data['behaviors']),
            'behavior_counts': tracking_data['behavior_counts'],
            'suspicious_score': tracking_data['suspicious_score'],
            'risk_level': self._get_risk_level(tracking_data['suspicious_score'])
        }
    
    def _get_risk_level(self, suspicious_score: float) -> str:
        """
        Get risk level based on suspicious score.
        
        Args:
            suspicious_score: Suspicious behavior score
            
        Returns:
            Risk level string
        """
        if suspicious_score >= 0.8:
            return 'critical'
        elif suspicious_score >= 0.6:
            return 'high'
        elif suspicious_score >= 0.3:
            return 'medium'
        else:
            return 'low'
