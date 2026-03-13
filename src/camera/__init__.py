"""Camera module for real-time video processing and analysis."""

from .frame_capture import FrameCapture, VideoSimulator, MultiCameraManager
from .object_detection import YOLODetector, SuspiciousActivityDetector
from .behavior_analysis import MediaPipePoseAnalyzer, BehaviorTracker

__all__ = [
    'FrameCapture',
    'VideoSimulator', 
    'MultiCameraManager',
    'YOLODetector',
    'SuspiciousActivityDetector',
    'MediaPipePoseAnalyzer',
    'BehaviorTracker'
]
