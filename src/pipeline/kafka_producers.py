"""Kafka producers for streaming camera frames and detection data."""

import json
import base64
import numpy as np
from typing import Dict, Any, Optional
from loguru import logger
from datetime import datetime
from kafka import KafkaProducer
from kafka.errors import KafkaError

from ..config import Config
from ..utils import Timer, save_json, format_timestamp


class BaseKafkaProducer:
    """Base class for Kafka producers."""
    
    def __init__(self, topic: str):
        """
        Initialize base Kafka producer.
        
        Args:
            topic: Kafka topic name
        """
        self.topic = topic
        self.producer = None
        self.is_connected = False
        
    def connect(self) -> bool:
        """
        Connect to Kafka broker.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            self.producer = KafkaProducer(
                bootstrap_servers=Config.KAFKA_BOOTSTRAP_SERVERS,
                value_serializer=lambda v: json.dumps(v, default=str).encode('utf-8'),
                key_serializer=lambda k: k.encode('utf-8') if isinstance(k, str) else k,
                acks='all',
                retries=3,
                batch_size=16384,
                linger_ms=10,
                buffer_memory=33554432
            )
            
            # Test connection
            self.producer.bootstrap_connected()
            self.is_connected = True
            
            logger.info(f"Connected to Kafka broker for topic: {self.topic}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to connect to Kafka: {e}")
            return False
    
    def send_message(self, message: Dict[str, Any], key: Optional[str] = None) -> bool:
        """
        Send message to Kafka topic.
        
        Args:
            message: Message dictionary
            key: Optional message key
            
        Returns:
            True if successful, False otherwise
        """
        if not self.is_connected or not self.producer:
            logger.error("Kafka producer not connected")
            return False
        
        try:
            # Add timestamp
            message['producer_timestamp'] = datetime.now()
            
            # Send message
            future = self.producer.send(
                topic=self.topic,
                key=key,
                value=message
            )
            
            # Block until message is sent or timeout
            record_metadata = future.get(timeout=10)
            
            logger.debug(f"Message sent to {record_metadata.topic}:{record_metadata.partition}:{record_metadata.offset}")
            return True
            
        except KafkaError as e:
            logger.error(f"Kafka error sending message: {e}")
            return False
        except Exception as e:
            logger.error(f"Error sending message to Kafka: {e}")
            return False
    
    def flush(self) -> None:
        """Flush all pending messages."""
        if self.producer:
            self.producer.flush()
    
    def close(self) -> None:
        """Close Kafka producer."""
        if self.producer:
            self.producer.close()
            self.is_connected = False
            logger.info(f"Kafka producer closed for topic: {self.topic}")


class FrameProducer(BaseKafkaProducer):
    """Kafka producer for streaming camera frames."""
    
    def __init__(self):
        """Initialize frame producer."""
        super().__init__(Config.KAFKA_TOPICS["camera_frames"])
        
    def send_frame(self, frame: np.ndarray, camera_id: str, 
                  timestamp: datetime, frame_number: int) -> bool:
        """
        Send frame data to Kafka.
        
        Args:
            frame: Image frame as numpy array
            camera_id: Camera identifier
            timestamp: Frame timestamp
            frame_number: Frame sequence number
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Encode frame to base64
            _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            frame_b64 = base64.b64encode(buffer).decode('utf-8')
            
            # Create message
            message = {
                'camera_id': camera_id,
                'timestamp': timestamp,
                'frame_number': frame_number,
                'frame_data': frame_b64,
                'frame_shape': frame.shape,
                'encoding': 'jpg',
                'quality': 85
            }
            
            return self.send_message(message, key=camera_id)
            
        except Exception as e:
            logger.error(f"Error sending frame to Kafka: {e}")
            return False


class DetectionProducer(BaseKafkaProducer):
    """Kafka producer for streaming detection results."""
    
    def __init__(self):
        """Initialize detection producer."""
        super().__init__(Config.KAFKA_TOPICS["crime_events"])
        
    def send_detections(self, detection_results: Dict[str, Any]) -> bool:
        """
        Send detection results to Kafka.
        
        Args:
            detection_results: Detection results dictionary
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Create message
            message = {
                'event_type': 'object_detection',
                'camera_id': detection_results.get('camera_id'),
                'timestamp': detection_results.get('timestamp'),
                'detections': detection_results.get('detections', []),
                'person_count': detection_results.get('person_count', 0),
                'high_risk_count': detection_results.get('high_risk_count', 0),
                'total_detections': detection_results.get('total_detections', 0),
                'objects_detected': detection_results.get('objects_detected', [])
            }
            
            return self.send_message(message, key=detection_results.get('camera_id'))
            
        except Exception as e:
            logger.error(f"Error sending detections to Kafka: {e}")
            return False


class BehaviorProducer(BaseKafkaProducer):
    """Kafka producer for streaming behavior analysis results."""
    
    def __init__(self):
        """Initialize behavior producer."""
        super().__init__(Config.KAFKA_TOPICS["crime_events"])
        
    def send_behavior_analysis(self, behavior_results: Dict[str, Any]) -> bool:
        """
        Send behavior analysis results to Kafka.
        
        Args:
            behavior_results: Behavior analysis results
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Create message
            message = {
                'event_type': 'behavior_analysis',
                'camera_id': behavior_results.get('camera_id'),
                'timestamp': behavior_results.get('timestamp'),
                'person_id': behavior_results.get('person_id'),
                'behaviors': behavior_results.get('behaviors', []),
                'pose_detected': behavior_results.get('pose_detected', False),
                'suspicious_score': behavior_results.get('suspicious_score', 0.0),
                'risk_level': behavior_results.get('risk_level', 'low')
            }
            
            key = f"{behavior_results.get('camera_id')}_{behavior_results.get('person_id', 'unknown')}"
            return self.send_message(message, key=key)
            
        except Exception as e:
            logger.error(f"Error sending behavior analysis to Kafka: {e}")
            return False


class SuspiciousActivityProducer(BaseKafkaProducer):
    """Kafka producer for streaming suspicious activity alerts."""
    
    def __init__(self):
        """Initialize suspicious activity producer."""
        super().__init__(Config.KAFKA_TOPICS["crime_events"])
        
    def send_suspicious_activity(self, activity_data: Dict[str, Any]) -> bool:
        """
        Send suspicious activity alert to Kafka.
        
        Args:
            activity_data: Suspicious activity data
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Create alert message
            message = {
                'event_type': 'suspicious_activity',
                'camera_id': activity_data.get('camera_id'),
                'timestamp': activity_data.get('timestamp'),
                'activity_type': activity_data.get('activity_type'),
                'severity': activity_data.get('severity'),
                'description': activity_data.get('description'),
                'confidence': activity_data.get('confidence', 0.0),
                'person_count': activity_data.get('person_count', 0),
                'high_risk_objects': activity_data.get('high_risk_objects', []),
                'location': activity_data.get('location', {}),
                'requires_immediate_attention': activity_data.get('severity') in ['critical', 'high']
            }
            
            # High priority for critical alerts
            key = f"alert_{activity_data.get('camera_id')}"
            return self.send_message(message, key=key)
            
        except Exception as e:
            logger.error(f"Error sending suspicious activity to Kafka: {e}")
            return False


class WeatherProducer(BaseKafkaProducer):
    """Kafka producer for streaming weather data."""
    
    def __init__(self):
        """Initialize weather producer."""
        super().__init__(Config.KAFKA_TOPICS["weather_data"])
        
    def send_weather_data(self, weather_data: Dict[str, Any]) -> bool:
        """
        Send weather data to Kafka.
        
        Args:
            weather_data: Weather data dictionary
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Create message
            message = {
                'event_type': 'weather_update',
                'timestamp': weather_data.get('timestamp', datetime.now()),
                'location': weather_data.get('location', {}),
                'temperature': weather_data.get('temperature'),
                'humidity': weather_data.get('humidity'),
                'weather_condition': weather_data.get('weather_condition'),
                'wind_speed': weather_data.get('wind_speed'),
                'visibility': weather_data.get('visibility'),
                'precipitation': weather_data.get('precipitation', 0.0)
            }
            
            return self.send_message(message, key='weather')
            
        except Exception as e:
            logger.error(f"Error sending weather data to Kafka: {e}")
            return False


class ProducerManager:
    """Manages multiple Kafka producers."""
    
    def __init__(self):
        """Initialize producer manager."""
        self.producers = {}
        self.is_initialized = False
        
    def initialize_all_producers(self) -> bool:
        """
        Initialize all producers.
        
        Returns:
            True if all successful, False otherwise
        """
        try:
            # Initialize producers
            self.producers['frames'] = FrameProducer()
            self.producers['detections'] = DetectionProducer()
            self.producers['behaviors'] = BehaviorProducer()
            self.producers['suspicious_activity'] = SuspiciousActivityProducer()
            self.producers['weather'] = WeatherProducer()
            
            # Connect all producers
            success_count = 0
            for name, producer in self.producers.items():
                if producer.connect():
                    success_count += 1
                    logger.info(f"Producer {name} connected successfully")
                else:
                    logger.error(f"Failed to connect producer {name}")
            
            self.is_initialized = success_count == len(self.producers)
            
            if self.is_initialized:
                logger.info("All Kafka producers initialized successfully")
            else:
                logger.warning(f"Only {success_count}/{len(self.producers)} producers connected")
            
            return self.is_initialized
            
        except Exception as e:
            logger.error(f"Error initializing producers: {e}")
            return False
    
    def get_producer(self, producer_type: str) -> Optional[BaseKafkaProducer]:
        """
        Get producer by type.
        
        Args:
            producer_type: Type of producer
            
        Returns:
            Producer instance or None
        """
        return self.producers.get(producer_type)
    
    def send_frame_data(self, frame: np.ndarray, camera_id: str, 
                       timestamp: datetime, frame_number: int) -> bool:
        """
        Send frame data using frame producer.
        
        Args:
            frame: Image frame
            camera_id: Camera ID
            timestamp: Timestamp
            frame_number: Frame number
            
        Returns:
            True if successful, False otherwise
        """
        producer = self.get_producer('frames')
        if producer:
            return producer.send_frame(frame, camera_id, timestamp, frame_number)
        return False
    
    def send_detection_data(self, detection_results: Dict[str, Any]) -> bool:
        """
        Send detection data using detection producer.
        
        Args:
            detection_results: Detection results
            
        Returns:
            True if successful, False otherwise
        """
        producer = self.get_producer('detections')
        if producer:
            return producer.send_detections(detection_results)
        return False
    
    def send_behavior_data(self, behavior_results: Dict[str, Any]) -> bool:
        """
        Send behavior data using behavior producer.
        
        Args:
            behavior_results: Behavior results
            
        Returns:
            True if successful, False otherwise
        """
        producer = self.get_producer('behaviors')
        if producer:
            return producer.send_behavior_analysis(behavior_results)
        return False
    
    def send_suspicious_activity(self, activity_data: Dict[str, Any]) -> bool:
        """
        Send suspicious activity using alert producer.
        
        Args:
            activity_data: Activity data
            
        Returns:
            True if successful, False otherwise
        """
        producer = self.get_producer('suspicious_activity')
        if producer:
            return producer.send_suspicious_activity(activity_data)
        return False
    
    def send_weather_data(self, weather_data: Dict[str, Any]) -> bool:
        """
        Send weather data using weather producer.
        
        Args:
            weather_data: Weather data
            
        Returns:
            True if successful, False otherwise
        """
        producer = self.get_producer('weather')
        if producer:
            return producer.send_weather_data(weather_data)
        return False
    
    def flush_all(self) -> None:
        """Flush all producers."""
        for producer in self.producers.values():
            producer.flush()
    
    def close_all(self) -> None:
        """Close all producers."""
        for name, producer in self.producers.items():
            producer.close()
            logger.info(f"Closed producer: {name}")
        
        self.producers.clear()
        self.is_initialized = False
