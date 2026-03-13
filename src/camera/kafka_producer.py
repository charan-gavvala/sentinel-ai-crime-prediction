"""Kafka producer for camera events."""

import json
from typing import Dict, Any
from kafka import KafkaProducer
from loguru import logger
from kafka.errors import KafkaError


class CameraEventProducer:
    """Kafka producer for publishing camera events."""
    
    def __init__(self, bootstrap_servers: str = 'localhost:9092'):
        """
        Initialize Kafka producer.
        
        Args:
            bootstrap_servers: Kafka bootstrap servers
        """
        self.bootstrap_servers = bootstrap_servers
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
                bootstrap_servers=self.bootstrap_servers,
                value_serializer=lambda v: json.dumps(v, default=str).encode('utf-8'),
                key_serializer=lambda k: k.encode('utf-8') if isinstance(k, str) else k,
                acks='all',  # Wait for all replicas
                retries=3,
                batch_size=16384,
                linger_ms=10,
                buffer_memory=33554432,
                compression_type='gzip'
            )
            
            # Test connection
            future = self.producer.send('test-topic', key='test', value={'test': True})
            record_metadata = future.get(timeout=10)
            
            self.is_connected = True
            logger.info(f"Connected to Kafka at {self.bootstrap_servers}")
            return True
            
        except KafkaError as e:
            logger.error(f"Kafka connection error: {e}")
            return False
        except Exception as e:
            logger.error(f"Error connecting to Kafka: {e}")
            return False
    
    def publish_event(self, event: Dict[str, Any], topic: str = 'camera-events') -> bool:
        """
        Publish event to Kafka topic.
        
        Args:
            event: Event dictionary
            topic: Kafka topic name
            
        Returns:
            True if successful, False otherwise
        """
        if not self.is_connected or not self.producer:
            logger.error("Kafka producer not connected")
            return False
        
        try:
            # Validate event
            if not isinstance(event, dict):
                logger.error("Event must be a dictionary")
                return False
            
            # Add metadata
            event['kafka_timestamp'] = logger._core.start_time
            
            # Send message
            camera_id = event.get('camera_id', 'unknown')
            future = self.producer.send(
                topic=topic,
                key=camera_id,
                value=event
            )
            
            # Wait for acknowledgment
            record_metadata = future.get(timeout=10)
            
            logger.debug(f"Published event {event.get('event_id', 'unknown')} "
                        f"to {record_metadata.topic}:{record_metadata.partition}:{record_metadata.offset}")
            return True
            
        except KafkaError as e:
            logger.error(f"Kafka publishing error: {e}")
            return False
        except Exception as e:
            logger.error(f"Error publishing event: {e}")
            return False
    
    def flush(self) -> None:
        """Flush all pending messages."""
        if self.producer:
            self.producer.flush()
            logger.debug("Kafka producer flushed")
    
    def close(self) -> None:
        """Close Kafka producer."""
        if self.producer:
            self.producer.close()
            self.is_connected = False
            logger.info("Kafka producer closed")


# Global producer instance
_producer_instance = None


def get_kafka_producer() -> CameraEventProducer:
    """
    Get or create global Kafka producer instance.
    
    Returns:
        CameraEventProducer instance
    """
    global _producer_instance
    
    if _producer_instance is None:
        _producer_instance = CameraEventProducer()
        if not _producer_instance.connect():
            logger.error("Failed to initialize Kafka producer")
            _producer_instance = None
    
    return _producer_instance


def publish_event(event: Dict[str, Any], topic: str = 'camera-events') -> bool:
    """
    Publish event to Kafka using global producer.
    
    Args:
        event: Event dictionary
        topic: Kafka topic name
        
    Returns:
        True if successful, False otherwise
    """
    producer = get_kafka_producer()
    if producer:
        return producer.publish_event(event, topic)
    return False


if __name__ == "__main__":
    """Test the Kafka producer."""
    logger.info("Testing Kafka producer...")
    
    # Create producer
    producer = CameraEventProducer()
    
    if producer.connect():
        # Test event
        test_event = {
            'event_id': 'test_001',
            'camera_id': 'test_camera',
            'timestamp': '2024-01-01T12:00:00',
            'detections': [],
            'person_count': 0,
            'crowd_density': 0.0
        }
        
        # Publish test event
        if producer.publish_event(test_event):
            logger.info("Test event published successfully")
        else:
            logger.error("Failed to publish test event")
        
        producer.close()
    else:
        logger.error("Failed to connect to Kafka")
