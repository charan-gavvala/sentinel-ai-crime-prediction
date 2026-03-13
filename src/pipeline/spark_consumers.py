"""PySpark streaming consumers for processing Kafka data."""

import json
import base64
from typing import Dict, Any, Optional, Callable
from loguru import logger
from datetime import datetime
import numpy as np
import cv2

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json, to_timestamp, window, count, avg, max as spark_max
from pyspark.sql.types import StructType, StructField, StringType, TimestampType, IntegerType, FloatType, ArrayType, BooleanType
from pyspark.streaming import StreamingContext
from pyspark.streaming.kafka import KafkaUtils

from ..config import Config
from ..utils import Timer, setup_logging


class SparkStreamProcessor:
    """Base class for PySpark streaming processors."""
    
    def __init__(self, app_name: str):
        """
        Initialize Spark stream processor.
        
        Args:
            app_name: Spark application name
        """
        self.app_name = app_name
        self.spark = None
        self.ssc = None
        self.is_initialized = False
        
    def initialize_spark(self) -> bool:
        """
        Initialize Spark session.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            # Create Spark session
            self.spark = SparkSession.builder \
                .appName(self.app_name) \
                .config("spark.sql.streaming.checkpointLocation", "/tmp/spark-checkpoint") \
                .config("spark.sql.shuffle.partitions", "4") \
                .config("spark.streaming.backpressure.enabled", "true") \
                .config("spark.streaming.backpressure.initialRate", "100") \
                .config("spark.streaming.receiver.maxRate", "200") \
                .getOrCreate()
            
            # Set log level
            self.spark.sparkContext.setLogLevel("WARN")
            
            # Create streaming context
            self.ssc = StreamingContext(self.spark.sparkContext, batchDuration=5)
            
            self.is_initialized = True
            logger.info("Spark session initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error initializing Spark: {e}")
            return False
    
    def create_kafka_stream(self, topic: str, schema: StructType):
        """
        Create Kafka stream with specified schema.
        
        Args:
            topic: Kafka topic name
            schema: Schema for parsing JSON messages
            
        Returns:
            DataFrame stream
        """
        if not self.is_initialized:
            logger.error("Spark not initialized")
            return None
        
        try:
            # Create DataFrame from Kafka
            df = self.spark \
                .readStream \
                .format("kafka") \
                .option("kafka.bootstrap.servers", Config.KAFKA_BOOTSTRAP_SERVERS) \
                .option("subscribe", topic) \
                .option("startingOffsets", "latest") \
                .option("failOnDataLoss", "false") \
                .load()
            
            # Parse JSON value
            parsed_df = df.select(
                from_json(col("value").cast("string"), schema).alias("data"),
                col("timestamp").alias("kafka_timestamp")
            ).select("data.*", "kafka_timestamp")
            
            return parsed_df
            
        except Exception as e:
            logger.error(f"Error creating Kafka stream for topic {topic}: {e}")
            return None
    
    def start_streaming(self, query_name: str) -> None:
        """
        Start streaming query.
        
        Args:
            query_name: Name for the streaming query
        """
        try:
            # Start the streaming context
            self.ssc.start()
            logger.info(f"Streaming started for {query_name}")
            
        except Exception as e:
            logger.error(f"Error starting streaming: {e}")
    
    def stop_streaming(self) -> None:
        """Stop streaming."""
        try:
            if self.ssc:
                self.ssc.stop(stopSparkContext=True, stopGraceFully=True)
            if self.spark:
                self.spark.stop()
            
            logger.info("Streaming stopped")
            
        except Exception as e:
            logger.error(f"Error stopping streaming: {e}")


class FrameProcessor(SparkStreamProcessor):
    """PySpark processor for camera frame data."""
    
    def __init__(self):
        """Initialize frame processor."""
        super().__init__("crime-prediction-frame-processor")
        
        # Schema for frame messages
        self.frame_schema = StructType([
            StructField("camera_id", StringType(), True),
            StructField("timestamp", TimestampType(), True),
            StructField("frame_number", IntegerType(), True),
            StructField("frame_data", StringType(), True),
            StructField("frame_shape", ArrayType(IntegerType()), True),
            StructField("encoding", StringType(), True),
            StructField("quality", IntegerType(), True),
            StructField("producer_timestamp", TimestampType(), True)
        ])
    
    def process_frames(self) -> None:
        """Process frame stream and extract features."""
        try:
            # Create Kafka stream
            frame_stream = self.create_kafka_stream(
                Config.KAFKA_TOPICS["camera_frames"], 
                self.frame_schema
            )
            
            if frame_stream is None:
                return
            
            # Process frames
            processed_stream = frame_stream \
                .filter(col("frame_data").isNotNull()) \
                .withWatermark("timestamp", "5 minutes") \
                .groupBy(
                    window(col("timestamp"), "1 minute"),
                    col("camera_id")
                ) \
                .agg(
                    count("frame_number").alias("frames_per_minute"),
                    avg("frame_number").alias("avg_frame_number"),
                    spark_max("frame_number").alias("max_frame_number")
                ) \
                .select(
                    col("window.start").alias("window_start"),
                    col("window.end").alias("window_end"),
                    col("camera_id"),
                    col("frames_per_minute"),
                    col("avg_frame_number"),
                    col("max_frame_number")
                )
            
            # Write processed data to console (for debugging)
            query = processed_stream \
                .writeStream \
                .outputMode("complete") \
                .format("console") \
                .option("truncate", "false") \
                .start()
            
            logger.info("Frame processing stream started")
            
            # Keep the query running
            query.awaitTermination()
            
        except Exception as e:
            logger.error(f"Error in frame processing: {e}")


class DetectionProcessor(SparkStreamProcessor):
    """PySpark processor for detection results."""
    
    def __init__(self):
        """Initialize detection processor."""
        super().__init__("crime-prediction-detection-processor")
        
        # Schema for detection messages
        self.detection_schema = StructType([
            StructField("event_type", StringType(), True),
            StructField("camera_id", StringType(), True),
            StructField("timestamp", TimestampType(), True),
            StructField("detections", ArrayType(
                StructType([
                    StructField("bbox", ArrayType(IntegerType()), True),
                    StructField("confidence", FloatType(), True),
                    StructField("class_id", IntegerType(), True),
                    StructField("class_name", StringType(), True),
                    StructField("center", ArrayType(IntegerType()), True),
                    StructField("area", IntegerType(), True)
                ])
            ), True),
            StructField("person_count", IntegerType(), True),
            StructField("high_risk_count", IntegerType(), True),
            StructField("total_detections", IntegerType(), True),
            StructField("objects_detected", ArrayType(StringType()), True)
        ])
    
    def process_detections(self) -> None:
        """Process detection stream and aggregate statistics."""
        try:
            # Create Kafka stream
            detection_stream = self.create_kafka_stream(
                Config.KAFKA_TOPICS["crime_events"],
                self.detection_schema
            )
            
            if detection_stream is None:
                return
            
            # Filter detection events
            detection_events = detection_stream.filter(col("event_type") == "object_detection")
            
            # Aggregate detection statistics
            detection_stats = detection_events \
                .withWatermark("timestamp", "5 minutes") \
                .groupBy(
                    window(col("timestamp"), "5 minutes"),
                    col("camera_id")
                ) \
                .agg(
                    count("*").alias("total_detection_events"),
                    avg("person_count").alias("avg_person_count"),
                    avg("high_risk_count").alias("avg_high_risk_count"),
                    avg("total_detections").alias("avg_total_detections"),
                    spark_max("person_count").alias("max_person_count"),
                    spark_max("high_risk_count").alias("max_high_risk_count")
                ) \
                .select(
                    col("window.start").alias("window_start"),
                    col("window.end").alias("window_end"),
                    col("camera_id"),
                    col("total_detection_events"),
                    col("avg_person_count"),
                    col("avg_high_risk_count"),
                    col("avg_total_detections"),
                    col("max_person_count"),
                    col("max_high_risk_count")
                )
            
            # Write to console
            query = detection_stats \
                .writeStream \
                .outputMode("complete") \
                .format("console") \
                .option("truncate", "false") \
                .start()
            
            logger.info("Detection processing stream started")
            query.awaitTermination()
            
        except Exception as e:
            logger.error(f"Error in detection processing: {e}")


class BehaviorProcessor(SparkStreamProcessor):
    """PySpark processor for behavior analysis results."""
    
    def __init__(self):
        """Initialize behavior processor."""
        super().__init__("crime-prediction-behavior-processor")
        
        # Schema for behavior messages
        self.behavior_schema = StructType([
            StructField("event_type", StringType(), True),
            StructField("camera_id", StringType(), True),
            StructField("timestamp", TimestampType(), True),
            StructField("person_id", StringType(), True),
            StructField("behaviors", ArrayType(
                StructType([
                    StructField("type", StringType(), True),
                    StructField("confidence", FloatType(), True),
                    StructField("description", StringType(), True)
                ])
            ), True),
            StructField("pose_detected", BooleanType(), True),
            StructField("suspicious_score", FloatType(), True),
            StructField("risk_level", StringType(), True)
        ])
    
    def process_behaviors(self) -> None:
        """Process behavior stream and identify patterns."""
        try:
            # Create Kafka stream
            behavior_stream = self.create_kafka_stream(
                Config.KAFKA_TOPICS["crime_events"],
                self.behavior_schema
            )
            
            if behavior_stream is None:
                return
            
            # Filter behavior events
            behavior_events = behavior_stream.filter(col("event_type") == "behavior_analysis")
            
            # Aggregate behavior statistics
            behavior_stats = behavior_events \
                .withWatermark("timestamp", "5 minutes") \
                .groupBy(
                    window(col("timestamp"), "5 minutes"),
                    col("camera_id"),
                    col("risk_level")
                ) \
                .agg(
                    count("*").alias("behavior_events"),
                    avg("suspicious_score").alias("avg_suspicious_score"),
                    spark_max("suspicious_score").alias("max_suspicious_score")
                ) \
                .select(
                    col("window.start").alias("window_start"),
                    col("window.end").alias("window_end"),
                    col("camera_id"),
                    col("risk_level"),
                    col("behavior_events"),
                    col("avg_suspicious_score"),
                    col("max_suspicious_score")
                )
            
            # Write to console
            query = behavior_stats \
                .writeStream \
                .outputMode("complete") \
                .format("console") \
                .option("truncate", "false") \
                .start()
            
            logger.info("Behavior processing stream started")
            query.awaitTermination()
            
        except Exception as e:
            logger.error(f"Error in behavior processing: {e}")


class SuspiciousActivityProcessor(SparkStreamProcessor):
    """PySpark processor for suspicious activity alerts."""
    
    def __init__(self):
        """Initialize suspicious activity processor."""
        super().__init__("crime-prediction-alert-processor")
        
        # Schema for suspicious activity messages
        self.alert_schema = StructType([
            StructField("event_type", StringType(), True),
            StructField("camera_id", StringType(), True),
            StructField("timestamp", TimestampType(), True),
            StructField("activity_type", StringType(), True),
            StructField("severity", StringType(), True),
            StructField("description", StringType(), True),
            StructField("confidence", FloatType(), True),
            StructField("person_count", IntegerType(), True),
            StructField("high_risk_objects", ArrayType(StringType()), True),
            StructField("location", StructType([
                StructField("latitude", FloatType(), True),
                StructField("longitude", FloatType(), True)
            ]), True),
            StructField("requires_immediate_attention", BooleanType(), True)
        ])
    
    def process_alerts(self) -> None:
        """Process suspicious activity alerts and generate statistics."""
        try:
            # Create Kafka stream
            alert_stream = self.create_kafka_stream(
                Config.KAFKA_TOPICS["crime_events"],
                self.alert_schema
            )
            
            if alert_stream is None:
                return
            
            # Filter alert events
            alert_events = alert_stream.filter(col("event_type") == "suspicious_activity")
            
            # Aggregate alert statistics
            alert_stats = alert_events \
                .withWatermark("timestamp", "5 minutes") \
                .groupBy(
                    window(col("timestamp"), "5 minutes"),
                    col("camera_id"),
                    col("severity"),
                    col("activity_type")
                ) \
                .agg(
                    count("*").alias("alert_count"),
                    avg("confidence").alias("avg_confidence"),
                    avg("person_count").alias("avg_person_count")
                ) \
                .select(
                    col("window.start").alias("window_start"),
                    col("window.end").alias("window_end"),
                    col("camera_id"),
                    col("severity"),
                    col("activity_type"),
                    col("alert_count"),
                    col("avg_confidence"),
                    col("avg_person_count")
                )
            
            # Write to console
            query = alert_stats \
                .writeStream \
                .outputMode("complete") \
                .format("console") \
                .option("truncate", "false") \
                .start()
            
            logger.info("Alert processing stream started")
            query.awaitTermination()
            
        except Exception as e:
            logger.error(f"Error in alert processing: {e}")


class WeatherProcessor(SparkStreamProcessor):
    """PySpark processor for weather data."""
    
    def __init__(self):
        """Initialize weather processor."""
        super().__init__("crime-prediction-weather-processor")
        
        # Schema for weather messages
        self.weather_schema = StructType([
            StructField("event_type", StringType(), True),
            StructField("timestamp", TimestampType(), True),
            StructField("location", StructType([
                StructField("latitude", FloatType(), True),
                StructField("longitude", FloatType(), True)
            ]), True),
            StructField("temperature", FloatType(), True),
            StructField("humidity", FloatType(), True),
            StructField("weather_condition", StringType(), True),
            StructField("wind_speed", FloatType(), True),
            StructField("visibility", FloatType(), True),
            StructField("precipitation", FloatType(), True)
        ])
    
    def process_weather(self) -> None:
        """Process weather data and maintain current conditions."""
        try:
            # Create Kafka stream
            weather_stream = self.create_kafka_stream(
                Config.KAFKA_TOPICS["weather_data"],
                self.weather_schema
            )
            
            if weather_stream is None:
                return
            
            # Filter weather events
            weather_events = weather_stream.filter(col("event_type") == "weather_update")
            
            # Get latest weather for each location
            latest_weather = weather_events \
                .withWatermark("timestamp", "1 hour") \
                .groupBy(
                    col("location.latitude").alias("lat"),
                    col("location.longitude").alias("lon")
                ) \
                .agg(
                    spark_max("timestamp").alias("latest_timestamp"),
                    avg("temperature").alias("avg_temperature"),
                    avg("humidity").alias("avg_humidity"),
                    avg("wind_speed").alias("avg_wind_speed"),
                    avg("visibility").alias("avg_visibility"),
                    avg("precipitation").alias("avg_precipitation")
                ) \
                .select(
                    col("lat"),
                    col("lon"),
                    col("latest_timestamp"),
                    col("avg_temperature"),
                    col("avg_humidity"),
                    col("avg_wind_speed"),
                    col("avg_visibility"),
                    col("avg_precipitation")
                )
            
            # Write to console
            query = latest_weather \
                .writeStream \
                .outputMode("complete") \
                .format("console") \
                .option("truncate", "false") \
                .start()
            
            logger.info("Weather processing stream started")
            query.awaitTermination()
            
        except Exception as e:
            logger.error(f"Error in weather processing: {e}")


class StreamManager:
    """Manages all streaming processors."""
    
    def __init__(self):
        """Initialize stream manager."""
        self.processors = {}
        self.is_running = False
        
    def initialize_all_processors(self) -> bool:
        """
        Initialize all streaming processors.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            # Initialize processors
            self.processors['frames'] = FrameProcessor()
            self.processors['detections'] = DetectionProcessor()
            self.processors['behaviors'] = BehaviorProcessor()
            self.processors['alerts'] = SuspiciousActivityProcessor()
            self.processors['weather'] = WeatherProcessor()
            
            # Initialize Spark for all processors
            success_count = 0
            for name, processor in self.processors.items():
                if processor.initialize_spark():
                    success_count += 1
                    logger.info(f"Processor {name} initialized successfully")
                else:
                    logger.error(f"Failed to initialize processor {name}")
            
            self.is_running = success_count == len(self.processors)
            
            if self.is_running:
                logger.info("All streaming processors initialized successfully")
            else:
                logger.warning(f"Only {success_count}/{len(self.processors)} processors initialized")
            
            return self.is_running
            
        except Exception as e:
            logger.error(f"Error initializing processors: {e}")
            return False
    
    def start_all_streams(self) -> None:
        """Start all streaming processors."""
        if not self.is_running:
            logger.error("Processors not initialized")
            return
        
        logger.info("Starting all streaming processors...")
        
        # Start each processor in a separate thread
        import threading
        
        def run_processor(name: str, processor):
            try:
                logger.info(f"Starting processor: {name}")
                if name == 'frames':
                    processor.process_frames()
                elif name == 'detections':
                    processor.process_detections()
                elif name == 'behaviors':
                    processor.process_behaviors()
                elif name == 'alerts':
                    processor.process_alerts()
                elif name == 'weather':
                    processor.process_weather()
            except Exception as e:
                logger.error(f"Error in processor {name}: {e}")
        
        threads = []
        for name, processor in self.processors.items():
            thread = threading.Thread(target=run_processor, args=(name, processor))
            thread.daemon = True
            thread.start()
            threads.append(thread)
        
        # Wait for threads to complete (they won't unless interrupted)
        for thread in threads:
            thread.join()
    
    def stop_all_streams(self) -> None:
        """Stop all streaming processors."""
        for name, processor in self.processors.items():
            try:
                processor.stop_streaming()
                logger.info(f"Stopped processor: {name}")
            except Exception as e:
                logger.error(f"Error stopping processor {name}: {e}")
        
        self.processors.clear()
        self.is_running = False
        logger.info("All streaming processors stopped")
