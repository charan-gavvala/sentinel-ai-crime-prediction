"""Advanced graph building and analysis for HTCG."""

from typing import Dict, Any, List, Optional, Tuple
from loguru import logger
from datetime import datetime, timedelta
import math

from .neo4j_connection import Neo4jConnection, GraphBuilder
from ..config import Config
from ..utils import Timer, calculate_distance, get_time_slot, is_within_time_window


class HTCGGraphManager:
    """High-level manager for the Heterogeneous Temporal Crime Graph."""
    
    def __init__(self):
        """Initialize HTCG graph manager."""
        self.connection = Neo4jConnection()
        self.graph_builder = None
        self.is_initialized = False
        
    def initialize(self) -> bool:
        """
        Initialize the HTCG graph system.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            # Connect to Neo4j
            if not self.connection.connect():
                return False
            
            # Initialize graph builder
            self.graph_builder = GraphBuilder(self.connection)
            
            # Create schema
            from .neo4j_connection import HTCGSchemaManager
            schema_manager = HTCGSchemaManager(self.connection)
            if not schema_manager.initialize_schema():
                return False
            
            self.is_initialized = True
            logger.info("HTCG graph manager initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error initializing HTCG graph manager: {e}")
            return False
    
    def add_crime_event(self, event_data: Dict[str, Any]) -> Optional[str]:
        """
        Add a complete crime event to the graph.
        
        Args:
            event_data: Complete crime event data
            
        Returns:
            Crime event ID if successful, None otherwise
        """
        if not self.is_initialized:
            logger.error("HTCG graph manager not initialized")
            return None
        
        try:
            with Timer("Add Crime Event"):
                # Generate unique event ID
                event_id = f"crime_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{event_data.get('camera_id', 'unknown')}"
                event_data['id'] = event_id
                
                # Create CrimeEvent node
                crime_event_id = self.graph_builder.create_crime_event_node(event_data)
                if not crime_event_id:
                    return None
                
                # Create or get Location node
                location_data = event_data.get('location', {})
                if location_data:
                    location_id = self._get_or_create_location(location_data)
                    if location_id:
                        self.graph_builder.create_occurred_at_relationship(crime_event_id, location_id)
                
                # Create TimeSlot node
                timestamp = event_data.get('timestamp', datetime.now())
                timeslot_id = self.graph_builder.create_timeslot_node(timestamp)
                
                # Create or get Camera node
                camera_data = {
                    'id': event_data.get('camera_id', 'unknown'),
                    'latitude': location_data.get('latitude'),
                    'longitude': location_data.get('longitude')
                }
                camera_id = self._get_or_create_camera(camera_data)
                if camera_id:
                    self.graph_builder.create_observed_by_relationship(crime_event_id, camera_id)
                
                # Create WeatherState node if weather data available
                weather_data = event_data.get('weather')
                if weather_data:
                    weather_id = self.graph_builder.create_weather_state_node(weather_data)
                
                # Create temporal and spatial relationships
                self._create_temporal_relationships(crime_event_id, timestamp)
                self._create_spatial_relationships(location_id if location_data else None)
                
                # Update crime hotspots
                self._update_crime_hotspots(location_data, timestamp)
                
                logger.info(f"Added crime event {event_id} to HTCG graph")
                return event_id
                
        except Exception as e:
            logger.error(f"Error adding crime event to graph: {e}")
            return None
    
    def _get_or_create_location(self, location_data: Dict[str, Any]) -> Optional[str]:
        """Get existing location or create new one."""
        try:
            # Generate location ID from coordinates
            lat = location_data.get('latitude')
            lon = location_data.get('longitude')
            if not lat or not lon:
                return None
            
            # Round coordinates for consistent ID
            lat_rounded = round(lat, 6)
            lon_rounded = round(lon, 6)
            location_id = f"loc_{lat_rounded}_{lon_rounded}"
            
            location_data['id'] = location_id
            
            # Check if location exists
            query = """
            MATCH (l:Location {id: $id})
            RETURN l.id as id
            """
            result = self.connection.execute_query(query, {'id': location_id})
            
            if result:
                return result[0]['id']
            else:
                return self.graph_builder.create_location_node(location_data)
                
        except Exception as e:
            logger.error(f"Error getting/creating location: {e}")
            return None
    
    def _get_or_create_camera(self, camera_data: Dict[str, Any]) -> Optional[str]:
        """Get existing camera or create new one."""
        try:
            camera_id = camera_data.get('id')
            if not camera_id:
                return None
            
            # Check if camera exists
            query = """
            MATCH (c:Camera {id: $id})
            RETURN c.id as id
            """
            result = self.connection.execute_query(query, {'id': camera_id})
            
            if result:
                return result[0]['id']
            else:
                return self.graph_builder.create_camera_node(camera_data)
                
        except Exception as e:
            logger.error(f"Error getting/creating camera: {e}")
            return None
    
    def _create_temporal_relationships(self, crime_event_id: str, timestamp: datetime) -> None:
        """Create temporal relationships with nearby events."""
        try:
            # Find events within temporal window
            time_window = timedelta(hours=Config.GRAPH_SETTINGS["temporal_window_hours"])
            start_time = timestamp - time_window
            end_time = timestamp + time_window
            
            query = """
            MATCH (c:CrimeEvent {id: $crime_event_id})
            MATCH (other:CrimeEvent)
            WHERE other.id <> $crime_event_id
            AND other.timestamp >= datetime($start_time)
            AND other.timestamp <= datetime($end_time)
            WITH c, other, duration.between(other.timestamp, c.timestamp) AS time_diff
            WHERE abs(time_diff.hours) <= $temporal_window
            MERGE (c)-[r:TEMPORALLY_CLOSE]->(other)
            SET r.time_diff_hours = abs(time_diff.hours),
                r.created_at = datetime()
            """
            
            parameters = {
                'crime_event_id': crime_event_id,
                'start_time': start_time.isoformat(),
                'end_time': end_time.isoformat(),
                'temporal_window': Config.GRAPH_SETTINGS["temporal_window_hours"]
            }
            
            self.connection.execute_write_query(query, parameters)
            
        except Exception as e:
            logger.error(f"Error creating temporal relationships: {e}")
    
    def _create_spatial_relationships(self, location_id: Optional[str]) -> None:
        """Create spatial relationships with nearby locations."""
        if not location_id:
            return
        
        try:
            # Find locations within spatial radius
            spatial_radius = Config.GRAPH_SETTINGS["spatial_radius_meters"]
            
            query = """
            MATCH (l:Location {id: $location_id})
            MATCH (other:Location)
            WHERE other.id <> $location_id
            WITH l, other, point.distance(l.coordinates, other.coordinates) AS distance
            WHERE distance <= $spatial_radius
            MERGE (l)-[r:SPATIALLY_CLOSE]->(other)
            SET r.distance_meters = distance,
                r.created_at = datetime()
            """
            
            parameters = {
                'location_id': location_id,
                'spatial_radius': spatial_radius
            }
            
            self.connection.execute_write_query(query, parameters)
            
        except Exception as e:
            logger.error(f"Error creating spatial relationships: {e}")
    
    def _update_crime_hotspots(self, location_data: Optional[Dict[str, Any]], timestamp: datetime) -> None:
        """Update crime hotspots based on new event."""
        if not location_data:
            return
        
        try:
            lat = location_data.get('latitude')
            lon = location_data.get('longitude')
            if not lat or not lon:
                return
            
            # Find nearby hotspots
            spatial_radius = Config.GRAPH_SETTINGS["spatial_radius_meters"]
            
            query = """
            MATCH (h:CrimeHotspot)
            WITH h, point.distance(point($longitude, $latitude), h.coordinates) AS distance
            WHERE distance <= h.radius_meters
            SET h.crime_density = h.crime_density + 1,
                h.last_updated = datetime($timestamp)
            RETURN h.id as id
            """
            
            parameters = {
                'latitude': lat,
                'longitude': lon,
                'timestamp': timestamp.isoformat()
            }
            
            result = self.connection.execute_query(query, parameters)
            
            # If no nearby hotspot, create new one
            if not result:
                hotspot_id = f"hotspot_{lat}_{lon}_{timestamp.strftime('%Y%m%d')}"
                hotspot_data = {
                    'id': hotspot_id,
                    'center_latitude': lat,
                    'center_longitude': lon,
                    'crime_density': 1,
                    'risk_level': 'medium',
                    'last_updated': timestamp
                }
                self.graph_builder.create_crime_hotspot_node(hotspot_data)
            
        except Exception as e:
            logger.error(f"Error updating crime hotspots: {e}")
    
    def get_crime_prediction(self, location: Dict[str, Any], time_window_hours: int = 24) -> Dict[str, Any]:
        """
        Generate crime prediction for a location and time window.
        
        Args:
            location: Location coordinates (latitude, longitude)
            time_window_hours: Prediction time window in hours
            
        Returns:
            Prediction results
        """
        if not self.is_initialized:
            logger.error("HTCG graph manager not initialized")
            return {}
        
        try:
            lat = location.get('latitude')
            lon = location.get('longitude')
            if not lat or not lon:
                return {}
            
            with Timer("Crime Prediction"):
                # Get historical crime patterns
                historical_query = """
                MATCH (c:CrimeEvent)-[:OCCURRED_AT]->(l:Location)
                WHERE point.distance(point($longitude, $latitude), l.coordinates) <= $spatial_radius
                AND c.timestamp >= datetime($start_time)
                WITH c, l, point.distance(point($longitude, $latitude), l.coordinates) AS distance
                ORDER BY distance
                LIMIT 100
                RETURN collect({
                    crime_type: c.crime_type,
                    severity: c.severity,
                    timestamp: c.timestamp,
                    distance: distance,
                    hour_of_day: hour(c.timestamp),
                    day_of_week: dayOfWeek(c.timestamp)
                }) as historical_crimes
                """
                
                parameters = {
                    'latitude': lat,
                    'longitude': lon,
                    'spatial_radius': Config.GRAPH_SETTINGS["spatial_radius_meters"] * 2,
                    'start_time': (datetime.now() - timedelta(days=30)).isoformat()
                }
                
                result = self.connection.execute_query(historical_query, parameters)
                historical_crimes = result[0]['historical_crimes'] if result else []
                
                # Analyze patterns and generate prediction
                prediction = self._analyze_crime_patterns(historical_crimes, time_window_hours)
                
                # Get current environmental factors
                current_weather = self._get_current_weather(location)
                current_time_factors = self._get_time_factors()
                
                # Combine factors for final prediction
                final_prediction = self._combine_prediction_factors(
                    prediction, current_weather, current_time_factors
                )
                
                return final_prediction
                
        except Exception as e:
            logger.error(f"Error generating crime prediction: {e}")
            return {}
    
    def _analyze_crime_patterns(self, historical_crimes: List[Dict[str, Any]], time_window_hours: int) -> Dict[str, Any]:
        """Analyze historical crime patterns."""
        if not historical_crimes:
            return {'risk_level': 'low', 'confidence': 0.0, 'crime_types': []}
        
        try:
            # Count crime types
            crime_type_counts = {}
            severity_counts = {'low': 0, 'medium': 0, 'high': 0, 'critical': 0}
            hourly_distribution = {}
            daily_distribution = {}
            
            for crime in historical_crimes:
                crime_type = crime.get('crime_type', 'unknown')
                severity = crime.get('severity', 'low')
                hour = crime.get('hour_of_day', 0)
                day = crime.get('day_of_week', 'Monday')
                
                crime_type_counts[crime_type] = crime_type_counts.get(crime_type, 0) + 1
                severity_counts[severity] = severity_counts.get(severity, 0) + 1
                hourly_distribution[hour] = hourly_distribution.get(hour, 0) + 1
                daily_distribution[day] = daily_distribution.get(day, 0) + 1
            
            # Calculate risk level
            total_crimes = len(historical_crimes)
            high_severity_ratio = (severity_counts.get('high', 0) + severity_counts.get('critical', 0)) / total_crimes
            
            if high_severity_ratio > 0.3 or total_crimes > 20:
                risk_level = 'high'
            elif high_severity_ratio > 0.1 or total_crimes > 10:
                risk_level = 'medium'
            else:
                risk_level = 'low'
            
            # Get most likely crime types
            sorted_crimes = sorted(crime_type_counts.items(), key=lambda x: x[1], reverse=True)
            top_crime_types = [crime_type for crime_type, count in sorted_crimes[:3]]
            
            return {
                'risk_level': risk_level,
                'confidence': min(total_crimes / 50, 1.0),  # Confidence based on data volume
                'crime_types': top_crime_types,
                'historical_count': total_crimes,
                'severity_distribution': severity_counts,
                'hourly_pattern': hourly_distribution,
                'daily_pattern': daily_distribution
            }
            
        except Exception as e:
            logger.error(f"Error analyzing crime patterns: {e}")
            return {'risk_level': 'low', 'confidence': 0.0, 'crime_types': []}
    
    def _get_current_weather(self, location: Dict[str, Any]) -> Dict[str, Any]:
        """Get current weather conditions for location."""
        try:
            query = """
            MATCH (w:WeatherState)
            WHERE point.distance(point($longitude, $latitude), w.location) <= 1000
            ORDER BY w.timestamp DESC
            LIMIT 1
            RETURN {
                temperature: w.temperature,
                condition: w.condition,
                humidity: w.humidity,
                wind_speed: w.wind_speed,
                visibility: w.visibility
            } as weather
            """
            
            parameters = {
                'latitude': location.get('latitude'),
                'longitude': location.get('longitude')
            }
            
            result = self.connection.execute_query(query, parameters)
            return result[0]['weather'] if result else {}
            
        except Exception as e:
            logger.error(f"Error getting current weather: {e}")
            return {}
    
    def _get_time_factors(self) -> Dict[str, Any]:
        """Get current time-based factors."""
        now = datetime.now()
        return {
            'hour_of_day': now.hour,
            'day_of_week': now.strftime('%A'),
            'month': now.month,
            'is_weekend': now.weekday() >= 5,
            'is_night': now.hour < 6 or now.hour > 22
        }
    
    def _combine_prediction_factors(self, base_prediction: Dict[str, Any], 
                                   weather: Dict[str, Any], time_factors: Dict[str, Any]) -> Dict[str, Any]:
        """Combine multiple factors for final prediction."""
        try:
            # Adjust risk based on time factors
            time_multiplier = 1.0
            if time_factors.get('is_night'):
                time_multiplier *= 1.3
            if time_factors.get('is_weekend'):
                time_multiplier *= 1.1
            
            # Adjust risk based on weather
            weather_multiplier = 1.0
            weather_condition = weather.get('condition', '').lower()
            if weather_condition in ['rain', 'snow', 'fog']:
                weather_multiplier *= 0.8  # Lower crime in bad weather
            elif weather_condition in ['clear', 'sunny']:
                weather_multiplier *= 1.1
            
            # Calculate final risk
            base_risk = {'low': 0.2, 'medium': 0.5, 'high': 0.8}[base_prediction.get('risk_level', 'low')]
            final_risk = base_risk * time_multiplier * weather_multiplier
            
            # Determine final risk level
            if final_risk >= 0.7:
                final_risk_level = 'high'
            elif final_risk >= 0.4:
                final_risk_level = 'medium'
            else:
                final_risk_level = 'low'
            
            return {
                'risk_level': final_risk_level,
                'risk_score': final_risk,
                'confidence': base_prediction.get('confidence', 0.0),
                'predicted_crime_types': base_prediction.get('crime_types', []),
                'factors': {
                    'historical_pattern': base_prediction,
                    'weather_conditions': weather,
                    'time_factors': time_factors,
                    'multipliers': {
                        'time': time_multiplier,
                        'weather': weather_multiplier
                    }
                },
                'prediction_timestamp': datetime.now()
            }
            
        except Exception as e:
            logger.error(f"Error combining prediction factors: {e}")
            return {'risk_level': 'low', 'confidence': 0.0, 'crime_types': []}
    
    def get_graph_statistics(self) -> Dict[str, Any]:
        """Get comprehensive graph statistics."""
        if not self.is_initialized:
            return {}
        
        try:
            stats_query = """
            MATCH (c:CrimeEvent)
            WITH count(c) as total_crimes
            MATCH (l:Location)
            WITH total_crimes, count(l) as total_locations
            MATCH (cam:Camera)
            WITH total_crimes, total_locations, count(cam) as total_cameras
            MATCH (h:CrimeHotspot)
            WITH total_crimes, total_locations, total_cameras, count(h) as total_hotspots
            MATCH (w:WeatherState)
            WITH total_crimes, total_locations, total_cameras, total_hotspots, count(w) as total_weather_states
            MATCH ()-[r]->()
            WITH total_crimes, total_locations, total_cameras, total_hotspots, total_weather_states, count(r) as total_relationships
            RETURN {
                total_crimes: total_crimes,
                total_locations: total_locations,
                total_cameras: total_cameras,
                total_hotspots: total_hotspots,
                total_weather_states: total_weather_states,
                total_relationships: total_relationships,
                node_types: {
                    CrimeEvent: total_crimes,
                    Location: total_locations,
                    Camera: total_cameras,
                    CrimeHotspot: total_hotspots,
                    WeatherState: total_weather_states
                }
            } as stats
            """
            
            result = self.connection.execute_query(stats_query)
            return result[0]['stats'] if result else {}
            
        except Exception as e:
            logger.error(f"Error getting graph statistics: {e}")
            return {}
    
    def close(self) -> None:
        """Close HTCG graph manager."""
        if self.connection:
            self.connection.close()
        self.is_initialized = False
        logger.info("HTCG graph manager closed")
