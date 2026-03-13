"""Neo4j connection and database management for HTCG graph."""

from typing import Dict, Any, List, Optional, Tuple
from loguru import logger
from datetime import datetime
from neo4j import GraphDatabase, Driver, Session
from neo4j.exceptions import Neo4jError

from ..config import Config
from ..utils import Timer, format_timestamp


class Neo4jConnection:
    """Manages Neo4j database connection and operations."""
    
    def __init__(self):
        """Initialize Neo4j connection."""
        self.uri = Config.NEO4J_URI
        self.auth = Config.NEO4J_AUTH
        self.driver = None
        self.is_connected = False
        
    def connect(self) -> bool:
        """
        Connect to Neo4j database.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            self.driver = GraphDatabase.driver(self.uri, auth=self.auth)
            
            # Test connection
            with self.driver.session() as session:
                result = session.run("RETURN 1")
                result.single()
            
            self.is_connected = True
            logger.info("Connected to Neo4j database successfully")
            return True
            
        except Neo4jError as e:
            logger.error(f"Neo4j connection error: {e}")
            return False
        except Exception as e:
            logger.error(f"Error connecting to Neo4j: {e}")
            return False
    
    def close(self) -> None:
        """Close Neo4j connection."""
        if self.driver:
            self.driver.close()
            self.is_connected = False
            logger.info("Neo4j connection closed")
    
    def get_session(self) -> Optional[Session]:
        """
        Get a database session.
        
        Returns:
            Neo4j session or None if not connected
        """
        if not self.is_connected or not self.driver:
            logger.error("Neo4j not connected")
            return None
        
        return self.driver.session()
    
    def execute_query(self, query: str, parameters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Execute a Cypher query.
        
        Args:
            query: Cypher query string
            parameters: Optional query parameters
            
        Returns:
            List of result records
        """
        session = self.get_session()
        if not session:
            return []
        
        try:
            result = session.run(query, parameters or {})
            return [record.data() for record in result]
            
        except Neo4jError as e:
            logger.error(f"Neo4j query error: {e}")
            return []
        except Exception as e:
            logger.error(f"Error executing query: {e}")
            return []
        finally:
            session.close()
    
    def execute_write_query(self, query: str, parameters: Optional[Dict[str, Any]] = None) -> bool:
        """
        Execute a write query.
        
        Args:
            query: Cypher query string
            parameters: Optional query parameters
            
        Returns:
            True if successful, False otherwise
        """
        session = self.get_session()
        if not session:
            return False
        
        try:
            session.run(query, parameters or {})
            session.commit()
            return True
            
        except Neo4jError as e:
            logger.error(f"Neo4j write query error: {e}")
            session.rollback()
            return False
        except Exception as e:
            logger.error(f"Error executing write query: {e}")
            session.rollback()
            return False
        finally:
            session.close()


class HTCGSchemaManager:
    """Manages the Heterogeneous Temporal Crime Graph (HTCG) schema."""
    
    def __init__(self, connection: Neo4jConnection):
        """
        Initialize schema manager.
        
        Args:
            connection: Neo4j connection instance
        """
        self.connection = connection
        self.node_types = Config.GRAPH_SETTINGS["node_types"]
        self.edge_types = Config.GRAPH_SETTINGS["edge_types"]
        
    def create_constraints(self) -> bool:
        """
        Create database constraints for node types.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            constraints = [
                # CrimeEvent constraints
                "CREATE CONSTRAINT IF NOT EXISTS FOR (c:CrimeEvent) REQUIRE c.id IS UNIQUE",
                "CREATE CONSTRAINT IF NOT EXISTS FOR (c:CrimeEvent) REQUIRE c.timestamp IS NOT NULL",
                
                # Location constraints
                "CREATE CONSTRAINT IF NOT EXISTS FOR (l:Location) REQUIRE l.id IS UNIQUE",
                "CREATE CONSTRAINT IF NOT EXISTS FOR (l:Location) REQUIRE l.latitude IS NOT NULL",
                "CREATE CONSTRAINT IF NOT EXISTS FOR (l:Location) REQUIRE l.longitude IS NOT NULL",
                
                # TimeSlot constraints
                "CREATE CONSTRAINT IF NOT EXISTS FOR (t:TimeSlot) REQUIRE t.id IS UNIQUE",
                "CREATE CONSTRAINT IF NOT EXISTS FOR (t:TimeSlot) REQUIRE t.start_time IS NOT NULL",
                
                # Camera constraints
                "CREATE CONSTRAINT IF NOT EXISTS FOR (c:Camera) REQUIRE c.id IS UNIQUE",
                
                # WeatherState constraints
                "CREATE CONSTRAINT IF NOT EXISTS FOR (w:WeatherState) REQUIRE w.id IS UNIQUE",
                
                # CrimeHotspot constraints
                "CREATE CONSTRAINT IF NOT EXISTS FOR (h:CrimeHotspot) REQUIRE h.id IS UNIQUE"
            ]
            
            for constraint in constraints:
                if not self.connection.execute_write_query(constraint):
                    logger.error(f"Failed to create constraint: {constraint}")
                    return False
            
            logger.info("All database constraints created successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error creating constraints: {e}")
            return False
    
    def create_indexes(self) -> bool:
        """
        Create database indexes for performance optimization.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            indexes = [
                # CrimeEvent indexes
                "CREATE INDEX IF NOT EXISTS FOR (c:CrimeEvent) ON (c.crime_type)",
                "CREATE INDEX IF NOT EXISTS FOR (c:CrimeEvent) ON (c.severity)",
                "CREATE INDEX IF NOT EXISTS FOR (c:CrimeEvent) ON (c.timestamp)",
                
                # Location indexes
                "CREATE INDEX IF NOT EXISTS FOR (l:Location) ON (l.neighborhood)",
                "CREATE INDEX IF NOT EXISTS FOR (l:Location) ON (l.district)",
                
                # TimeSlot indexes
                "CREATE INDEX IF NOT EXISTS FOR (t:TimeSlot) ON (t.hour_of_day)",
                "CREATE INDEX IF NOT EXISTS FOR (t:TimeSlot) ON (t.day_of_week)",
                
                # WeatherState indexes
                "CREATE INDEX IF NOT EXISTS FOR (w:WeatherState) ON (w.condition)",
                "CREATE INDEX IF NOT EXISTS FOR (w:WeatherState) ON (w.temperature)",
                
                # Spatial indexes
                "CREATE POINT INDEX IF NOT EXISTS FOR (l:Location) ON (l.coordinates)"
            ]
            
            for index in indexes:
                if not self.connection.execute_write_query(index):
                    logger.error(f"Failed to create index: {index}")
                    return False
            
            logger.info("All database indexes created successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error creating indexes: {e}")
            return False
    
    def initialize_schema(self) -> bool:
        """
        Initialize the complete HTCG schema.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            with Timer("HTCG Schema Initialization"):
                # Create constraints
                if not self.create_constraints():
                    return False
                
                # Create indexes
                if not self.create_indexes():
                    return False
                
                logger.info("HTCG schema initialized successfully")
                return True
                
        except Exception as e:
            logger.error(f"Error initializing HTCG schema: {e}")
            return False


class GraphBuilder:
    """Builds and manages the HTCG graph."""
    
    def __init__(self, connection: Neo4jConnection):
        """
        Initialize graph builder.
        
        Args:
            connection: Neo4j connection instance
        """
        self.connection = connection
        self.temporal_window = Config.GRAPH_SETTINGS["temporal_window_hours"]
        self.spatial_radius = Config.GRAPH_SETTINGS["spatial_radius_meters"]
    
    def create_crime_event_node(self, event_data: Dict[str, Any]) -> Optional[str]:
        """
        Create a CrimeEvent node.
        
        Args:
            event_data: Crime event data
            
        Returns:
            Node ID if successful, None otherwise
        """
        try:
            query = """
            CREATE (c:CrimeEvent {
                id: $id,
                timestamp: datetime($timestamp),
                crime_type: $crime_type,
                severity: $severity,
                description: $description,
                confidence: $confidence,
                camera_id: $camera_id,
                person_count: $person_count,
                high_risk_objects: $high_risk_objects,
                created_at: datetime()
            })
            RETURN c.id as id
            """
            
            parameters = {
                'id': event_data.get('id'),
                'timestamp': event_data.get('timestamp'),
                'crime_type': event_data.get('crime_type', 'unknown'),
                'severity': event_data.get('severity', 'low'),
                'description': event_data.get('description', ''),
                'confidence': event_data.get('confidence', 0.0),
                'camera_id': event_data.get('camera_id'),
                'person_count': event_data.get('person_count', 0),
                'high_risk_objects': event_data.get('high_risk_objects', [])
            }
            
            result = self.connection.execute_query(query, parameters)
            return result[0]['id'] if result else None
            
        except Exception as e:
            logger.error(f"Error creating crime event node: {e}")
            return None
    
    def create_location_node(self, location_data: Dict[str, Any]) -> Optional[str]:
        """
        Create a Location node.
        
        Args:
            location_data: Location data
            
        Returns:
            Node ID if successful, None otherwise
        """
        try:
            query = """
            CREATE (l:Location {
                id: $id,
                latitude: $latitude,
                longitude: $longitude,
                address: $address,
                neighborhood: $neighborhood,
                district: $district,
                coordinates: point($longitude, $latitude),
                created_at: datetime()
            })
            RETURN l.id as id
            """
            
            parameters = {
                'id': location_data.get('id'),
                'latitude': location_data.get('latitude'),
                'longitude': location_data.get('longitude'),
                'address': location_data.get('address', ''),
                'neighborhood': location_data.get('neighborhood', ''),
                'district': location_data.get('district', '')
            }
            
            result = self.connection.execute_query(query, parameters)
            return result[0]['id'] if result else None
            
        except Exception as e:
            logger.error(f"Error creating location node: {e}")
            return None
    
    def create_timeslot_node(self, timestamp: datetime) -> Optional[str]:
        """
        Create a TimeSlot node.
        
        Args:
            timestamp: Timestamp for the time slot
            
        Returns:
            Node ID if successful, None otherwise
        """
        try:
            # Calculate time slot properties
            hour_of_day = timestamp.hour
            day_of_week = timestamp.strftime('%A')
            month = timestamp.month
            year = timestamp.year
            
            # Create 30-minute time slot ID
            slot_minutes = (timestamp.minute // 30) * 30
            slot_id = f"{year}_{month}_{timestamp.day}_{hour_of_day:02d}_{slot_minutes:02d}"
            
            slot_start = timestamp.replace(minute=slot_minutes, second=0, microsecond=0)
            slot_end = slot_start.replace(minute=slot_minutes + 30)
            
            query = """
            MERGE (t:TimeSlot {id: $id})
            ON CREATE SET 
                t.start_time = datetime($start_time),
                t.end_time = datetime($end_time),
                t.hour_of_day = $hour_of_day,
                t.day_of_week = $day_of_week,
                t.month = $month,
                t.year = $year,
                t.created_at = datetime()
            RETURN t.id as id
            """
            
            parameters = {
                'id': slot_id,
                'start_time': slot_start.isoformat(),
                'end_time': slot_end.isoformat(),
                'hour_of_day': hour_of_day,
                'day_of_week': day_of_week,
                'month': month,
                'year': year
            }
            
            result = self.connection.execute_query(query, parameters)
            return result[0]['id'] if result else None
            
        except Exception as e:
            logger.error(f"Error creating timeslot node: {e}")
            return None
    
    def create_camera_node(self, camera_data: Dict[str, Any]) -> Optional[str]:
        """
        Create a Camera node.
        
        Args:
            camera_data: Camera data
            
        Returns:
            Node ID if successful, None otherwise
        """
        try:
            query = """
            MERGE (c:Camera {id: $id})
            ON CREATE SET 
                c.name: $name,
                c.latitude: $latitude,
                c.longitude: $longitude,
                c.coordinates: point($longitude, $latitude),
                c.resolution: $resolution,
                c.frame_rate: $frame_rate,
                c.status: $status,
                c.created_at: datetime()
            RETURN c.id as id
            """
            
            parameters = {
                'id': camera_data.get('id'),
                'name': camera_data.get('name', camera_data.get('id')),
                'latitude': camera_data.get('latitude'),
                'longitude': camera_data.get('longitude'),
                'resolution': camera_data.get('resolution', ''),
                'frame_rate': camera_data.get('frame_rate', 0),
                'status': camera_data.get('status', 'active')
            }
            
            result = self.connection.execute_query(query, parameters)
            return result[0]['id'] if result else None
            
        except Exception as e:
            logger.error(f"Error creating camera node: {e}")
            return None
    
    def create_weather_state_node(self, weather_data: Dict[str, Any]) -> Optional[str]:
        """
        Create a WeatherState node.
        
        Args:
            weather_data: Weather data
            
        Returns:
            Node ID if successful, None otherwise
        """
        try:
            # Create weather state ID based on conditions
            condition = weather_data.get('weather_condition', 'unknown')
            temp_range = self._get_temperature_range(weather_data.get('temperature', 0))
            weather_id = f"{condition}_{temp_range}_{weather_data.get('timestamp', datetime.now()).strftime('%Y%m%d%H')}"
            
            query = """
            MERGE (w:WeatherState {id: $id})
            ON CREATE SET 
                w.timestamp: datetime($timestamp),
                w.temperature: $temperature,
                w.humidity: $humidity,
                w.condition: $condition,
                w.wind_speed: $wind_speed,
                w.visibility: $visibility,
                w.precipitation: $precipitation,
                w.location: point($longitude, $latitude),
                w.created_at: datetime()
            RETURN w.id as id
            """
            
            parameters = {
                'id': weather_id,
                'timestamp': weather_data.get('timestamp', datetime.now()).isoformat(),
                'temperature': weather_data.get('temperature', 0),
                'humidity': weather_data.get('humidity', 0),
                'condition': condition,
                'wind_speed': weather_data.get('wind_speed', 0),
                'visibility': weather_data.get('visibility', 0),
                'precipitation': weather_data.get('precipitation', 0),
                'latitude': weather_data.get('location', {}).get('latitude', 0),
                'longitude': weather_data.get('location', {}).get('longitude', 0)
            }
            
            result = self.connection.execute_query(query, parameters)
            return result[0]['id'] if result else None
            
        except Exception as e:
            logger.error(f"Error creating weather state node: {e}")
            return None
    
    def _get_temperature_range(self, temperature: float) -> str:
        """Get temperature range category."""
        if temperature < 0:
            return "freezing"
        elif temperature < 10:
            return "cold"
        elif temperature < 20:
            return "cool"
        elif temperature < 30:
            return "warm"
        else:
            return "hot"
    
    def create_crime_hotspot_node(self, hotspot_data: Dict[str, Any]) -> Optional[str]:
        """
        Create a CrimeHotspot node.
        
        Args:
            hotspot_data: Hotspot data
            
        Returns:
            Node ID if successful, None otherwise
        """
        try:
            query = """
            MERGE (h:CrimeHotspot {id: $id})
            ON CREATE SET 
                h.center_latitude: $center_latitude,
                h.center_longitude: $center_longitude,
                h.radius_meters: $radius_meters,
                h.coordinates: point($center_longitude, $center_latitude),
                h.crime_density: $crime_density,
                h.risk_level: $risk_level,
                h.last_updated: datetime($last_updated),
                h.created_at: datetime()
            RETURN h.id as id
            """
            
            parameters = {
                'id': hotspot_data.get('id'),
                'center_latitude': hotspot_data.get('center_latitude'),
                'center_longitude': hotspot_data.get('center_longitude'),
                'radius_meters': hotspot_data.get('radius_meters', self.spatial_radius),
                'crime_density': hotspot_data.get('crime_density', 0.0),
                'risk_level': hotspot_data.get('risk_level', 'low'),
                'last_updated': hotspot_data.get('last_updated', datetime.now()).isoformat()
            }
            
            result = self.connection.execute_query(query, parameters)
            return result[0]['id'] if result else None
            
        except Exception as e:
            logger.error(f"Error creating crime hotspot node: {e}")
            return None
    
    def create_occurred_at_relationship(self, crime_event_id: str, location_id: str) -> bool:
        """
        Create OCCURRED_AT relationship between CrimeEvent and Location.
        
        Args:
            crime_event_id: Crime event node ID
            location_id: Location node ID
            
        Returns:
            True if successful, False otherwise
        """
        try:
            query = """
            MATCH (c:CrimeEvent {id: $crime_event_id})
            MATCH (l:Location {id: $location_id})
            MERGE (c)-[r:OCCURRED_AT]->(l)
            SET r.created_at = datetime()
            RETURN r
            """
            
            parameters = {
                'crime_event_id': crime_event_id,
                'location_id': location_id
            }
            
            return self.connection.execute_write_query(query, parameters)
            
        except Exception as e:
            logger.error(f"Error creating OCCURRED_AT relationship: {e}")
            return False
    
    def create_temporally_close_relationship(self, event1_id: str, event2_id: str, time_diff_hours: float) -> bool:
        """
        Create TEMPORALLY_CLOSE relationship between two CrimeEvents.
        
        Args:
            event1_id: First crime event ID
            event2_id: Second crime event ID
            time_diff_hours: Time difference in hours
            
        Returns:
            True if successful, False otherwise
        """
        try:
            query = """
            MATCH (c1:CrimeEvent {id: $event1_id})
            MATCH (c2:CrimeEvent {id: $event2_id})
            MERGE (c1)-[r:TEMPORALLY_CLOSE]->(c2)
            SET r.time_diff_hours = $time_diff_hours,
                r.created_at = datetime()
            RETURN r
            """
            
            parameters = {
                'event1_id': event1_id,
                'event2_id': event2_id,
                'time_diff_hours': time_diff_hours
            }
            
            return self.connection.execute_write_query(query, parameters)
            
        except Exception as e:
            logger.error(f"Error creating TEMPORALLY_CLOSE relationship: {e}")
            return False
    
    def create_spatially_close_relationship(self, location1_id: str, location2_id: str, distance_meters: float) -> bool:
        """
        Create SPATIALLY_CLOSE relationship between two Locations.
        
        Args:
            location1_id: First location ID
            location2_id: Second location ID
            distance_meters: Distance in meters
            
        Returns:
            True if successful, False otherwise
        """
        try:
            query = """
            MATCH (l1:Location {id: $location1_id})
            MATCH (l2:Location {id: $location2_id})
            MERGE (l1)-[r:SPATIALLY_CLOSE]->(l2)
            SET r.distance_meters = $distance_meters,
                r.created_at = datetime()
            RETURN r
            """
            
            parameters = {
                'location1_id': location1_id,
                'location2_id': location2_id,
                'distance_meters': distance_meters
            }
            
            return self.connection.execute_write_query(query, parameters)
            
        except Exception as e:
            logger.error(f"Error creating SPATIALLY_CLOSE relationship: {e}")
            return False
    
    def create_observed_by_relationship(self, crime_event_id: str, camera_id: str) -> bool:
        """
        Create OBSERVED_BY relationship between CrimeEvent and Camera.
        
        Args:
            crime_event_id: Crime event ID
            camera_id: Camera ID
            
        Returns:
            True if successful, False otherwise
        """
        try:
            query = """
            MATCH (c:CrimeEvent {id: $crime_event_id})
            MATCH (cam:Camera {id: $camera_id})
            MERGE (c)-[r:OBSERVED_BY]->(cam)
            SET r.created_at = datetime()
            RETURN r
            """
            
            parameters = {
                'crime_event_id': crime_event_id,
                'camera_id': camera_id
            }
            
            return self.connection.execute_write_query(query, parameters)
            
        except Exception as e:
            logger.error(f"Error creating OBSERVED_BY relationship: {e}")
            return False
