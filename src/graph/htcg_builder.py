"""Heterogeneous Temporal Crime Graph (HTCG) builder for Neo4j."""

from typing import Dict, Any, List, Optional, Tuple
from neo4j import GraphDatabase
from loguru import logger
from datetime import datetime, timedelta
import math

from ..config import Config
from ..utils import Timer, calculate_distance


class GraphBuilder:
    """Manages the Heterogeneous Temporal Crime Graph (HTCG) in Neo4j."""
    
    def __init__(self, uri: str = 'bolt://localhost:7687', 
                 user: str = 'neo4j', password: str = 'crimepred2024'):
        """
        Initialize GraphBuilder with Neo4j connection.
        
        Args:
            uri: Neo4j bolt URI
            user: Neo4j username
            password: Neo4j password
        """
        self.uri = uri
        self.user = user
        self.password = password
        self.driver = None
        self._connect()
    
    def _connect(self) -> None:
        """Connect to Neo4j database."""
        try:
            self.driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
            # Test connection
            with self.driver.session() as session:
                session.run("RETURN 1")
            logger.info(f"Connected to Neo4j at {self.uri}")
        except Exception as e:
            logger.error(f"Failed to connect to Neo4j: {e}")
            raise
    
    def create_schema(self) -> None:
        """
        Create database schema with constraints and indexes.
        Runs as idempotent Cypher using IF NOT EXISTS.
        """
        try:
            with Timer("Schema Creation"):
                with self.driver.session() as session:
                    # Create constraints
                    constraints = [
                        # CrimeEvent constraints
                        "CREATE CONSTRAINT crime_event_id IF NOT EXISTS FOR (c:CrimeEvent) REQUIRE c.event_id IS UNIQUE",
                        # Location constraints  
                        "CREATE CONSTRAINT location_zone_id IF NOT EXISTS FOR (l:Location) REQUIRE l.zone_id IS UNIQUE",
                        # Camera constraints
                        "CREATE CONSTRAINT camera_id IF NOT EXISTS FOR (c:Camera) REQUIRE c.camera_id IS UNIQUE"
                    ]
                    
                    for constraint in constraints:
                        try:
                            session.run(constraint)
                            logger.debug(f"Created constraint: {constraint}")
                        except Exception as e:
                            logger.warning(f"Constraint may already exist: {e}")
                    
                    # Create indexes
                    indexes = [
                        # CrimeEvent indexes
                        "CREATE INDEX crime_event_timestamp IF NOT EXISTS FOR (c:CrimeEvent) ON (c.timestamp)",
                        # Location indexes
                        "CREATE INDEX location_lat_lon IF NOT EXISTS FOR (l:Location) ON (l.latitude, l.longitude)",
                        # Spatial index
                        "CREATE POINT INDEX location_coordinates IF NOT EXISTS FOR (l:Location) ON (l.coordinates)",
                        # TimeSlot indexes
                        "CREATE INDEX timeslot_hour_day IF NOT EXISTS FOR (t:TimeSlot) ON (t.hour_of_day, t.day_of_week)"
                    ]
                    
                    for index in indexes:
                        try:
                            session.run(index)
                            logger.debug(f"Created index: {index}")
                        except Exception as e:
                            logger.warning(f"Index may already exist: {e}")
                    
                    logger.info("Schema creation completed")
                    
        except Exception as e:
            logger.error(f"Error creating schema: {e}")
            raise
    
    def add_crime_event(self, event: Dict[str, Any]) -> str:
        """
        Add a crime event to the graph.
        
        Args:
            event: Event dict with crime_type, severity, timestamp, lat, lon
            
        Returns:
            Event ID
        """
        try:
            with self.driver.session() as session:
                # Generate event ID if not provided
                event_id = event.get('event_id', f"crime_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
                
                # Create CrimeEvent node
                # Cypher: Create CrimeEvent with properties
                crime_query = """
                MERGE (c:CrimeEvent {event_id: $event_id})
                SET c.crime_type = $crime_type,
                    c.severity = $severity,
                    c.timestamp = datetime($timestamp),
                    c.latitude = $latitude,
                    c.longitude = $longitude,
                    c.created_at = datetime()
                RETURN c.event_id as event_id
                """
                
                crime_params = {
                    'event_id': event_id,
                    'crime_type': event.get('crime_type', 'unknown'),
                    'severity': event.get('severity', 'low'),
                    'timestamp': event.get('timestamp', datetime.now().isoformat()),
                    'latitude': event.get('latitude'),
                    'longitude': event.get('longitude')
                }
                
                result = session.run(crime_query, crime_params)
                
                # Create or merge Location node for the zone
                # Cypher: Create Location with zone_id based on rounded coordinates
                zone_id = f"{round(event.get('latitude', 0), 3)}_{round(event.get('longitude', 0), 3)}"
                
                location_query = """
                MERGE (l:Location {zone_id: $zone_id})
                SET l.latitude = $latitude,
                    l.longitude = $longitude,
                    l.coordinates = point($longitude, $latitude),
                    l.created_at = datetime()
                RETURN l.zone_id as zone_id
                """
                
                location_params = {
                    'zone_id': zone_id,
                    'latitude': event.get('latitude'),
                    'longitude': event.get('longitude')
                }
                
                session.run(location_query, location_params)
                
                # Create OCCURRED_AT relationship between CrimeEvent and Location
                # Cypher: Create relationship
                occurred_at_query = """
                MATCH (c:CrimeEvent {event_id: $event_id})
                MATCH (l:Location {zone_id: $zone_id})
                MERGE (c)-[r:OCCURRED_AT]->(l)
                SET r.created_at = datetime()
                """
                
                session.run(occurred_at_query, {'event_id': event_id, 'zone_id': zone_id})
                
                # Create or merge TimeSlot node
                timestamp = datetime.fromisoformat(event.get('timestamp', datetime.now().isoformat()))
                hour_of_day = timestamp.hour
                day_of_week = timestamp.strftime('%A')
                timeslot_id = f"timeslot_{hour_of_day}_{day_of_week}"
                
                timeslot_query = """
                MERGE (t:TimeSlot {timeslot_id: $timeslot_id})
                SET t.hour_of_day = $hour_of_day,
                    t.day_of_week = $day_of_week,
                    t.created_at = datetime()
                RETURN t.timeslot_id as timeslot_id
                """
                
                session.run(timeslot_query, {
                    'timeslot_id': timeslot_id,
                    'hour_of_day': hour_of_day,
                    'day_of_week': day_of_week
                })
                
                # Create OCCURRED_DURING relationship
                # Cypher: Create temporal relationship
                occurred_during_query = """
                MATCH (c:CrimeEvent {event_id: $event_id})
                MATCH (t:TimeSlot {timeslot_id: $timeslot_id})
                MERGE (c)-[r:OCCURRED_DURING]->(t)
                SET r.created_at = datetime()
                """
                
                session.run(occurred_during_query, {
                    'event_id': event_id,
                    'timeslot_id': timeslot_id
                })
                
                logger.info(f"Added crime event {event_id}")
                return event_id
                
        except Exception as e:
            logger.error(f"Error adding crime event: {e}")
            raise
    
    def add_camera_event(self, camera_event: Dict[str, Any]) -> None:
        """
        Add a camera observation event.
        
        Args:
            camera_event: Camera event with behavior_score and detections
        """
        try:
            with self.driver.session() as session:
                camera_id = camera_event.get('camera_id')
                behavior_score = camera_event.get('behavior_score', 0.0)
                
                # Create or update Camera node
                # Cypher: Create or update Camera with current status
                camera_query = """
                MERGE (c:Camera {camera_id: $camera_id})
                SET c.latitude = $latitude,
                    c.longitude = $longitude,
                    c.coordinates = point($longitude, $latitude),
                    c.status = $status,
                    c.last_seen = datetime($timestamp),
                    c.updated_at = datetime()
                RETURN c.camera_id as camera_id
                """
                
                camera_params = {
                    'camera_id': camera_id,
                    'latitude': camera_event.get('latitude'),
                    'longitude': camera_event.get('longitude'),
                    'status': 'active',
                    'timestamp': camera_event.get('timestamp', datetime.now().isoformat())
                }
                
                session.run(camera_query, camera_params)
                
                # If behavior_score > 0.5: create CrimeEvent node (suspected event)
                if behavior_score > 0.5:
                    suspected_event = {
                        'event_id': f"suspected_{camera_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                        'crime_type': 'suspicious_activity',
                        'severity': 'medium' if behavior_score < 0.8 else 'high',
                        'timestamp': camera_event.get('timestamp'),
                        'latitude': camera_event.get('latitude'),
                        'longitude': camera_event.get('longitude')
                    }
                    
                    self.add_crime_event(suspected_event)
                    
                    # Create OBSERVED_BY edge between CrimeEvent and Camera
                    # Cypher: Create observation relationship
                    observed_by_query = """
                    MATCH (c:CrimeEvent {event_id: $event_id})
                    MATCH (cam:Camera {camera_id: $camera_id})
                    MERGE (c)-[r:OBSERVED_BY]->(cam)
                    SET r.behavior_score = $behavior_score,
                        r.detection_count = $detection_count,
                        r.created_at = datetime()
                    """
                    
                    session.run(observed_by_query, {
                        'event_id': suspected_event['event_id'],
                        'camera_id': camera_id,
                        'behavior_score': behavior_score,
                        'detection_count': camera_event.get('detection_count', 0)
                    })
                
                # Create CAMERA_COVERS edge between Camera and Location
                # Cypher: Create spatial coverage relationship
                covers_query = """
                MATCH (cam:Camera {camera_id: $camera_id})
                MATCH (l:Location)
                WHERE point.distance(cam.coordinates, l.coordinates) <= $coverage_radius
                MERGE (cam)-[r:CAMERA_COVERS]->(l)
                SET r.coverage_radius = $coverage_radius,
                    r.created_at = datetime()
                """
                
                session.run(covers_query, {
                    'camera_id': camera_id,
                    'coverage_radius': 100.0  # 100 meters coverage radius
                })
                
                logger.info(f"Added camera event for {camera_id}")
                
        except Exception as e:
            logger.error(f"Error adding camera event: {e}")
            raise
    
    def add_temporal_edges(self, time_window_hours: int = 1) -> int:
        """
        Add temporal edges between crime events within time window.
        
        Args:
            time_window_hours: Time window in hours
            
        Returns:
            Count of edges created
        """
        try:
            with Timer("Temporal Edge Creation"):
                with self.driver.session() as session:
                    # Find pairs of CrimeEvents within time_window_hours
                    # Cypher: Find temporally close events and create weighted edges
                    temporal_query = """
                    MATCH (c1:CrimeEvent)
                    MATCH (c2:CrimeEvent)
                    WHERE c1 <> c2
                    AND c1.timestamp >= datetime() - duration('PT24H')
                    AND c2.timestamp >= datetime() - duration('PT24H')
                    WITH c1, c2, duration.between(c1.timestamp, c2.timestamp) AS time_diff
                    WHERE abs(time_diff.hours) <= $time_window_hours
                    AND NOT EXISTS((c1)-[:TEMPORALLY_CLOSE]-(c2))
                    MERGE (c1)-[r:TEMPORALLY_CLOSE]->(c2)
                    SET r.time_diff_minutes = abs(time_diff.minutes),
                        r.weight = 1.0 / (abs(time_diff.minutes) + 1),
                        r.created_at = datetime()
                    RETURN count(r) as edges_created
                    """
                    
                    result = session.run(temporal_query, {'time_window_hours': time_window_hours})
                    edges_created = result.single()['edges_created']
                    
                    logger.info(f"Created {edges_created} temporal edges")
                    return edges_created
                    
        except Exception as e:
            logger.error(f"Error adding temporal edges: {e}")
            return 0
    
    def add_spatial_edges(self, radius_meters: float = 500) -> int:
        """
        Add spatial edges between crime events within radius.
        
        Args:
            radius_meters: Spatial radius in meters
            
        Returns:
            Count of edges created
        """
        try:
            with Timer("Spatial Edge Creation"):
                with self.driver.session() as session:
                    # Find pairs of Locations within radius_meters using haversine distance
                    # Cypher: Find spatially close locations and create edges between their CrimeEvents
                    spatial_query = """
                    MATCH (l1:Location)<-[:OCCURRED_AT]-(c1:CrimeEvent)
                    MATCH (l2:Location)<-[:OCCURRED_AT]-(c2:CrimeEvent)
                    WHERE l1 <> l2
                    AND point.distance(l1.coordinates, l2.coordinates) <= $radius_meters
                    AND NOT EXISTS((c1)-[:SPATIALLY_CLOSE]-(c2))
                    MERGE (c1)-[r:SPATIALLY_CLOSE]->(c2)
                    SET r.distance_meters = point.distance(l1.coordinates, l2.coordinates),
                        r.weight = 1.0 / (point.distance(l1.coordinates, l2.coordinates) / 100 + 1),
                        r.created_at = datetime()
                    RETURN count(r) as edges_created
                    """
                    
                    result = session.run(spatial_query, {'radius_meters': radius_meters})
                    edges_created = result.single()['edges_created']
                    
                    logger.info(f"Created {edges_created} spatial edges")
                    return edges_created
                    
        except Exception as e:
            logger.error(f"Error adding spatial edges: {e}")
            return 0
    
    def get_subgraph_for_zone(self, zone_id: str, hours_back: int = 24) -> Dict[str, Any]:
        """
        Get subgraph for a specific zone in the last N hours.
        
        Args:
            zone_id: Zone identifier
            hours_back: Hours to look back
            
        Returns:
            Dict with nodes and edges for PyTorch Geometric loading
        """
        try:
            with self.driver.session() as session:
                # Get all nodes and edges for zone in last N hours
                # Cypher: Get complete subgraph for zone
                subgraph_query = """
                MATCH (l:Location {zone_id: $zone_id})
                OPTIONAL MATCH (l)<-[r1:OCCURRED_AT]-(c:CrimeEvent)
                WHERE c.timestamp >= datetime() - duration('PT%dH')
                OPTIONAL MATCH (c)-[r2:OCCURRED_DURING]->(t:TimeSlot)
                OPTIONAL MATCH (c)-[r3:OBSERVED_BY]->(cam:Camera)
                OPTIONAL MATCH (c)-[r4:TEMPORALLY_CLOSE]-(c2:CrimeEvent)
                OPTIONAL MATCH (c)-[r5:SPATIALLY_CLOSE]-(c3:CrimeEvent)
                OPTIONAL MATCH (l)-[r6:CAMERA_COVERS]-(cam2:Camera)
                
                WITH collect(DISTINCT c) + collect(DISTINCT l) + collect(DISTINCT t) + collect(DISTINCT cam) + collect(DISTINCT cam2) as nodes,
                     collect(DISTINCT r1) + collect(DISTINCT r2) + collect(DISTINCT r3) + collect(DISTINCT r4) + collect(DISTINCT r5) + collect(DISTINCT r6) as edges
                
                RETURN {
                    nodes: [node IN nodes WHERE node IS NOT NULL | {
                        id: elementId(node),
                        type: labels(node)[0],
                        properties: properties(node)
                    }],
                    edges: [edge IN edges WHERE edge IS NOT NULL | {
                        id: elementId(edge),
                        type: type(edge),
                        source: elementId(startNode(edge)),
                        target: elementId(endNode(edge)),
                        properties: properties(edge)
                    }]
                } as subgraph
                """ % hours_back
                
                result = session.run(subgraph_query, {'zone_id': zone_id})
                subgraph = result.single()['subgraph']
                
                logger.info(f"Retrieved subgraph for zone {zone_id}: {len(subgraph['nodes'])} nodes, {len(subgraph['edges'])} edges")
                return subgraph
                
        except Exception as e:
            logger.error(f"Error getting subgraph for zone {zone_id}: {e}")
            return {'nodes': [], 'edges': []}
    
    def update_hotspot_prediction(self, zone_id: str, risk_score: float, predicted_crime: str) -> None:
        """
        Update or create crime hotspot prediction.
        
        Args:
            zone_id: Zone identifier
            risk_score: Predicted risk score (0-1)
            predicted_crime: Predicted crime type
        """
        try:
            with self.driver.session() as session:
                # Create or update CrimeHotspot node
                # Cypher: Create or update hotspot with prediction
                hotspot_query = """
                MERGE (h:CrimeHotspot {zone_id: $zone_id})
                SET h.risk_score = $risk_score,
                    h.predicted_crime = $predicted_crime,
                    h.prediction_timestamp = datetime(),
                    h.updated_at = datetime()
                RETURN h.zone_id as zone_id
                """
                
                session.run(hotspot_query, {
                    'zone_id': zone_id,
                    'risk_score': risk_score,
                    'predicted_crime': predicted_crime
                })
                
                # Create PREDICTED_HOTSPOT edge from Location
                # Cypher: Link location to predicted hotspot
                prediction_query = """
                MATCH (l:Location {zone_id: $zone_id})
                MATCH (h:CrimeHotspot {zone_id: $zone_id})
                MERGE (l)-[r:PREDICTED_HOTSPOT]->(h)
                SET r.confidence = $risk_score,
                    r.created_at = datetime()
                """
                
                session.run(prediction_query, {
                    'zone_id': zone_id,
                    'risk_score': risk_score
                })
                
                logger.info(f"Updated hotspot prediction for zone {zone_id}: risk={risk_score:.3f}, crime={predicted_crime}")
                
        except Exception as e:
            logger.error(f"Error updating hotspot prediction: {e}")
            raise
    
    def close(self) -> None:
        """Close Neo4j connection."""
        if self.driver:
            self.driver.close()
            logger.info("Neo4j connection closed")
