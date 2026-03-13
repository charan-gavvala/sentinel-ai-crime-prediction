"""PyTorch Geometric loader for HTCG graph data."""

import torch
import numpy as np
from typing import Dict, Any, List, Optional
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv
from neo4j import GraphDatabase
from loguru import logger

from .htcg_builder import GraphBuilder
from ..config import Config


class PyGLoader:
    """Load HTCG graph data for PyTorch Geometric training."""
    
    def __init__(self, uri: str = 'bolt://localhost:7687',
                 user: str = 'neo4j', password: str = 'crimepred2024'):
        """
        Initialize PyG loader.
        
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
        
        # Node type to integer mapping
        self.node_type_map = {
            'CrimeEvent': 0,
            'Location': 1, 
            'Camera': 2,
            'TimeSlot': 3,
            'WeatherState': 4,
            'CrimeHotspot': 5
        }
        
        # Edge type to integer mapping
        self.edge_type_map = {
            'OCCURRED_AT': 0,
            'OCCURRED_DURING': 1,
            'OBSERVED_BY': 2,
            'TEMPORALLY_CLOSE': 3,
            'SPATIALLY_CLOSE': 4,
            'CAMERA_COVERS': 5,
            'PREDICTED_HOTSPOT': 6
        }
    
    def _connect(self) -> None:
        """Connect to Neo4j."""
        try:
            self.driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
            # Test connection
            with self.driver.session() as session:
                session.run("RETURN 1")
            logger.info("PyG loader connected to Neo4j")
        except Exception as e:
            logger.error(f"Failed to connect: {e}")
            raise
    
    def load_graph_for_training(self, hours_back: int = 168) -> HeteroData:
        """
        Load complete graph data for training.
        
        Args:
            hours_back: Hours of data to load (default: 1 week)
            
        Returns:
            HeteroData object ready for GAT training
        """
        try:
            with self.driver.session() as session:
                # Query all nodes and edges within time window
                # Cypher: Get all graph data with features
                graph_query = """
                MATCH (c:CrimeEvent)
                WHERE c.timestamp >= datetime() - duration('PT%dH')
                OPTIONAL MATCH (c)-[r1:OCCURRED_AT]->(l:Location)
                OPTIONAL MATCH (c)-[r2:OCCURRED_DURING]->(t:TimeSlot)
                OPTIONAL MATCH (c)-[r3:OBSERVED_BY]->(cam:Camera)
                OPTIONAL MATCH (c)-[r4:TEMPORALLY_CLOSE]-(c2:CrimeEvent)
                OPTIONAL MATCH (c)-[r5:SPATIALLY_CLOSE]-(c3:CrimeEvent)
                OPTIONAL MATCH (l)-[r6:CAMERA_COVERS]-(cam2:Camera)
                OPTIONAL MATCH (l)-[r7:PREDICTED_HOTSPOT]->(h:CrimeHotspot)
                
                WITH collect(DISTINCT c) + collect(DISTINCT l) + collect(DISTINCT t) + 
                     collect(DISTINCT cam) + collect(DISTINCT cam2) + collect(DISTINCT h) as all_nodes,
                     collect(DISTINCT r1) + collect(DISTINCT r2) + collect(DISTINCT r3) + 
                     collect(DISTINCT r4) + collect(DISTINCT r5) + collect(DISTINCT r6) + collect(DISTINCT r7) as all_edges
                
                RETURN {
                    nodes: [node IN all_nodes WHERE node IS NOT NULL | {
                        id: elementId(node),
                        type: labels(node)[0],
                        properties: properties(node)
                    }],
                    edges: [edge IN all_edges WHERE edge IS NOT NULL | {
                        id: elementId(edge),
                        type: type(edge),
                        source_id: elementId(startNode(edge)),
                        target_id: elementId(endNode(edge)),
                        properties: properties(edge)
                    }]
                } as graph_data
                """ % hours_back
                
                result = session.run(graph_query)
                graph_data = result.single()['graph_data']
                
                # Convert to HeteroData
                hetero_data = self._convert_to_hetero_data(graph_data)
                
                logger.info(f"Loaded graph: {sum(len(nodes) for nodes in hetero_data.node_types())} nodes, "
                          f"{sum(len(edges) for edges in hetero_data.edge_types())} edges")
                
                return hetero_data
                
        except Exception as e:
            logger.error(f"Error loading graph for training: {e}")
            raise
    
    def _convert_to_hetero_data(self, graph_data: Dict[str, Any]) -> HeteroData:
        """
        Convert Neo4j graph data to PyTorch Geometric HeteroData.
        
        Args:
            graph_data: Graph data from Neo4j
            
        Returns:
            HeteroData object
        """
        hetero_data = HeteroData()
        
        # Process nodes
        node_id_map = {}  # Maps Neo4j ID to PyG index
        node_features = {}  # Stores features per node type
        node_type_indices = {}  # Maps node type to list of indices
        
        for node in graph_data['nodes']:
            neo4j_id = node['id']
            node_type = node['type']
            properties = node['properties']
            
            # Map Neo4j ID to sequential index
            if node_type not in node_id_map:
                node_id_map[node_type] = {}
                node_features[node_type] = []
                node_type_indices[node_type] = []
            
            pyg_id = len(node_id_map[node_type])
            node_id_map[node_type][neo4j_id] = pyg_id
            node_type_indices[node_type].append(pyg_id)
            
            # Extract node features
            features = self._extract_node_features(node_type, properties)
            node_features[node_type].append(features)
        
        # Convert features to tensors
        for node_type, features in node_features.items():
            if features:
                hetero_data[node_type].x = torch.tensor(features, dtype=torch.float)
        
        # Process edges
        edge_index_map = {}  # Maps edge type to edge indices
        edge_features = {}  # Stores edge features per edge type
        
        for edge in graph_data['edges']:
            edge_type = edge['type']
            source_id = edge['source_id']
            target_id = edge['target_id']
            properties = edge['properties']
            
            # Find source and target node types and indices
            source_node_type, source_idx = self._find_node_type_and_index(source_id, node_id_map)
            target_node_type, target_idx = self._find_node_type_and_index(target_id, node_id_map)
            
            if source_node_type and target_node_type:
                # Create edge type tuple (source_type, edge_type, target_type)
                edge_key = (source_node_type, edge_type, target_node_type)
                
                if edge_key not in edge_index_map:
                    edge_index_map[edge_key] = []
                    edge_features[edge_key] = []
                
                edge_index_map[edge_key].append([source_idx, target_idx])
                
                # Extract edge features
                features = self._extract_edge_features(edge_type, properties)
                edge_features[edge_key].append(features)
        
        # Convert edges to tensors
        for edge_key, indices in edge_index_map.items():
            if indices:
                hetero_data[edge_key].edge_index = torch.tensor(indices, dtype=torch.long).t().contiguous()
                
                # Add edge features if available
                if edge_features[edge_key]:
                    hetero_data[edge_key].edge_attr = torch.tensor(edge_features[edge_key], dtype=torch.float)
        
        return hetero_data
    
    def _find_node_type_and_index(self, neo4j_id: str, node_id_map: Dict[str, Dict[str, int]]) -> tuple:
        """
        Find node type and PyG index for Neo4j node ID.
        
        Args:
            neo4j_id: Neo4j node ID
            node_id_map: Mapping of node types to ID mappings
            
        Returns:
            Tuple of (node_type, pyg_index) or (None, None)
        """
        for node_type, id_map in node_id_map.items():
            if neo4j_id in id_map:
                return node_type, id_map[neo4j_id]
        return None, None
    
    def _extract_node_features(self, node_type: str, properties: Dict[str, Any]) -> List[float]:
        """
        Extract features from node properties.
        
        Args:
            node_type: Type of node
            properties: Node properties
            
        Returns:
            Feature vector
        """
        features = []
        
        if node_type == 'CrimeEvent':
            # Features: severity (encoded), hour_of_day, day_of_week, lat, lon
            severity_map = {'low': 0.25, 'medium': 0.5, 'high': 0.75, 'critical': 1.0}
            severity = severity_map.get(properties.get('severity', 'low'), 0.25)
            
            timestamp = properties.get('timestamp')
            if timestamp:
                dt = timestamp if isinstance(timestamp, datetime) else datetime.fromisoformat(timestamp)
                hour_of_day = dt.hour / 23.0  # Normalize to [0,1]
                day_of_week = dt.weekday() / 6.0  # Normalize to [0,1]
            else:
                hour_of_day = 0.5
                day_of_week = 0.5
            
            lat = properties.get('latitude', 41.8781)
            lon = properties.get('longitude', -87.6298)
            
            features = [severity, hour_of_day, day_of_week, lat, lon]
            
        elif node_type == 'Location':
            # Features: lat, lon, crime_density (if available)
            lat = properties.get('latitude', 41.8781)
            lon = properties.get('longitude', -87.6298)
            crime_density = properties.get('crime_density', 0.0)
            
            features = [lat, lon, crime_density]
            
        elif node_type == 'Camera':
            # Features: lat, lon, status (encoded)
            lat = properties.get('latitude', 41.8781)
            lon = properties.get('longitude', -87.6298)
            status_map = {'active': 1.0, 'inactive': 0.0}
            status = status_map.get(properties.get('status', 'active'), 1.0)
            
            features = [lat, lon, status]
            
        elif node_type == 'TimeSlot':
            # Features: hour_of_day, day_of_week, month
            hour_of_day = properties.get('hour_of_day', 12) / 23.0
            day_of_week_map = {'Monday': 0.0, 'Tuesday': 0.17, 'Wednesday': 0.33, 'Thursday': 0.5, 
                              'Friday': 0.67, 'Saturday': 0.83, 'Sunday': 1.0}
            day_of_week = day_of_week_map.get(properties.get('day_of_week', 'Monday'), 0.0)
            
            features = [hour_of_day, day_of_week]
            
        elif node_type == 'CrimeHotspot':
            # Features: risk_score, lat, lon
            risk_score = properties.get('risk_score', 0.0)
            lat = properties.get('center_latitude', 41.8781)
            lon = properties.get('center_longitude', -87.6298)
            
            features = [risk_score, lat, lon]
            
        else:
            # Default features for unknown node types
            features = [0.0] * 5  # Pad to max feature size
        
        # Pad features to consistent size (max 5 features)
        while len(features) < 5:
            features.append(0.0)
        
        return features[:5]  # Ensure exactly 5 features
    
    def _extract_edge_features(self, edge_type: str, properties: Dict[str, Any]) -> List[float]:
        """
        Extract features from edge properties.
        
        Args:
            edge_type: Type of edge
            properties: Edge properties
            
        Returns:
            Feature vector
        """
        features = []
        
        if edge_type in ['TEMPORALLY_CLOSE', 'SPATIALLY_CLOSE']:
            # Features: weight, distance/time
            weight = properties.get('weight', 1.0)
            if edge_type == 'TEMPORALLY_CLOSE':
                time_diff = properties.get('time_diff_minutes', 0.0) / 1440.0  # Normalize to days
                features = [weight, time_diff]
            else:  # SPATIALLY_CLOSE
                distance = properties.get('distance_meters', 0.0) / 10000.0  # Normalize to 10km
                features = [weight, distance]
                
        elif edge_type == 'OBSERVED_BY':
            # Features: behavior_score, detection_count
            behavior_score = properties.get('behavior_score', 0.0)
            detection_count = properties.get('detection_count', 0.0) / 10.0  # Normalize
            features = [behavior_score, detection_count]
            
        elif edge_type == 'PREDICTED_HOTSPOT':
            # Features: confidence
            confidence = properties.get('confidence', 0.0)
            features = [confidence]
            
        else:
            # Default features
            features = [1.0]  # Default weight
        
        # Pad to consistent size (max 2 features)
        while len(features) < 2:
            features.append(0.0)
        
        return features[:2]
    
    def get_node_type_mapping(self) -> Dict[str, int]:
        """Get node type to integer mapping."""
        return self.node_type_map.copy()
    
    def get_edge_type_mapping(self) -> Dict[str, int]:
        """Get edge type to integer mapping."""
        return self.edge_type_map.copy()
    
    def close(self) -> None:
        """Close Neo4j connection."""
        if self.driver:
            self.driver.close()
            logger.info("PyG loader connection closed")


def load_graph_for_training(hours_back: int = 168) -> HeteroData:
    """
    Convenience function to load graph for training.
    
    Args:
        hours_back: Hours of data to load
        
    Returns:
        HeteroData object ready for training
    """
    loader = PyGLoader()
    try:
        data = loader.load_graph_for_training(hours_back)
        return data
    finally:
        loader.close()


if __name__ == "__main__":
    """Test the PyG loader."""
    logger.info("Testing PyG loader...")
    
    try:
        data = load_graph_for_training(hours_back=24)  # Load last 24 hours
        logger.info(f"Loaded HeteroData: {data}")
        
        # Print node types and edge types
        logger.info(f"Node types: {data.node_types()}")
        logger.info(f"Edge types: {data.edge_types()}")
        
        # Print some statistics
        for node_type in data.node_types():
            num_nodes = data[node_type].num_nodes
            logger.info(f"{node_type}: {num_nodes} nodes")
        
        for edge_type in data.edge_types():
            num_edges = data[edge_type].num_edges
            logger.info(f"{edge_type}: {num_edges} edges")
            
    except Exception as e:
        logger.error(f"Error testing PyG loader: {e}")
        raise
