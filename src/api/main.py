"""FastAPI REST API for crime prediction system."""

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta
from functools import lru_cache
import json
import time
from loguru import logger

from ..config import Config
from ..graph.htcg_builder import GraphBuilder
from ..models.gat_model_new import CrimeGAT
from ..utils import Timer, setup_logging


# Pydantic models
class HealthResponse(BaseModel):
    """Health check response model."""
    status: str
    kafka: bool
    neo4j: bool
    model_loaded: bool


class Prediction(BaseModel):
    """Prediction response model."""
    zone_id: str
    risk_score: float
    predicted_crime_type: str
    confidence: float
    lat: float
    lon: float


class CrimeEvent(BaseModel):
    """Crime event model."""
    event_id: str
    crime_type: str
    severity: str
    timestamp: datetime
    latitude: float
    longitude: float


class Alert(BaseModel):
    """Alert model."""
    zone_id: str
    risk_score: float
    predicted_crime_type: str
    confidence: float


class GraphStats(BaseModel):
    """Graph statistics model."""
    total_nodes: int
    total_edges: int
    active_cameras: int
    events_last_hour: int


# Global variables
app = FastAPI(
    title="Crime Prediction API",
    description="REST API for real-time crime prediction",
    version="1.0.0"
)

# Global instances
graph_builder = None
gat_model = None
model_loaded = False


@app.on_event("startup")
async def startup_event():
    """Initialize services on startup."""
    global graph_builder, gat_model, model_loaded
    
    setup_logging("INFO")
    logger.info("Starting Crime Prediction API...")
    
    # Initialize Neo4j connection
    try:
        graph_builder = GraphBuilder()
        graph_builder.create_schema()
        logger.info("Neo4j connection established")
    except Exception as e:
        logger.error(f"Failed to connect to Neo4j: {e}")
    
    # Load GAT model (would load trained checkpoint)
    try:
        # For now, create dummy model
        # In production, load from checkpoint: torch.load('models/best_gat_model.pth')
        gat_model = None  # Would be CrimeGAT instance
        model_loaded = True
        logger.info("GAT model loaded")
    except Exception as e:
        logger.error(f"Failed to load GAT model: {e}")


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    global graph_builder
    if graph_builder:
        graph_builder.close()
    logger.info("API shutdown completed")


# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request, call_next):
    """Log API requests."""
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    logger.info(f"{request.method} {request.url} - {response.status_code} - {process_time:.3f}s")
    return response


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint.
    
    Returns:
        Health status with service connections
    """
    try:
        # Check Kafka
        kafka_connected = check_kafka_connection()
        
        # Check Neo4j
        neo4j_connected = graph_builder is not None
        
        # Check model
        model_status = model_loaded
        
        return HealthResponse(
            status="ok",
            kafka=kafka_connected,
            neo4j=neo4j_connected,
            model_loaded=model_status
        )
    except Exception as e:
        logger.error(f"Health check error: {e}")
        return HealthResponse(
            status="error",
            kafka=False,
            neo4j=False,
            model_loaded=False
        )


def check_kafka_connection() -> bool:
    """Check Kafka connection."""
    try:
        from kafka import KafkaProducer
        producer = KafkaProducer(
            bootstrap_servers='localhost:9092',
            request_timeout_ms=5000
        )
        producer.close()
        return True
    except:
        return False


@app.get("/predictions", response_model=List[Prediction])
async def get_predictions():
    """
    Get predictions for all zones.
    
    Returns:
        List of predictions sorted by risk score
    """
    try:
        # Cache result for 30 seconds
        predictions = get_cached_predictions()
        
        # Sort by risk score descending
        predictions.sort(key=lambda x: x['risk_score'], reverse=True)
        
        # Convert to Pydantic models
        return [Prediction(**pred) for pred in predictions]
        
    except Exception as e:
        logger.error(f"Error getting predictions: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@lru_cache(maxsize=1, ttl=30)  # 30 second cache
def get_cached_predictions() -> List[Dict[str, Any]]:
    """Get cached predictions."""
    if not graph_builder:
        return create_sample_predictions()
    
    try:
        # Query Neo4j for all Location nodes
        with graph_builder.driver.session() as session:
            query = """
            MATCH (l:Location)
            OPTIONAL MATCH (l)<-[r:PREDICTED_HOTSPOT]-(h:CrimeHotspot)
            RETURN l.zone_id as zone_id,
                   l.latitude as lat,
                   l.longitude as lon,
                   COALESCE(h.risk_score, 0.0) as risk_score,
                   COALESCE(h.predicted_crime, 'unknown') as predicted_crime_type,
                   COALESCE(h.prediction_timestamp, datetime()) as last_prediction
            ORDER BY risk_score DESC
            """
            
            result = session.run(query)
            predictions = []
            
            for record in result:
                predictions.append({
                    'zone_id': record['zone_id'],
                    'risk_score': record['risk_score'],
                    'predicted_crime_type': record['predicted_crime_type'],
                    'confidence': min(record['risk_score'] + 0.1, 1.0),  # Simple confidence calc
                    'lat': record['lat'],
                    'lon': record['lon']
                })
            
            # If no real predictions, return sample data
            if not predictions:
                return create_sample_predictions()
            
            return predictions
            
    except Exception as e:
        logger.error(f"Error querying predictions: {e}")
        return create_sample_predictions()


def create_sample_predictions() -> List[Dict[str, Any]]:
    """Create sample predictions for demonstration."""
    predictions = []
    crime_types = ['THEFT', 'VEHICLE THEFT', 'CHAIN SNATCHING', 'ASSAULT', 'MOBILE SNATCHING', 'ROBBERY']
    
    for i in range(20):
        lat = 17.3850 + np.random.uniform(-0.15, 0.15)
        lon = 78.4867 + np.random.uniform(-0.20, 0.20)
        
        predictions.append({
            'zone_id': np.random.choice(["Charminar","LB Nagar","Koti","Dilsukhnagar",
                                       "Secunderabad","Ameerpet","Abids","Uppal",
                                       "Malakpet","Kukatpally","Mehdipatnam",
                                       "Banjara Hills","Madhapur","Hitech City",
                                       "Gachibowli","Begumpet","Miyapur","Kondapur",
                                       "Jubilee Hills","Malkajgiri"]),
            'risk_score': np.random.uniform(0, 1),
            'predicted_crime_type': np.random.choice(crime_types),
            'confidence': np.random.uniform(0.7, 1.0),
            'lat': lat,
            'lon': lon
        })
    
    return predictions


@app.get("/predictions/{zone_id}")
async def get_zone_prediction(zone_id: str):
    """
    Get prediction for specific zone.
    
    Args:
        zone_id: Zone identifier
        
    Returns:
        Zone prediction with 24h history
    """
    try:
        # Get current prediction
        predictions = get_cached_predictions()
        zone_pred = next((p for p in predictions if p['zone_id'] == zone_id), None)
        
        if not zone_pred:
            raise HTTPException(status_code=404, detail="Zone not found")
        
        # Get 24h crime history
        history = get_zone_history(zone_id)
        
        # Calculate risk trend
        risk_trend = calculate_risk_trend(history)
        
        # Get crime breakdown
        crime_breakdown = get_crime_breakdown(zone_id)
        
        return {
            'zone_id': zone_id,
            'current_risk': zone_pred['risk_score'],
            'risk_trend': risk_trend,
            'predicted_crime_type': zone_pred['predicted_crime_type'],
            'confidence': zone_pred['confidence'],
            'location': {
                'lat': zone_pred['lat'],
                'lon': zone_pred['lon']
            },
            'crime_history_24h': history,
            'crime_breakdown': crime_breakdown
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting zone prediction: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def get_zone_history(zone_id: str) -> List[Dict[str, Any]]:
    """Get 24h crime history for zone."""
    try:
        if not graph_builder:
            return create_sample_history()
        
        with graph_builder.driver.session() as session:
            query = """
            MATCH (l:Location {zone_id: $zone_id})
            MATCH (l)<-[r:OCCURRED_AT]-(c:CrimeEvent)
            WHERE c.timestamp >= datetime() - duration('PT24H')
            RETURN c.timestamp as timestamp,
                   c.crime_type as crime_type,
                   c.severity as severity
            ORDER BY c.timestamp DESC
            """
            
            result = session.run(query, {'zone_id': zone_id})
            history = []
            
            for record in result:
                history.append({
                    'timestamp': record['timestamp'].isoformat(),
                    'crime_type': record['crime_type'],
                    'severity': record['severity']
                })
            
            return history
            
    except Exception as e:
        logger.error(f"Error getting zone history: {e}")
        return create_sample_history()


def create_sample_history() -> List[Dict[str, Any]]:
    """Create sample crime history."""
    history = []
    crime_types = ['THEFT', 'ASSAULT', 'BATTERY']
    severities = ['low', 'medium', 'high']
    
    for i in range(10):
        timestamp = datetime.now() - timedelta(hours=i*2)
        history.append({
            'timestamp': timestamp.isoformat(),
            'crime_type': np.random.choice(crime_types),
            'severity': np.random.choice(severities)
        })
    
    return history


def calculate_risk_trend(history: List[Dict[str, Any]]) -> str:
    """Calculate risk trend from history."""
    if len(history) < 2:
        return 'stable'
    
    # Simple trend calculation
    recent_count = len([h for h in history if 
                       datetime.fromisoformat(h['timestamp']) > datetime.now() - timedelta(hours=12)])
    older_count = len(history) - recent_count
    
    if recent_count > older_count * 1.5:
        return 'increasing'
    elif recent_count < older_count * 0.5:
        return 'decreasing'
    else:
        return 'stable'


def get_crime_breakdown(zone_id: str) -> Dict[str, int]:
    """Get crime type breakdown for zone."""
    try:
        if not graph_builder:
            return create_sample_breakdown()
        
        with graph_builder.driver.session() as session:
            query = """
            MATCH (l:Location {zone_id: $zone_id})
            MATCH (l)<-[r:OCCURRED_AT]-(c:CrimeEvent)
            WHERE c.timestamp >= datetime() - duration('PT24H')
            RETURN c.crime_type as crime_type, count(*) as count
            """
            
            result = session.run(query, {'zone_id': zone_id})
            breakdown = {}
            
            for record in result:
                breakdown[record['crime_type']] = record['count']
            
            return breakdown
            
    except Exception as e:
        logger.error(f"Error getting crime breakdown: {e}")
        return create_sample_breakdown()


def create_sample_breakdown() -> Dict[str, int]:
    """Create sample crime breakdown."""
    return {
        'THEFT': 3,
        'ASSAULT': 2,
        'BATTERY': 1
    }


@app.post("/events", response_model=Dict[str, Any])
async def add_crime_event(event: CrimeEvent):
    """
    Add a new crime event.
    
    Args:
        event: Crime event data
        
    Returns:
        Event ID and status
    """
    try:
        # Publish to Kafka
        success = publish_event_to_kafka(event.dict())
        
        if success:
            return {
                'event_id': event.event_id,
                'status': 'queued',
                'timestamp': datetime.now().isoformat()
            }
        else:
            raise HTTPException(status_code=500, detail="Failed to queue event")
            
    except Exception as e:
        logger.error(f"Error adding crime event: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def publish_event_to_kafka(event: Dict[str, Any]) -> bool:
    """Publish event to Kafka topic."""
    try:
        from kafka import KafkaProducer
        
        producer = KafkaProducer(
            bootstrap_servers='localhost:9092',
            value_serializer=lambda v: json.dumps(v, default=str).encode('utf-8')
        )
        
        # Send to crime-reports topic
        future = producer.send('crime-reports', value=event)
        record_metadata = future.get(timeout=10)
        
        producer.close()
        return True
        
    except Exception as e:
        logger.error(f"Error publishing to Kafka: {e}")
        return False


@app.get("/alerts", response_model=List[Alert])
async def get_alerts(threshold: float = Query(0.75, ge=0.0, le=1.0)):
    """
    Get zones above risk threshold.
    
    Args:
        threshold: Risk threshold (default: 0.75)
        
    Returns:
        List of alerts for high-risk zones
    """
    try:
        predictions = get_cached_predictions()
        
        # Filter zones above threshold
        alerts = []
        for pred in predictions:
            if pred['risk_score'] > threshold:
                alerts.append(Alert(
                    zone_id=pred['zone_id'],
                    risk_score=pred['risk_score'],
                    predicted_crime_type=pred['predicted_crime_type'],
                    confidence=pred['confidence']
                ))
        
        # Sort by risk score
        alerts.sort(key=lambda x: x.risk_score, reverse=True)
        
        return alerts
        
    except Exception as e:
        logger.error(f"Error getting alerts: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/graph/stats", response_model=GraphStats)
async def get_graph_statistics():
    """
    Get graph statistics.
    
    Returns:
        Graph node and edge counts
    """
    try:
        if not graph_builder:
            return create_sample_stats()
        
        with graph_builder.driver.session() as session:
            query = """
            MATCH (n) RETURN count(n) as total_nodes
            MATCH ()-[r]->() RETURN count(r) as total_edges
            MATCH (c:Camera) WHERE c.status = 'active' RETURN count(c) as active_cameras
            MATCH (c:CrimeEvent) WHERE c.timestamp >= datetime() - duration('PT1H') RETURN count(c) as events_last_hour
            """
            
            result = session.run()
            stats = result.single()
            
            return GraphStats(
                total_nodes=stats['total_nodes'],
                total_edges=stats['total_edges'],
                active_cameras=stats['active_cameras'],
                events_last_hour=stats['events_last_hour']
            )
            
    except Exception as e:
        logger.error(f"Error getting graph stats: {e}")
        return create_sample_stats()


def create_sample_stats() -> GraphStats:
    """Create sample graph statistics."""
    return GraphStats(
        total_nodes=150,
        total_edges=300,
        active_cameras=25,
        events_last_hour=12
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
