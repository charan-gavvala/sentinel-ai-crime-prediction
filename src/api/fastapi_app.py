"""FastAPI application for crime prediction REST endpoints."""

from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import Dict, Any, List, Optional
from datetime import datetime, timedelta
import asyncio
import uvicorn
from loguru import logger

from ..config import Config
from ..graph import HTCGGraphManager
from ..models import CrimeGAT, CrimeTGN, GATPredictor, TGNPredictor
from ..utils import Timer, setup_logging


# Pydantic models for API
class LocationRequest(BaseModel):
    """Request model for location-based predictions."""
    latitude: float = Field(..., ge=-90, le=90, description="Latitude coordinate")
    longitude: float = Field(..., ge=-180, le=180, description="Longitude coordinate")
    radius_meters: Optional[int] = Field(500, ge=100, le=5000, description="Search radius in meters")


class CrimeEvent(BaseModel):
    """Model for crime event data."""
    crime_type: str = Field(..., description="Type of crime")
    severity: str = Field(..., description="Severity level (low, medium, high, critical)")
    description: Optional[str] = Field(None, description="Event description")
    confidence: float = Field(..., ge=0, le=1, description="Detection confidence")
    camera_id: str = Field(..., description="Camera identifier")
    person_count: Optional[int] = Field(0, ge=0, description="Number of persons detected")
    high_risk_objects: Optional[List[str]] = Field(default_factory=list, description="High-risk objects detected")


class PredictionRequest(BaseModel):
    """Request model for crime prediction."""
    location: LocationRequest
    model_type: str = Field("GAT", description="Model type (GAT, TGN, Ensemble)")
    time_window_hours: Optional[int] = Field(24, ge=1, le=168, description="Prediction time window")


class PredictionResponse(BaseModel):
    """Response model for crime prediction."""
    success: bool
    prediction: Dict[str, Any]
    timestamp: datetime
    model_type: str
    processing_time_ms: float


class ModelMetrics(BaseModel):
    """Model for performance metrics."""
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    training_time_ms: float
    inference_time_ms: float


class SystemStatus(BaseModel):
    """Model for system status."""
    neo4j_connected: bool
    kafka_connected: bool
    spark_connected: bool
    models_loaded: List[str]
    total_crime_events: int
    active_cameras: int
    system_uptime_seconds: float


class CrimePredictionAPI:
    """Main FastAPI application for crime prediction."""
    
    def __init__(self):
        """Initialize the API application."""
        self.app = FastAPI(
            title="Real-Time Crime Prediction API",
            description="REST API for crime prediction using Graph Neural Networks",
            version="1.0.0",
            docs_url="/docs",
            redoc_url="/redoc"
        )
        
        # Setup CORS
        self.setup_cors()
        
        # Setup middleware
        self.setup_middleware()
        
        # Initialize components
        self.graph_manager = None
        self.gat_predictor = None
        self.tgn_predictor = None
        self.start_time = datetime.now()
        
        # Setup routes
        self.setup_routes()
        
        # Setup logging
        setup_logging("INFO")
    
    def setup_cors(self) -> None:
        """Setup CORS middleware."""
        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],  # Configure appropriately for production
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
    
    def setup_middleware(self) -> None:
        """Setup additional middleware."""
        
        @self.app.middleware("http")
        async def add_process_time_header(request, call_next):
            """Add processing time header to responses."""
            start_time = datetime.now()
            response = await call_next(request)
            process_time = (datetime.now() - start_time).total_seconds() * 1000
            response.headers["X-Process-Time"] = str(process_time)
            return response
        
        @self.app.middleware("http")
        async def log_requests(request, call_next):
            """Log API requests."""
            logger.info(f"API Request: {request.method} {request.url}")
            response = await call_next(request)
            logger.info(f"API Response: {response.status_code}")
            return response
    
    def setup_routes(self) -> None:
        """Setup API routes."""
        
        @self.app.on_event("startup")
        async def startup_event():
            """Initialize services on startup."""
            await self.initialize_services()
        
        @self.app.on_event("shutdown")
        async def shutdown_event():
            """Cleanup on shutdown."""
            await self.cleanup_services()
        
        # Health check
        @self.app.get("/health", response_model=Dict[str, str])
        async def health_check():
            """Health check endpoint."""
            return {"status": "healthy", "timestamp": datetime.now().isoformat()}
        
        # System status
        @self.app.get("/status", response_model=SystemStatus)
        async def get_system_status():
            """Get system status."""
            return await self.get_system_status_internal()
        
        # Crime prediction
        @self.app.post("/predict", response_model=PredictionResponse)
        async def predict_crime(request: PredictionRequest, background_tasks: BackgroundTasks):
            """Generate crime prediction for location."""
            return await self.predict_crime_internal(request, background_tasks)
        
        # Add crime event
        @self.app.post("/events", response_model=Dict[str, Any])
        async def add_crime_event(event: CrimeEvent, location: LocationRequest):
            """Add a new crime event to the graph."""
            return await self.add_crime_event_internal(event, location)
        
        # Get crime events
        @self.app.get("/events", response_model=List[Dict[str, Any]])
        async def get_crime_events(
            limit: int = 100,
            offset: int = 0,
            crime_type: Optional[str] = None,
            severity: Optional[str] = None
        ):
            """Get crime events with optional filtering."""
            return await self.get_crime_events_internal(limit, offset, crime_type, severity)
        
        # Get crime hotspots
        @self.app.get("/hotspots", response_model=List[Dict[str, Any]])
        async def get_crime_hotspots(
            min_risk_level: str = "medium",
            limit: int = 50
        ):
            """Get crime hotspots."""
            return await self.get_crime_hotspots_internal(min_risk_level, limit)
        
        # Model performance
        @self.app.get("/models/performance", response_model=Dict[str, ModelMetrics])
        async def get_model_performance():
            """Get model performance metrics."""
            return await self.get_model_performance_internal()
        
        # Graph statistics
        @self.app.get("/graph/statistics", response_model=Dict[str, Any])
        async def get_graph_statistics():
            """Get graph statistics."""
            return await self.get_graph_statistics_internal()
        
        # Batch predictions
        @self.app.post("/predict/batch", response_model=List[PredictionResponse])
        async def predict_crime_batch(requests: List[PredictionRequest]):
            """Generate batch crime predictions."""
            return await self.predict_crime_batch_internal(requests)
        
        # Real-time predictions
        @self.app.websocket("/ws/realtime")
        async def websocket_realtime(websocket):
            """WebSocket endpoint for real-time predictions."""
            await self.handle_websocket_realtime(websocket)
    
    async def initialize_services(self) -> None:
        """Initialize backend services."""
        try:
            logger.info("Initializing backend services...")
            
            # Initialize graph manager
            self.graph_manager = HTCGGraphManager()
            if not self.graph_manager.initialize():
                logger.error("Failed to initialize graph manager")
                return
            
            # Initialize models (would load pre-trained models)
            # self.gat_predictor = GATPredictor(...)
            # self.tgn_predictor = TGNPredictor(...)
            
            logger.info("Backend services initialized successfully")
            
        except Exception as e:
            logger.error(f"Error initializing services: {e}")
    
    async def cleanup_services(self) -> None:
        """Cleanup backend services."""
        try:
            if self.graph_manager:
                self.graph_manager.close()
            
            logger.info("Backend services cleaned up")
            
        except Exception as e:
            logger.error(f"Error during cleanup: {e}")
    
    async def get_system_status_internal(self) -> SystemStatus:
        """Get internal system status."""
        uptime = (datetime.now() - self.start_time).total_seconds()
        
        neo4j_connected = self.graph_manager is not None and self.graph_manager.is_initialized
        
        models_loaded = []
        if self.gat_predictor:
            models_loaded.append("GAT")
        if self.tgn_predictor:
            models_loaded.append("TGN")
        
        total_crime_events = 0
        active_cameras = 0
        
        if self.graph_manager and neo4j_connected:
            stats = self.graph_manager.get_graph_statistics()
            total_crime_events = stats.get('total_crimes', 0)
            active_cameras = stats.get('total_cameras', 0)
        
        return SystemStatus(
            neo4j_connected=neo4j_connected,
            kafka_connected=neo4j_connected,  # Simplified
            spark_connected=neo4j_connected,   # Simplified
            models_loaded=models_loaded,
            total_crime_events=total_crime_events,
            active_cameras=active_cameras,
            system_uptime_seconds=uptime
        )
    
    async def predict_crime_internal(self, request: PredictionRequest, 
                                  background_tasks: BackgroundTasks) -> PredictionResponse:
        """Generate crime prediction."""
        start_time = datetime.now()
        
        try:
            if not self.graph_manager or not self.graph_manager.is_initialized:
                raise HTTPException(status_code=503, detail="Services not available")
            
            # Generate prediction
            location = {
                'latitude': request.location.latitude,
                'longitude': request.location.longitude
            }
            
            prediction = self.graph_manager.get_crime_prediction(
                location, 
                request.time_window_hours
            )
            
            # Log prediction request
            background_tasks.add_task(
                self.log_prediction_request,
                request.dict(),
                prediction,
                datetime.now()
            )
            
            processing_time = (datetime.now() - start_time).total_seconds() * 1000
            
            return PredictionResponse(
                success=True,
                prediction=prediction,
                timestamp=datetime.now(),
                model_type=request.model_type,
                processing_time_ms=processing_time
            )
            
        except Exception as e:
            logger.error(f"Error in crime prediction: {e}")
            processing_time = (datetime.now() - start_time).total_seconds() * 1000
            
            return PredictionResponse(
                success=False,
                prediction={"error": str(e)},
                timestamp=datetime.now(),
                model_type=request.model_type,
                processing_time_ms=processing_time
            )
    
    async def add_crime_event_internal(self, event: CrimeEvent, 
                                     location: LocationRequest) -> Dict[str, Any]:
        """Add crime event to graph."""
        try:
            if not self.graph_manager or not self.graph_manager.is_initialized:
                raise HTTPException(status_code=503, detail="Services not available")
            
            # Prepare event data
            event_data = {
                'crime_type': event.crime_type,
                'severity': event.severity,
                'description': event.description,
                'confidence': event.confidence,
                'camera_id': event.camera_id,
                'person_count': event.person_count,
                'high_risk_objects': event.high_risk_objects,
                'location': {
                    'latitude': location.latitude,
                    'longitude': location.longitude
                },
                'timestamp': datetime.now()
            }
            
            # Add to graph
            event_id = self.graph_manager.add_crime_event(event_data)
            
            if event_id:
                return {
                    "success": True,
                    "event_id": event_id,
                    "timestamp": datetime.now(),
                    "message": "Crime event added successfully"
                }
            else:
                return {
                    "success": False,
                    "timestamp": datetime.now(),
                    "message": "Failed to add crime event"
                }
                
        except Exception as e:
            logger.error(f"Error adding crime event: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
    async def get_crime_events_internal(self, limit: int, offset: int, 
                                      crime_type: Optional[str], 
                                      severity: Optional[str]) -> List[Dict[str, Any]]:
        """Get crime events from graph."""
        try:
            if not self.graph_manager or not self.graph_manager.is_initialized:
                raise HTTPException(status_code=503, detail="Services not available")
            
            # This would query the actual graph database
            # For now, return sample data
            events = []
            current_time = datetime.now()
            
            for i in range(min(limit, 100)):
                event_time = current_time - timedelta(hours=i*2)
                events.append({
                    'id': f'crime_{i + offset}',
                    'timestamp': event_time,
                    'crime_type': crime_type or np.random.choice(['theft', 'assault', 'burglary']),
                    'severity': severity or np.random.choice(['low', 'medium', 'high']),
                    'latitude': 41.8781 + np.random.uniform(-0.1, 0.1),
                    'longitude': -87.6298 + np.random.uniform(-0.1, 0.1),
                    'confidence': np.random.uniform(0.6, 1.0)
                })
            
            return events
            
        except Exception as e:
            logger.error(f"Error getting crime events: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
    async def get_crime_hotspots_internal(self, min_risk_level: str, 
                                       limit: int) -> List[Dict[str, Any]]:
        """Get crime hotspots."""
        try:
            if not self.graph_manager or not self.graph_manager.is_initialized:
                raise HTTPException(status_code=503, detail="Services not available")
            
            # This would query actual hotspots from graph
            # For now, return sample data
            hotspots = []
            
            for i in range(min(limit, 50)):
                hotspots.append({
                    'id': f'hotspot_{i}',
                    'center_latitude': 41.8781 + np.random.uniform(-0.1, 0.1),
                    'center_longitude': -87.6298 + np.random.uniform(-0.1, 0.1),
                    'radius_meters': np.random.uniform(200, 800),
                    'crime_density': np.random.uniform(0.1, 1.0),
                    'risk_level': np.random.choice(['medium', 'high', 'critical']),
                    'last_updated': datetime.now() - timedelta(hours=np.random.uniform(1, 24))
                })
            
            return hotspots
            
        except Exception as e:
            logger.error(f"Error getting crime hotspots: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
    async def get_model_performance_internal(self) -> Dict[str, ModelMetrics]:
        """Get model performance metrics."""
        try:
            # This would return actual metrics from trained models
            # For now, return sample data
            return {
                "GAT": ModelMetrics(
                    accuracy=0.92,
                    precision=0.91,
                    recall=0.90,
                    f1_score=0.90,
                    training_time_ms=120000,
                    inference_time_ms=15
                ),
                "TGN": ModelMetrics(
                    accuracy=0.94,
                    precision=0.93,
                    recall=0.92,
                    f1_score=0.92,
                    training_time_ms=180000,
                    inference_time_ms=25
                ),
                "LSTM": ModelMetrics(
                    accuracy=0.85,
                    precision=0.84,
                    recall=0.83,
                    f1_score=0.83,
                    training_time_ms=45000,
                    inference_time_ms=8
                ),
                "GCN": ModelMetrics(
                    accuracy=0.88,
                    precision=0.87,
                    recall=0.86,
                    f1_score=0.86,
                    training_time_ms=90000,
                    inference_time_ms=12
                )
            }
            
        except Exception as e:
            logger.error(f"Error getting model performance: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
    async def get_graph_statistics_internal(self) -> Dict[str, Any]:
        """Get graph statistics."""
        try:
            if not self.graph_manager or not self.graph_manager.is_initialized:
                return {"error": "Services not available"}
            
            return self.graph_manager.get_graph_statistics()
            
        except Exception as e:
            logger.error(f"Error getting graph statistics: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
    async def predict_crime_batch_internal(self, 
                                         requests: List[PredictionRequest]) -> List[PredictionResponse]:
        """Generate batch predictions."""
        results = []
        
        for request in requests:
            # Create dummy background_tasks for batch processing
            class DummyBackgroundTasks:
                def add_task(self, *args, **kwargs):
                    pass
            
            result = await self.predict_crime_internal(request, DummyBackgroundTasks())
            results.append(result)
        
        return results
    
    async def handle_websocket_realtime(self, websocket):
        """Handle WebSocket connections for real-time updates."""
        await websocket.accept()
        logger.info("WebSocket connection established")
        
        try:
            while True:
                # Receive location data
                data = await websocket.receive_json()
                
                # Generate prediction
                location = LocationRequest(**data['location'])
                prediction_request = PredictionRequest(
                    location=location,
                    model_type=data.get('model_type', 'GAT')
                )
                
                # Create dummy background_tasks
                class DummyBackgroundTasks:
                    def add_task(self, *args, **kwargs):
                        pass
                
                prediction = await self.predict_crime_internal(
                    prediction_request, 
                    DummyBackgroundTasks()
                )
                
                # Send prediction back
                await websocket.send_json(prediction.dict())
                
                # Small delay to prevent overwhelming
                await asyncio.sleep(1)
                
        except Exception as e:
            logger.error(f"WebSocket error: {e}")
        finally:
            await websocket.close()
            logger.info("WebSocket connection closed")
    
    async def log_prediction_request(self, request: Dict[str, Any], 
                                    prediction: Dict[str, Any], 
                                    timestamp: datetime) -> None:
        """Log prediction request asynchronously."""
        try:
            log_data = {
                'timestamp': timestamp,
                'request': request,
                'prediction': prediction
            }
            
            # This would log to database or file
            logger.info(f"Prediction request logged: {log_data}")
            
        except Exception as e:
            logger.error(f"Error logging prediction request: {e}")
    
    def run(self, host: str = "0.0.0.0", port: int = 8000, debug: bool = False) -> None:
        """Run the FastAPI application."""
        uvicorn.run(
            self.app,
            host=host,
            port=port,
            debug=debug,
            log_level="info"
        )


# Create global API instance
api = CrimePredictionAPI()


def create_app() -> FastAPI:
    """Create and return FastAPI application."""
    return api.app


def main():
    """Main function to run the API server."""
    api.run()


if __name__ == "__main__":
    main()
