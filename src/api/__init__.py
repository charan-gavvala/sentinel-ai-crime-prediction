"""API module for FastAPI REST endpoints."""

from .fastapi_app import CrimePredictionAPI, create_app, main

__all__ = ['CrimePredictionAPI', 'create_app', 'main']
