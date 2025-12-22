"""
FastAPI REST API module for PyAirline RM.

This module provides:
- REST endpoints for simulation management
- Airport database queries
- Simulation results retrieval
- Database table exploration

The API server runs on localhost:8000 and provides a programmatic
interface to the simulation engine, complementing the Streamlit UI.

Endpoints:
- POST /simulations - Start a new simulation
- GET /simulations/{id}/status - Check simulation progress
- GET /simulations/{id}/results - Get simulation results
- GET /airports/{code} - Get airport information
- GET /health - API health check
"""