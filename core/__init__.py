"""
Core simulation components for PyAirline RM.

This module provides:
- Simulator: Main event-driven simulation engine
- SimulationConfig: Configuration parameters for simulations
- SimulationResults: Output data structures for analysis
- EventManager/EventScheduler: Priority-queue based event system
- Data models: Flight, FlightLeg, Booking, Passenger, FareClass

The simulation engine uses a discrete-event architecture where
booking requests, cancellations, and RM optimizations are processed
chronologically via a priority queue.
"""

from core.models import *
from core.events import EventManager, EventScheduler, Event
from core.simulator import Simulator, SimulationConfig, SimulationResults

__all__ = [
    'Simulator',
    'SimulationConfig',
    'SimulationResults',
    'EventManager',
    'EventScheduler',
    'Event',
]
