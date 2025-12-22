"""
PyAirline RM - Advanced Airline Revenue Management Simulator.

A production-ready, realistic airline revenue management simulator featuring:
- Multi-airline competition with 6 different strategies
- Network revenue management with O-D control and virtual nesting
- ML-based forecasting (Neural Networks, XGBoost, Ensemble)
- Overbooking optimization with no-show modeling
- Multinomial Logit (MNL) customer choice models
- Event-driven simulation architecture

Quick Start:
    from pyairline_rm import Simulator, SimulationConfig
    
    config = SimulationConfig(
        start_date=date(2025, 1, 1),
        end_date=date(2025, 1, 31),
        rm_method='EMSR-b'
    )
    
    simulator = Simulator(config)
    results = simulator.run()

For full documentation, see:
    - docs/ARCHITECTURE.md - System architecture
    - docs/API_REFERENCE.md - REST API documentation
    - docs/DEVELOPER_GUIDE.md - Development guide
    - examples/ - Example scripts
"""

__version__ = "1.0.0"
__author__ = "Ajit Kumar"
__license__ = "MIT"

from core.simulator import Simulator, SimulationConfig, SimulationResults
from core.models import *
from core.events import EventManager

__all__ = [
    'Simulator',
    'SimulationConfig',
    'SimulationResults',
    'EventManager',
]
