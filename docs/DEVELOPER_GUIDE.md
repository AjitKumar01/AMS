# PyAirline RM - Developer Guide

## Table of Contents

1. [Project Structure](#project-structure)
2. [Setting Up Development Environment](#setting-up-development-environment)
3. [Running Tests](#running-tests)
4. [Adding New Features](#adding-new-features)
5. [Code Style](#code-style)
6. [Common Patterns](#common-patterns)
7. [Debugging Tips](#debugging-tips)

---

## Project Structure

```
pyairline_rm/
├── api/                    # REST API server
│   └── server.py           # FastAPI application
├── choice/                 # Customer choice models
│   ├── models.py           # MNL, utility functions
│   └── frat5.py            # FRAT5 fare ratio curves
├── competition/            # Multi-airline competition
│   ├── airline.py          # Airline agent class
│   ├── market.py           # Market dynamics
│   └── strategies.py       # Competitive strategies
├── core/                   # Core simulation engine
│   ├── models.py           # Data models (Airport, Flight, etc.)
│   ├── simulator.py        # Main simulation engine
│   ├── events.py           # Event queue management
│   ├── reservation.py      # Booking system
│   ├── database.py         # SQLite persistence
│   └── data_export.py      # CSV export utilities
├── database/               # Airport database
│   ├── airports.db         # SQLite database
│   └── setup_airports.py   # Database initialization
├── demand/                 # Demand generation & forecasting
│   ├── generator.py        # Booking request generation
│   ├── forecaster.py       # Demand forecasting
│   └── elasticity.py       # Price elasticity
├── docs/                   # Documentation
├── examples/               # Example scripts
├── inventory/              # Inventory management
│   └── network.py          # Network optimization
├── overbooking/            # Overbooking module
│   └── optimizer.py        # No-show modeling
├── rm/                     # Revenue management
│   ├── optimizer.py        # EMSR algorithms
│   ├── bid_price_optimizer.py
│   ├── network_optimizer.py
│   └── unconstraining.py   # Demand unconstraining
├── simulation_results/     # Output databases
├── ui/                     # Alternative UI
├── app.py                  # Streamlit frontend
├── dynamic_network.py      # Dynamic route creation
├── requirements.txt        # Dependencies
└── setup.py                # Package setup
```

---

## Setting Up Development Environment

### Prerequisites

- Python 3.9+ (3.11 recommended)
- Git
- Virtual environment (venv or conda)

### Installation

```bash
# Clone repository
git clone https://github.com/AjitKumar01/AMS.git
cd AMS

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install in development mode
pip install -e ".[dev]"

# Initialize airport database
python database/setup_airports.py
```

### IDE Setup

**VS Code** (recommended):
```json
// .vscode/settings.json
{
    "python.defaultInterpreterPath": "./venv/bin/python",
    "python.formatting.provider": "black",
    "python.linting.enabled": true,
    "python.linting.flake8Enabled": true,
    "python.linting.mypyEnabled": true
}
```

---

## Running Tests

### Unit Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=core --cov=rm --cov=demand --cov-report=html

# Run specific test file
pytest test_features.py

# Run with verbose output
pytest -v

# Run specific test
pytest test_features.py::test_emsr_optimization
```

### Integration Tests

```bash
# Run integration test
python run_integration_test.py

# Run commercial verification
python run_commercial_verification.py
```

### Validation Scripts

```bash
# Validate simulation logic
python validate_logic.py

# Validate full simulation
python validate_simulation.py
```

---

## Adding New Features

### Adding a New RM Algorithm

1. Create optimizer in `rm/`:

```python
# rm/my_optimizer.py
from dataclasses import dataclass
from typing import List, Dict
from core.models import FlightDate, BookingClass, RMControl

class MyOptimizer:
    """My custom RM optimizer."""
    
    def __init__(self, param1: float = 1.0):
        self.param1 = param1
    
    def optimize(
        self,
        flight_date: FlightDate,
        forecasts: List[DemandForecast],
        fares: Dict[BookingClass, float]
    ) -> RMControl:
        """
        Run optimization.
        
        Args:
            flight_date: Flight to optimize
            forecasts: Demand forecasts by class
            fares: Fare by booking class
            
        Returns:
            RMControl with booking limits
        """
        # Your algorithm here
        booking_limits = {}
        protection_levels = {}
        
        # ... implementation ...
        
        return RMControl(
            flight_date=flight_date,
            booking_limits=booking_limits,
            protection_levels=protection_levels,
            optimization_method="MyAlgorithm"
        )
```

2. Register in simulator:

```python
# core/simulator.py - in _setup_rm_optimizer()
if self.config.rm_method == "MyAlgorithm":
    from rm.my_optimizer import MyOptimizer
    self.rm_optimizer = MyOptimizer()
```

3. Add to API:

```python
# api/server.py - in SimulationRequest
rm_method: str = Field(default="EMSR-b", 
    description="RM algorithm: EMSR-b, EMSR-a, BidPrice, MyAlgorithm")
```

### Adding a New Choice Model

1. Implement in `choice/models.py`:

```python
class MyChoiceModel(BaseChoiceModel):
    """Custom choice model."""
    
    def choose(
        self,
        customer: Customer,
        alternatives: List[TravelSolution]
    ) -> Optional[TravelSolution]:
        """
        Select travel solution for customer.
        
        Args:
            customer: Customer making choice
            alternatives: Available options
            
        Returns:
            Selected solution or None if no purchase
        """
        # Your logic here
        pass
```

2. Register in simulator.

### Adding a New Demand Pattern

```python
# demand/generator.py

def get_my_seasonality() -> Dict[int, float]:
    """Custom seasonality pattern."""
    return {
        1: 0.8,   # January
        2: 0.9,   # February
        # ... etc
    }

# Use in DemandStreamConfig
config = DemandStreamConfig(
    stream_id="my-stream",
    origin=jfk,
    destination=lax,
    seasonality=get_my_seasonality()
)
```

---

## Code Style

### General Guidelines

- **PEP 8** compliance
- **Type hints** for all function signatures
- **Docstrings** for all public functions (Google style)
- **Black** for formatting
- **120 character** line limit

### Example

```python
def calculate_protection_level(
    fare_ratio: float,
    demand_mean: float,
    demand_std: float,
    capacity: int
) -> int:
    """
    Calculate protection level using Littlewood's rule.
    
    Uses the inverse of the demand distribution to find the
    protection level where the probability of selling equals
    the fare ratio.
    
    Args:
        fare_ratio: Ratio of lower class fare to higher class fare.
        demand_mean: Mean demand for higher class.
        demand_std: Standard deviation of demand.
        capacity: Total capacity available.
        
    Returns:
        Protection level (number of seats to protect).
        
    Raises:
        ValueError: If fare_ratio not in (0, 1].
        
    Example:
        >>> calc_protection_level(0.7, 50.0, 15.0, 150)
        42
    """
    if not 0 < fare_ratio <= 1:
        raise ValueError(f"fare_ratio must be in (0, 1], got {fare_ratio}")
    
    # Littlewood's rule: P(D > y) = f_low / f_high
    critical_probability = 1 - fare_ratio
    
    # Inverse normal distribution
    from scipy import stats
    protection = stats.norm.ppf(critical_probability, demand_mean, demand_std)
    
    return min(capacity, max(0, int(protection)))
```

### Naming Conventions

| Type | Convention | Example |
|------|------------|---------|
| Classes | PascalCase | `FlightDate`, `EMSRbOptimizer` |
| Functions | snake_case | `calculate_bid_price`, `get_forecast` |
| Constants | UPPER_SNAKE | `MAX_CAPACITY`, `DEFAULT_FARE` |
| Private | _underscore | `_internal_method` |
| Modules | snake_case | `demand_generator.py` |

---

## Common Patterns

### Event-Driven Simulation

```python
# Creating and scheduling events
event = Event(
    timestamp=booking_request.request_time,
    event_type=EventType.BOOKING_REQUEST,
    priority=EventPriority.NORMAL.value,
    data=BookingRequestEvent(request=booking_request, demand_stream_id="JFK-LAX")
)
event_manager.add_event(event)

# Processing events
while event_manager.has_events():
    event = event_manager.get_next_event()
    if event.event_type == EventType.BOOKING_REQUEST:
        self._process_booking_request(event)
    elif event.event_type == EventType.RM_OPTIMIZATION:
        self._process_rm_optimization(event)
```

### Configuration Objects

```python
# Use dataclasses for configuration
@dataclass
class SimulationConfig:
    start_date: date = field(default_factory=date.today)
    end_date: date = field(default_factory=lambda: date.today() + timedelta(days=90))
    rm_method: str = "EMSR-b"
    
# Pass config to components
simulator = Simulator(config=config, schedules=schedules, routes=routes)
```

### Factory Pattern for Airports/Routes

```python
# dynamic_network.py
def create_dynamic_network(origin_code: str, dest_code: str) -> Dict:
    """Factory for creating routes from airport codes."""
    origin = get_airport_from_db(origin_code)
    destination = get_airport_from_db(dest_code)
    
    if not origin or not destination:
        return None
    
    route = Route(origin=origin, destination=destination, 
                  distance_km=calculate_distance_km(...))
    
    return {
        'route': route,
        'airports': [origin, destination],
        ...
    }
```

---

## Debugging Tips

### Enable Verbose Logging

```python
import logging
logging.basicConfig(level=logging.DEBUG)

# Or for specific module
logging.getLogger('core.simulator').setLevel(logging.DEBUG)
```

### Inspect Simulation State

```python
# In simulator, add breakpoint
def _process_booking_request(self, event):
    request = event.data.request
    
    # Debug: inspect state
    import pdb; pdb.set_trace()
    
    # Or log
    self.logger.debug(f"Processing request: {request}")
    self.logger.debug(f"Available flights: {len(available_flights)}")
```

### Check Database Contents

```python
import sqlite3

conn = sqlite3.connect("simulation_results/abc123.db")
cursor = conn.cursor()

# Check bookings
cursor.execute("SELECT COUNT(*) FROM bookings")
print(f"Total bookings: {cursor.fetchone()[0]}")

# Check by route
cursor.execute("""
    SELECT origin, destination, COUNT(*) 
    FROM bookings 
    GROUP BY origin, destination
""")
for row in cursor.fetchall():
    print(f"{row[0]}-{row[1]}: {row[2]} bookings")

conn.close()
```

### Profile Performance

```python
import cProfile
import pstats

profiler = cProfile.Profile()
profiler.enable()

# Run simulation
simulator.run()

profiler.disable()
stats = pstats.Stats(profiler)
stats.sort_stats('cumulative')
stats.print_stats(20)  # Top 20 functions
```

### Common Issues

| Issue | Cause | Solution |
|-------|-------|----------|
| No bookings generated | Empty demand streams | Check `route_origin`/`route_destination` |
| Simulation hangs | Slow DB queries | Add database indexes |
| Wrong route simulated | UI not sending route | Always send `route_origin`/`route_destination` |
| Import errors | Missing path | Check `sys.path.insert()` |
| Memory issues | Large date range | Reduce simulation period or enable DB storage |

---

## Contributing

1. Fork the repository
2. Create feature branch: `git checkout -b feature/my-feature`
3. Make changes with tests
4. Run linting: `black . && flake8`
5. Run tests: `pytest`
6. Commit: `git commit -m "Add my feature"`
7. Push: `git push origin feature/my-feature`
8. Create Pull Request

### PR Checklist

- [ ] Code follows style guide
- [ ] Tests pass
- [ ] Documentation updated
- [ ] No breaking changes (or documented)
- [ ] Changelog updated
