# PyAirline RM - System Architecture

## Overview

PyAirline RM is a production-grade Airline Revenue Management (RM) simulator built in Python. It simulates the complete lifecycle of airline seat inventory management, from demand generation through booking to flight departure.

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           PRESENTATION LAYER                                 │
├─────────────────────────────────────────────────────────────────────────────┤
│  ┌─────────────────┐      ┌─────────────────┐      ┌─────────────────────┐  │
│  │  Streamlit UI   │◄────►│   FastAPI       │◄────►│  Database Explorer  │  │
│  │   (app.py)      │      │   (api/server)  │      │   (SQLite results)  │  │
│  └─────────────────┘      └─────────────────┘      └─────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────┘
                                     │
                                     ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                           SIMULATION ENGINE                                  │
├─────────────────────────────────────────────────────────────────────────────┤
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │                     CORE SIMULATOR (core/simulator.py)               │    │
│  │  ┌───────────────┐  ┌───────────────┐  ┌──────────────────────────┐ │    │
│  │  │ Event Manager │  │ Reservation   │  │ Progress Tracker         │ │    │
│  │  │ (events.py)   │  │ System        │  │                          │ │    │
│  │  └───────────────┘  └───────────────┘  └──────────────────────────┘ │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────────────┘
                                     │
         ┌───────────────────────────┼───────────────────────────┐
         ▼                           ▼                           ▼
┌─────────────────┐        ┌─────────────────┐        ┌─────────────────┐
│ DEMAND MODULE   │        │ RM MODULE       │        │ COMPETITION     │
├─────────────────┤        ├─────────────────┤        ├─────────────────┤
│ • Generator     │        │ • EMSR-b/a      │        │ • Airline Agent │
│ • Forecaster    │        │ • Bid Price     │        │ • Market        │
│ • Elasticity    │        │ • Network LP    │        │ • Strategies    │
└─────────────────┘        │ • Unconstraining│        └─────────────────┘
                           └─────────────────┘
         │                           │                           │
         ▼                           ▼                           ▼
┌─────────────────┐        ┌─────────────────┐        ┌─────────────────┐
│ CHOICE MODULE   │        │ OVERBOOKING     │        │ INVENTORY       │
├─────────────────┤        ├─────────────────┤        ├─────────────────┤
│ • MNL Model     │        │ • No-show Model │        │ • Network Opt   │
│ • FRAT5         │        │ • Critical      │        │ • Virtual Nest  │
│ • Buy-up/down   │        │   Fractile      │        │                 │
└─────────────────┘        └─────────────────┘        └─────────────────┘
```

## Module Descriptions

### 1. Core Module (`core/`)

The foundation of the simulation engine.

| File | Purpose | Key Classes |
|------|---------|-------------|
| `models.py` | Data structures | `Airport`, `Route`, `FlightSchedule`, `FlightDate`, `Booking`, `Customer` |
| `simulator.py` | Main engine | `Simulator`, `SimulationConfig`, `SimulationResults` |
| `events.py` | Event queue | `Event`, `EventManager`, `BookingRequestEvent` |
| `reservation.py` | Booking system | `ReservationSystem` |
| `database.py` | SQLite storage | Database read/write operations |
| `data_export.py` | CSV exports | Export bookings, flights, metrics |

### 2. Demand Module (`demand/`)

Generates realistic passenger demand.

| File | Purpose | Key Classes |
|------|---------|-------------|
| `generator.py` | Booking requests | `DemandGenerator`, `DemandStreamConfig` |
| `forecaster.py` | Demand prediction | `DemandForecaster`, `ForecastMethod` |
| `elasticity.py` | Price sensitivity | `ElasticityModel` |

### 3. Revenue Management Module (`rm/`)

Seat inventory optimization algorithms.

| File | Purpose | Key Classes |
|------|---------|-------------|
| `optimizer.py` | EMSR algorithms | `EMSRbOptimizer`, `DemandForecast` |
| `bid_price_optimizer.py` | Bid price control | `BidPriceOptimizer` |
| `network_optimizer.py` | O-D control | `NetworkLPOptimizer` |
| `unconstraining.py` | True demand | `DemandUnconstrainer` |

### 4. Choice Module (`choice/`)

Customer choice modeling.

| File | Purpose | Key Classes |
|------|---------|-------------|
| `models.py` | Choice models | `MultinomialLogitModel`, `UtilityFunction` |
| `frat5.py` | FRAT5 curves | `FRAT5Model` |

### 5. Competition Module (`competition/`)

Multi-airline competitive simulation.

| File | Purpose | Key Classes |
|------|---------|-------------|
| `airline.py` | Airline agents | `Airline`, `CompetitiveStrategy` |
| `market.py` | Market dynamics | `Market` |
| `strategies.py` | Pricing strategies | Strategy implementations |

### 6. Overbooking Module (`overbooking/`)

Overbooking optimization.

| File | Purpose | Key Classes |
|------|---------|-------------|
| `optimizer.py` | Overbooking calc | `OverbookingOptimizer`, `NoShowModel` |

### 7. API Module (`api/`)

REST API for the simulator.

| File | Purpose | Endpoints |
|------|---------|-----------|
| `server.py` | FastAPI server | `/simulations`, `/airports`, `/health` |

---

## Data Flow

### Simulation Lifecycle

```
1. INITIALIZATION
   ├── Load configuration (SimulationConfig)
   ├── Create network (airports, routes)
   ├── Initialize airlines with schedules
   └── Setup demand streams

2. DEMAND GENERATION
   ├── Generate booking requests (Poisson process)
   ├── Assign customer segments (business/leisure)
   ├── Set willingness-to-pay (log-normal distribution)
   └── Add to event queue

3. EVENT PROCESSING (Discrete Event Simulation)
   │
   │  ┌─────────────────────────────────────────┐
   │  │          EVENT LOOP                      │
   │  │  while events in queue:                  │
   │  │    event = queue.pop()                   │
   │  │    process(event)                        │
   │  └─────────────────────────────────────────┘
   │
   ├── BOOKING_REQUEST
   │   ├── Find available flights
   │   ├── Apply choice model (MNL)
   │   ├── Check booking limits
   │   └── Create booking or reject
   │
   ├── RM_OPTIMIZATION (periodic)
   │   ├── Forecast demand
   │   ├── Run EMSR-b
   │   └── Update booking limits
   │
   ├── PRICE_UPDATE (dynamic pricing)
   │   └── Adjust fares based on demand
   │
   └── CANCELLATION / NO_SHOW
       └── Update inventory

4. RESULTS COLLECTION
   ├── Calculate KPIs (revenue, load factor, yield)
   ├── Export to SQLite database
   └── Generate CSV reports
```

---

## Key Algorithms

### EMSR-b (Expected Marginal Seat Revenue - variant B)

The industry-standard algorithm for nested booking limits.

```
Algorithm:
1. Order fare classes from highest to lowest fare
2. For classes j = 1 to n-1:
   a. Aggregate demand for classes 1..j
   b. Calculate weighted average fare for classes 1..j
   c. Find protection level using Littlewood's rule:
      P(D_aggregate > y) = f_{j+1} / f_avg
3. Set booking limits as: BL_j = Capacity - Σ(protection levels)
```

### Multinomial Logit (MNL) Choice Model

Utility-based customer choice:

```
U_i = β_price × price_i + β_time × time_i + ε_i

P(choose i) = exp(U_i) / Σ exp(U_j)
```

### Overbooking (Critical Fractile)

Optimal overbooking limit:

```
P(shows ≤ capacity) = (fare - denied_boarding_cost) / fare
```

---

## Database Schema

### Simulation Results (SQLite)

```sql
-- Flights table
CREATE TABLE flights (
    flight_code TEXT,
    departure_date DATE,
    origin TEXT,
    destination TEXT,
    capacity INTEGER,
    bookings INTEGER,
    revenue REAL
);

-- Bookings table  
CREATE TABLE bookings (
    booking_id TEXT PRIMARY KEY,
    flight_code TEXT,
    departure_date DATE,
    origin TEXT,
    destination TEXT,
    cabin_class TEXT,
    booking_class TEXT,
    fare REAL,
    total_paid REAL,
    is_cancelled INTEGER
);

-- Customers table
CREATE TABLE customers (
    customer_id TEXT PRIMARY KEY,
    segment TEXT,
    wtp REAL,
    ...
);
```

---

## Configuration Reference

### SimulationConfig Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `start_date` | date | today | Simulation start |
| `end_date` | date | today+90d | Simulation end |
| `random_seed` | int | 42 | Random seed |
| `rm_method` | str | "EMSR-b" | RM algorithm |
| `forecast_method` | str | "pickup" | Forecast method |
| `choice_model` | str | "mnl" | Choice model |
| `overbooking_enabled` | bool | True | Enable overbooking |
| `dynamic_pricing` | bool | True | Dynamic pricing |
| `use_db` | bool | True | Store to SQLite |

### Demand Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `demand_mean` | float | 100.0 | Mean daily demand |
| `demand_std` | float | 20.0 | Demand std dev |
| `business_proportion` | float | 0.30 | % business travelers |
| `business_wtp` | float | 800.0 | Business WTP mean |
| `leisure_wtp` | float | 300.0 | Leisure WTP mean |

---

## Performance Considerations

1. **Database Indexing**: Index on `(flight_code, departure_date)` for fast queries
2. **Event Queue**: Priority queue for O(log n) event processing
3. **Batch Processing**: Process multiple booking requests per flight together
4. **Memory**: Store only active flights in memory; archive completed ones

---

## Extension Points

1. **Custom Choice Models**: Implement `BaseChoiceModel` interface
2. **New RM Algorithms**: Extend `BaseOptimizer` class
3. **Additional Airlines**: Add to `competition/airline.py`
4. **Custom Demand Patterns**: Configure `DemandStreamConfig`
