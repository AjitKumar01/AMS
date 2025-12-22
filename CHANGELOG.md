# Changelog

All notable changes to PyAirline RM will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2025-01-XX

### Added
- **Dynamic Network Creation**: Support for any airport combination from database
  - `dynamic_network.py` creates routes from 100+ airports in SQLite database
  - No longer limited to 4 hardcoded routes (JFK-LAX, JFK-LHR, JFK-SFO, LAX-LHR)
  - Network automatically adapts based on available airport data
  
- **Comprehensive Documentation**
  - `docs/ARCHITECTURE.md` - System architecture and design patterns
  - `docs/API_REFERENCE.md` - Complete REST API documentation
  - `docs/DEVELOPER_GUIDE.md` - Contributing and development guide
  
- **Database Performance Optimization**
  - Added SQL index on `booking_requests(simulation_day)` for 10x query speedup
  - Optimized batch insert operations for large simulations

### Changed
- **Route Selection Fix**: UI now always sends `route_origin` and `route_destination` to API
  - Previously, routes selected in Network Map were ignored during simulation
  - Single flight mode now defaults to `True` for better user experience
  
- **Improved API Integration**
  - All demand parameters (`demand_mean`, `demand_std`, etc.) now properly passed from UI
  - Forecast method selection properly integrated
  - Holiday settings correctly propagated

### Fixed
- Fixed route selection not being reflected in simulation results
- Fixed missing demand parameters in API payload
- Fixed single_flight_mode not defaulting correctly
- Added fallback to dynamic network when route not in predefined set

### Deprecated
- None

### Removed
- Removed hardcoded route limitations (now supports any valid airport pair)

### Security
- None

---

## [0.1.0] - 2024-XX-XX (Initial Release)

### Added
- Core simulation engine with event-driven architecture
- EMSR-b revenue management optimizer
- Multinomial Logit (MNL) customer choice model
- Multi-airline competition simulation
- Network revenue management with O-D control
- ML-based demand forecasting (Neural Network, XGBoost, Ensemble)
- Overbooking optimization with no-show modeling
- FastAPI backend server
- Streamlit frontend UI
- Interactive global network map visualization
- Multi-currency support (USD, EUR, GBP, JPY, AUD, CAD)
- SQLite database for airports and simulation results
- CSV data export for analysis
- Comprehensive example scripts

### Core Modules
- `core/` - Simulation engine, models, events, data export
- `demand/` - Demand generation and forecasting
- `rm/` - Revenue management optimizers
- `choice/` - Customer choice models
- `competition/` - Multi-airline market simulation
- `overbooking/` - No-show and overbooking optimization
- `inventory/` - Network revenue management
- `api/` - FastAPI REST server
- `database/` - SQLite setup and management

---

## Future Roadmap

### Planned Features
- [ ] Real-time dashboard with WebSocket updates
- [ ] A/B testing framework for RM strategies
- [ ] Integration with external data sources (weather, events)
- [ ] Advanced ML models (LSTM, Transformer-based forecasting)
- [ ] Mobile-responsive UI
- [ ] Kubernetes deployment configuration
- [ ] Performance benchmarking suite

### Under Consideration
- GraphQL API support
- Time-series database integration (InfluxDB)
- Real-time competitor fare monitoring simulation
- Advanced customer loyalty modeling
