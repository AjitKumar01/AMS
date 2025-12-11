
import sys
import os
from datetime import date, timedelta, time
import logging
import cProfile
import pstats
import io

# Add parent directory to path
sys.path.insert(0, os.getcwd())

from core.models import (
    Airport, Route, FlightSchedule, Aircraft, CabinClass, 
    BookingClass, CustomerSegment
)
from core.simulator import Simulator, SimulationConfig, SimulationMode
from demand.generator import DemandStreamConfig, MultiStreamDemandGenerator, generate_holidays_for_route
from core.events import EventType, BookingRequestEvent

def profile_simulation():
    # Setup basic logging
    logging.basicConfig(level=logging.WARNING)
    logger = logging.getLogger("ProfileSimulation")
    
    logger.info("Setting up Profiling Simulation (10 Days)...")
    
    # 1. Define Network
    lhr = Airport("LHR", "London Heathrow", "London", "GB", "Europe/London", 51.47, -0.45)
    jfk = Airport("JFK", "John F. Kennedy", "New York", "US", "US/Eastern", 40.64, -73.77)
    lax = Airport("LAX", "Los Angeles", "Los Angeles", "US", "US/Pacific", 33.94, -118.40)
    
    airports = [lhr, jfk, lax]
    
    routes = [
        Route(lhr, jfk, 5540),
        Route(jfk, lax, 3980)
    ]
    
    b777_capacity = {
        CabinClass.FIRST: 8,
        CabinClass.BUSINESS: 40,
        CabinClass.PREMIUM_ECONOMY: 24,
        CabinClass.ECONOMY: 200
    }
    b777 = Aircraft("B777", "Boeing 777", b777_capacity)
    
    start_date = date(2025, 1, 1)
    end_date = start_date + timedelta(days=10) # Run for 10 days
    
    sched1 = FlightSchedule(
        "BA", "100", routes[0], 
        time(10, 0), time(13, 0), 
        [0, 1, 2, 3, 4, 5, 6], b777, 
        start_date, end_date
    )
    
    sched2 = FlightSchedule(
        "BA", "200", routes[1], 
        time(15, 0), time(18, 0), 
        [0, 1, 2, 3, 4, 5, 6], b777, 
        start_date, end_date
    )
    
    schedules = [sched1, sched2]
    
    # 2. Configure Demand
    config1 = DemandStreamConfig("LHR-JFK", lhr, jfk, mean_daily_demand=250, demand_std=50, business_proportion=0.4)
    config2 = DemandStreamConfig("JFK-LAX", jfk, lax, mean_daily_demand=250, demand_std=50, business_proportion=0.3)
    config3 = DemandStreamConfig("LHR-LAX", lhr, lax, mean_daily_demand=50, demand_std=20, business_proportion=0.2)
    
    demand_generator = MultiStreamDemandGenerator([config1, config2, config3], random_seed=42)
    
    # 3. Configure Simulation
    sim_config = SimulationConfig(
        start_date=start_date,
        end_date=start_date + timedelta(days=3), # Reduce to 3 days for quick profiling
        rm_method="LP",
        rm_optimization_frequency="daily",
        forecast_method="pickup",
        export_log=False,
        log_level="INFO", # Enable INFO logging to see progress
        output_dir="simulation_results",
        save_snapshots=False,
        progress_bar=True
    )
    
    # 4. Initialize Simulator
    sim = Simulator(sim_config, schedules, routes, airports)
    
    # Generate requests
    print("Generating demand...")
    requests = demand_generator.generate_all_requests(start_date, end_date)
    print(f"Generated {len(requests)} requests.")
    
    for req in requests:
        stream_id = f"{req.origin.code}-{req.destination.code}"
        sim.event_manager.create_and_add_event(
            timestamp=req.request_time,
            event_type=EventType.BOOKING_REQUEST,
            data=BookingRequestEvent(request=req, demand_stream_id=stream_id)
        )
        
    # 5. Run Simulation with Profiling
    print("Starting simulation with profiling...")
    
    pr = cProfile.Profile()
    pr.enable()
    
    sim.run()
    
    pr.disable()
    
    s = io.StringIO()
    sortby = pstats.SortKey.CUMULATIVE
    ps = pstats.Stats(pr, stream=s).sort_stats(sortby)
    ps.print_stats(30)
    print(s.getvalue())

if __name__ == "__main__":
    profile_simulation()
