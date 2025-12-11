
import sys
import os
from datetime import date, timedelta, time
import logging

# Add parent directory to path
sys.path.insert(0, os.getcwd())

from core.models import (
    Airport, Route, FlightSchedule, Aircraft, CabinClass, 
    BookingClass, CustomerSegment
)
from core.simulator import Simulator, SimulationConfig, SimulationMode
from demand.generator import DemandStreamConfig, MultiStreamDemandGenerator, generate_holidays_for_route

def run_commercial_verification():
    # Setup basic logging for initialization
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    logger = logging.getLogger("CommercialVerification")
    
    logger.info("Setting up Commercial-Grade Verification Simulation...")
    
    # 1. Define Network (Hub-and-Spoke)
    # LHR -> JFK (Hub) -> LAX
    lhr = Airport("LHR", "London Heathrow", "London", "GB", "Europe/London", 51.47, -0.45)
    jfk = Airport("JFK", "John F. Kennedy", "New York", "US", "US/Eastern", 40.64, -73.77)
    lax = Airport("LAX", "Los Angeles", "Los Angeles", "US", "US/Pacific", 33.94, -118.40)
    
    airports = [lhr, jfk, lax]
    
    # Routes
    route_lhr_jfk = Route(lhr, jfk, 5540)
    route_jfk_lax = Route(jfk, lax, 3980)
    routes = [route_lhr_jfk, route_jfk_lax]
    
    # Aircraft (B777)
    b777_capacity = {
        CabinClass.FIRST: 8,
        CabinClass.BUSINESS: 40,
        CabinClass.PREMIUM_ECONOMY: 24,
        CabinClass.ECONOMY: 200
    }
    b777 = Aircraft("B777", "Boeing 777", b777_capacity)
    
    # Schedules (Daily)
    start_date = date(2025, 1, 1)
    end_date = date(2025, 2, 1) # 1 Month for verification
    
    # Flight 1: LHR -> JFK (Arrives 13:00)
    sched1 = FlightSchedule(
        "BA", "100", route_lhr_jfk, 
        time(10, 0), time(13, 0), 
        [0, 1, 2, 3, 4, 5, 6], b777, 
        start_date, end_date
    )
    
    # Flight 2: JFK -> LAX (Departs 15:00 - Connection)
    sched2 = FlightSchedule(
        "BA", "200", route_jfk_lax, 
        time(15, 0), time(18, 0), 
        [0, 1, 2, 3, 4, 5, 6], b777, 
        start_date, end_date
    )
    
    schedules = [sched1, sched2]
    
    # 2. Configure Demand
    # We need high demand to trigger constraints and test LP/Unconstraining
    
    # Stream 1: LHR-JFK (Local)
    # High demand, competes for Flight 1
    config1 = DemandStreamConfig(
        "LHR-JFK", lhr, jfk,
        mean_daily_demand=250, # Near capacity (272)
        demand_std=50,
        business_proportion=0.4
    )
    
    # Stream 2: JFK-LAX (Local)
    # High demand, competes for Flight 2
    config2 = DemandStreamConfig(
        "JFK-LAX", jfk, lax,
        mean_daily_demand=250,
        demand_std=50,
        business_proportion=0.3
    )
    
    # Stream 3: LHR-LAX (Connecting)
    # Competes for BOTH Flight 1 and Flight 2
    # High value (long haul)
    config3 = DemandStreamConfig(
        "LHR-LAX", lhr, lax,
        mean_daily_demand=50,
        demand_std=20,
        business_proportion=0.2
    )
    
    demand_configs = [config1, config2, config3]
    demand_generator = MultiStreamDemandGenerator(demand_configs, random_seed=42)
    
    # 3. Configure Simulation
    sim_config = SimulationConfig(
        start_date=start_date,
        end_date=end_date,
        rm_method="LP", # Enable Network LP
        rm_optimization_frequency="daily",
        forecast_method="pickup", # Will use unconstraining internally if implemented
        export_log=True,
        log_level="DEBUG", # Enable DEBUG logging to capture RM details
        log_file="simulation_results/commercial_verification.log",
        output_dir="simulation_results",
        save_snapshots=True,
        progress_bar=True
    )
    
    # 4. Initialize Simulator
    sim = Simulator(sim_config, schedules, routes, airports)
    
    # Configure Loggers (After Simulator init, as it resets logging)
    # Silence noisy components
    logging.getLogger("Simulator").setLevel(logging.INFO) # Keep INFO to see BP (which we changed to INFO) but avoid event spam
    logging.getLogger("core").setLevel(logging.INFO)
    
    # Enable DEBUG for RM components to verify math
    logging.getLogger("NetworkLPOptimizer").setLevel(logging.INFO)
    logging.getLogger("DemandUnconstrainer").setLevel(logging.INFO)
    logging.getLogger("DemandForecaster").setLevel(logging.INFO)
    
    # Inject Demand Generator (Monkey Patching for this script as Simulator doesn't own it yet)
    # We need to generate requests and feed them to the simulator's event manager
    logger.info("Generating demand requests...")
    requests = demand_generator.generate_all_requests(start_date, end_date)
    logger.info(f"Generated {len(requests)} booking requests.")
    
    # Add requests to event manager
    from core.events import EventType, BookingRequestEvent
    for req in requests:
        stream_id = f"{req.origin.code}-{req.destination.code}"
        sim.event_manager.create_and_add_event(
            timestamp=req.request_time,
            event_type=EventType.BOOKING_REQUEST,
            data=BookingRequestEvent(request=req, demand_stream_id=stream_id)
        )
        
    # 5. Run Simulation
    logger.info("Starting simulation run...")
    results = sim.run()
    
    logger.info("Simulation completed.")
    print(results.summary())
    
    # 6. Verify Logs for LP and Unconstraining
    verify_logs("simulation_results/commercial_verification.log")

def verify_logs(log_file):
    print("\n--- Verifying Implementation via Logs ---")
    try:
        with open(log_file, 'r') as f:
            logs = f.read()
            
        # Check for LP Optimization
        lp_count = logs.count("Network LP Solved")
        print(f"LP Optimization Runs: {lp_count}")
        if lp_count > 0:
            print("✅ LP Optimizer is active.")
        else:
            print("❌ LP Optimizer did NOT run.")
            
        # Check for Bid Prices
        bp_count = logs.count("(LP): BP=$")
        print(f"Bid Price Updates: {bp_count}")
        if bp_count > 0:
            print("✅ Bid Prices are being generated.")
        else:
            print("❌ Bid Prices not found in logs.")
            
        # Check for Unconstraining (EM Algorithm)
        # Look for "EM converged" or similar logs from DemandUnconstrainer
        em_count = logs.count("EM converged")
        print(f"EM Unconstraining Runs: {em_count}")
        if em_count > 0:
            print("✅ Demand Unconstraining (EM) is active.")
        else:
            print("⚠️ EM Unconstraining did not run (might need more history or full flights).")
            
    except FileNotFoundError:
        print(f"❌ Log file not found: {log_file}")

if __name__ == "__main__":
    run_commercial_verification()
