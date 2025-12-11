
import sys
import os
from datetime import date, timedelta
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Add parent directory to path
sys.path.insert(0, os.getcwd())

from core.models import Airport, Route
from demand.generator import DemandStreamConfig, MultiStreamDemandGenerator, generate_holidays_for_route

def verify_seasonality():
    print("Generating 2 years of demand data...")
    
    # 1. Setup Route (US -> UK)
    jfk = Airport(code="JFK", name="JFK", city="NYC", country="US", lat=0, lon=0, timezone="US/Eastern")
    lhr = Airport(code="LHR", name="London", city="London", country="GB", lat=0, lon=0, timezone="Europe/London")
    
    # 2. Configure Demand
    start_date = date(2025, 1, 1)
    end_date = date(2026, 12, 31)
    years = [2025, 2026]
    
    holidays = generate_holidays_for_route(years, "US", "GB")
    
    config = DemandStreamConfig(
        stream_id="JFK-LHR",
        origin=jfk,
        destination=lhr,
        mean_daily_demand=100.0,
        demand_std=10.0, # Low std to make patterns clearer
        holidays=holidays,
        # Explicit Weekly Pattern for verification
        day_of_week_pattern={
            0: 1.0, # Mon
            1: 0.8, # Tue (Low)
            2: 0.8, # Wed (Low)
            3: 1.0, # Thu
            4: 1.3, # Fri (Peak)
            5: 0.9, # Sat
            6: 1.1  # Sun
        }
        # seasonality will be auto-set to Northern Hemisphere (Summer Peak)
    )
    
    generator = MultiStreamDemandGenerator([config], random_seed=42)
    
    # 3. Generate
    requests = generator.generate_all_requests(start_date, end_date)
    print(f"Generated {len(requests)} requests.")
    
    # 4. Convert to DataFrame
    data = []
    for r in requests:
        data.append({
            'departure_date': r.departure_date,
            'request_time': r.request_time,
            'party_size': r.party_size
        })
    
    df = pd.DataFrame(data)
    df['departure_date'] = pd.to_datetime(df['departure_date'])
    
    # Group by departure date to get daily demand
    daily_demand = df.groupby('departure_date').size().reset_index(name='demand')
    daily_demand['month'] = daily_demand['departure_date'].dt.month
    daily_demand['dow'] = daily_demand['departure_date'].dt.dayofweek
    daily_demand['day_name'] = daily_demand['departure_date'].dt.day_name()
    
    # --- Analysis 1: Monthly Seasonality ---
    print("\n--- Monthly Seasonality (Northern Hemisphere) ---")
    monthly_avg = daily_demand.groupby('month')['demand'].mean()
    print(monthly_avg)
    
    # Check if July (7) > Jan (1)
    if monthly_avg[7] > monthly_avg[1]:
        print("✅ Confirmed: Summer Peak (July) > Winter Low (Jan)")
    else:
        print("❌ Failed: Summer Peak not observed")
        
    # --- Analysis 2: Weekly Seasonality ---
    print("\n--- Weekly Seasonality ---")
    weekly_avg = daily_demand.groupby('day_name')['demand'].mean().reindex(
        ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    )
    print(weekly_avg)
    
    # Check if Friday > Tuesday
    if weekly_avg['Friday'] > weekly_avg['Tuesday']:
        print("✅ Confirmed: Friday Peak > Tuesday Low")
    else:
        print("❌ Failed: Weekly pattern not observed")

    # --- Analysis 3: Holiday Seasonality ---
    print("\n--- Holiday Seasonality ---")
    # Check Christmas (Dec 25) vs Dec 10 (Normal)
    # Note: Dec 25 might be low (travel on day), but days around it high.
    # Let's check Dec 23 vs Dec 10
    
    dec_23_demand = daily_demand[
        (daily_demand['departure_date'].dt.month == 12) & 
        (daily_demand['departure_date'].dt.day == 23)
    ]['demand'].mean()
    
    dec_10_demand = daily_demand[
        (daily_demand['departure_date'].dt.month == 12) & 
        (daily_demand['departure_date'].dt.day == 10)
    ]['demand'].mean()
    
    print(f"Dec 23 Avg Demand: {dec_23_demand:.1f}")
    print(f"Dec 10 Avg Demand: {dec_10_demand:.1f}")
    
    if dec_23_demand > dec_10_demand:
        print("✅ Confirmed: Holiday Peak (Dec 23) > Normal Day (Dec 10)")
    else:
        print("❌ Failed: Holiday pattern not observed")

    # Plotting
    plt.figure(figsize=(15, 10))
    
    # Plot 1: Daily Demand Time Series
    plt.subplot(3, 1, 1)
    plt.plot(daily_demand['departure_date'], daily_demand['demand'], alpha=0.6, label='Daily Demand')
    # Smooth line
    plt.plot(daily_demand['departure_date'], daily_demand['demand'].rolling(window=7).mean(), color='red', label='7-Day Moving Avg')
    plt.title('Daily Demand (2 Years) - Showing Seasonality & Holidays')
    plt.legend()
    
    # Plot 2: Monthly Boxplot
    plt.subplot(3, 1, 2)
    sns.boxplot(x='month', y='demand', data=daily_demand)
    plt.title('Monthly Seasonality Distribution')
    
    # Plot 3: Weekly Boxplot
    plt.subplot(3, 1, 3)
    sns.boxplot(x='day_name', y='demand', data=daily_demand, order=['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'])
    plt.title('Weekly Seasonality Distribution')
    
    plt.tight_layout()
    plt.savefig('simulation_results/seasonality_verification.png')
    print("\nSaved verification plot to simulation_results/seasonality_verification.png")

if __name__ == "__main__":
    verify_seasonality()
