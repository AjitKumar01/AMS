
import sys
import os
from datetime import date, timedelta
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Add parent directory to path
sys.path.insert(0, os.getcwd())

from core.models import Airport, CustomerSegment
from demand.generator import DemandStreamConfig, MultiStreamDemandGenerator

def analyze_booking_curve():
    print("Generating demand data for booking curve analysis...")
    
    # 1. Setup Route
    jfk = Airport(code="JFK", name="JFK", city="NYC", country="US", lat=0, lon=0, timezone="US/Eastern")
    lhr = Airport(code="LHR", name="London", city="London", country="GB", lat=0, lon=0, timezone="Europe/London")
    
    # 2. Configure Demand
    # We want enough data to see smooth curves
    start_date = date(2025, 1, 1)
    end_date = date(2025, 12, 31)
    
    config = DemandStreamConfig(
        stream_id="JFK-LHR",
        origin=jfk,
        destination=lhr,
        mean_daily_demand=100.0,
        demand_std=10.0,
        business_proportion=0.3, # 30% Business
    )
    
    generator = MultiStreamDemandGenerator([config], random_seed=42)
    
    # 3. Generate
    requests = generator.generate_all_requests(start_date, end_date)
    print(f"Generated {len(requests)} requests.")
    
    # 4. Process Data
    data = []
    for r in requests:
        dtd = (r.departure_date - r.request_time.date()).days
        segment = r.customer.segment.value
        data.append({
            'dtd': dtd,
            'segment': segment
        })
    
    df = pd.DataFrame(data)
    
    # Filter for reasonable DTD range for plotting
    df = df[df['dtd'] <= 90]
    
    # --- Plotting ---
    plt.figure(figsize=(15, 12))
    
    # Plot 1: Histogram of DTD by Segment
    plt.subplot(3, 1, 1)
    sns.histplot(data=df, x='dtd', hue='segment', multiple='stack', binwidth=1)
    plt.title('Booking Arrival Distribution (Days Prior to Departure)')
    plt.xlabel('Days to Departure')
    plt.ylabel('Number of Bookings')
    plt.xlim(90, 0) # Reverse axis: 90 days out -> 0 days out
    
    # Plot 2: KDE of DTD by Segment (Normalized)
    plt.subplot(3, 1, 2)
    sns.kdeplot(data=df, x='dtd', hue='segment', common_norm=False)
    plt.title('Booking Curve Density by Segment')
    plt.xlabel('Days to Departure')
    plt.xlim(90, 0)
    
    # Plot 3: Cumulative Booking Curve (Aggregate)
    # Calculate cumulative % of bookings made by DTD
    plt.subplot(3, 1, 3)
    
    # Total bookings
    total_bookings = len(df)
    
    # Count bookings at each DTD
    dtd_counts = df['dtd'].value_counts().sort_index(ascending=False) # 90, 89, ... 0
    cumulative_bookings = dtd_counts.cumsum()
    cumulative_pct = cumulative_bookings / total_bookings * 100
    
    plt.plot(cumulative_pct.index, cumulative_pct.values, linewidth=2, label='All Segments')
    
    # Add Business vs Leisure lines
    for seg in ['business', 'leisure']:
        seg_df = df[df['segment'] == seg]
        if len(seg_df) > 0:
            seg_counts = seg_df['dtd'].value_counts().sort_index(ascending=False)
            seg_cum = seg_counts.cumsum() / len(seg_df) * 100
            plt.plot(seg_cum.index, seg_cum.values, linestyle='--', label=f'{seg.title()}')

    plt.title('Cumulative Booking Curve (% Booked vs Days Out)')
    plt.xlabel('Days to Departure')
    plt.ylabel('% of Final Load Booked')
    plt.xlim(90, 0)
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('simulation_results/booking_curve_analysis.png')
    print("\nSaved analysis plot to simulation_results/booking_curve_analysis.png")
    
    # --- Statistics ---
    print("\n--- Booking Statistics ---")
    for seg in df['segment'].unique():
        seg_df = df[df['segment'] == seg]
        print(f"\nSegment: {seg}")
        print(f"Mean DTD: {seg_df['dtd'].mean():.1f}")
        print(f"Median DTD: {seg_df['dtd'].median():.1f}")
        print(f"% Booked within 7 days: {(seg_df['dtd'] <= 7).mean()*100:.1f}%")
        print(f"% Booked within 3 days: {(seg_df['dtd'] <= 3).mean()*100:.1f}%")

if __name__ == "__main__":
    analyze_booking_curve()
