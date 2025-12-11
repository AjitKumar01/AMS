import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def analyze_weekly_seasonality():
    print("Analyzing Weekly Seasonality...")
    
    file_path = "simulation_results/bookings-5.csv"
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return

    df = pd.read_csv(file_path)
    
    # Convert dates
    df['departure_date'] = pd.to_datetime(df['departure_date'])
    
    # Get Day of Week (0=Monday, 6=Sunday)
    df['dow'] = df['departure_date'].dt.dayofweek
    df['day_name'] = df['departure_date'].dt.day_name()
    
    # Group by Departure Date to get total bookings per flight
    daily_bookings = df.groupby(['departure_date', 'dow', 'day_name']).size().reset_index(name='total_bookings')
    
    # Order days
    days_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    
    # Plot Boxplot
    plt.figure(figsize=(12, 6))
    sns.boxplot(x='day_name', y='total_bookings', data=daily_bookings, order=days_order, palette="Set3")
    
    plt.title('Distribution of Daily Bookings by Day of Week')
    plt.xlabel('Day of Week')
    plt.ylabel('Total Bookings per Flight')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    output_path = "simulation_results/weekly_seasonality_boxplot.png"
    plt.savefig(output_path)
    print(f"Saved boxplot to {output_path}")
    
    # Calculate averages
    avg_by_dow = daily_bookings.groupby('day_name')['total_bookings'].mean().reindex(days_order)
    print("\nAverage Bookings by Day of Week:")
    print(avg_by_dow)

if __name__ == "__main__":
    analyze_weekly_seasonality()
