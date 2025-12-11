
import sys
import os
import logging
from datetime import date, timedelta
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Add parent directory to path
sys.path.insert(0, os.getcwd())

from core.simulator import Simulator, SimulationConfig
from demand.forecaster import DemandForecaster, ForecastMethod
from demand.generator import MultiStreamDemandGenerator, generate_default_holidays
from competition.market import Market
from examples.competitive_simulation import (
    create_competitive_network,
    create_airlines,
    create_competitive_demand
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("forecast_experiment")

# --- 1. Simulation Setup & Run ---

def run_6_month_simulation():
    print("Starting 6-month simulation...")
    
    # Configuration
    start_date = date(2025, 1, 1)
    end_date = date(2025, 6, 30) # 6 Months
    sim_id = "forecast_exp_6m"
    output_dir = f"simulation_results/{sim_id}"
    os.makedirs(output_dir, exist_ok=True)
    
    config = SimulationConfig(
        start_date=start_date,
        end_date=end_date,
        random_seed=42,
        rm_method="EMSR-b",
        rm_optimization_frequency=24,
        forecast_method="pickup",
        choice_model="mnl",
        dynamic_pricing=True,
        overbooking_enabled=True,
        optimization_horizons=[30, 14, 7, 3, 1],
        price_update_frequency_hours=6.0,
        demand_generation_method="poisson",
        overbooking_method="critical_fractile",
        overbooking_risk_tolerance=0.05,
        include_buyup_down=True,
        include_recapture=True,
        personalization_enabled=False,
        use_db=True,
        db_path=f"{output_dir}/bookings.db",
        progress_bar=True,
        export_csv=True,
        output_dir=output_dir
    )

    # Network & Airlines
    network = create_competitive_network()
    airlines = create_airlines(network['routes'])
    
    # Filter for AA and JFK-LAX
    selected_airline = "AA"
    airlines = {k: v for k, v in airlines.items() if k == selected_airline}
    
    network['routes'] = {k: v for k, v in network['routes'].items() if k == 'JFK-LAX'}
    for code, airline in airlines.items():
        airline.schedules = [s for s in airline.schedules if s.route.origin.code == 'JFK' and s.route.destination.code == 'LAX']

    # Market
    market = Market(information_transparency=0.75)
    for airline in airlines.values():
        market.add_airline(airline)

    # Forecasters
    forecasters = {
        code: DemandForecaster(method=ForecastMethod.PICKUP, track_accuracy=True, add_noise=True, noise_std=0.1)
        for code in airlines.keys()
    }

    # Demand
    full_network = create_competitive_network()
    demand_streams = create_competitive_demand(full_network['routes'])
    demand_streams = [s for s in demand_streams if s.origin.code == 'JFK' and s.destination.code == 'LAX']
    
    # Holidays
    years = list(range(start_date.year, end_date.year + 1))
    holidays = generate_default_holidays(years)
    
    # Apply demand parameters
    for stream in demand_streams:
        stream.holidays = holidays
        stream.mean_daily_demand = 120.0 
        stream.demand_std = 25.0
        # Ensure strong weekly seasonality for the experiment
        stream.day_of_week_pattern = {
            0: 1.2,  # Mon
            1: 0.9,  # Tue
            2: 0.9,  # Wed
            3: 1.0,  # Thu
            4: 1.3,  # Fri
            5: 0.8,  # Sat
            6: 1.1   # Sun
        }

    demand_generator = MultiStreamDemandGenerator(demand_streams, random_seed=42)
    print("Generating demand...")
    all_requests = demand_generator.generate_all_requests(start_date, end_date)
    print(f"Generated {len(all_requests)} booking requests.")

    # Simulator
    # We simulate for the selected airline (AA)
    airline = airlines[selected_airline]
    
    sim = Simulator(
        config=config,
        schedules=airline.schedules,
        routes=list(network['routes'].values()),
        airports=network['airports']
    )
    
    # Inject dependencies
    sim.market = market
    sim.forecaster = forecasters[selected_airline]
    
    # Inject demand
    demand_generator.add_requests_to_event_queue(
        sim.event_manager,
        all_requests
    )
    
    sim.run()
    
    return f"{output_dir}/bookings.csv"

# --- 2. Data Processing & Analysis ---

def analyze_data(file_path):
    print("\n--- Analyzing Data ---")
    df = pd.read_csv(file_path)
    
    # Filter for AA100 (assuming it exists, otherwise take the first flight)
    flight_codes = df['flight_code'].unique()
    target_flight = 'AA100' if 'AA100' in flight_codes else flight_codes[0]
    print(f"Analyzing Flight: {target_flight}")
    
    df = df[df['flight_code'] == target_flight].copy()
    
    # Convert dates
    df['booking_time'] = pd.to_datetime(df['booking_time'])
    df['departure_date'] = pd.to_datetime(df['departure_date'])
    df['booking_date'] = df['booking_time'].dt.normalize()
    
    # Calculate DTD
    df['dtd'] = (df['departure_date'] - df['booking_date']).dt.days
    
    # Filter DTD Window 30-60
    df_window = df[(df['dtd'] >= 30) & (df['dtd'] <= 60)].copy()
    print(f"Bookings in 30-60 DTD window: {len(df_window)}")
    
    # Weekly Seasonality Analysis
    df_window['dow'] = df_window['departure_date'].dt.day_name()
    df_window['dow_idx'] = df_window['departure_date'].dt.dayofweek
    
    # Group by departure date to get daily counts, then average by DOW
    daily_counts = df_window.groupby(['departure_date', 'dow', 'dow_idx']).size().reset_index(name='count')
    
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=daily_counts, x='dow', y='count', order=['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'])
    plt.title(f'Weekly Seasonality for {target_flight} (DTD 30-60)')
    plt.savefig('simulation_results/forecast_exp_6m/weekly_seasonality.png')
    print("Saved weekly seasonality plot.")
    
    return daily_counts

# --- 3. LSTM Forecasting ---

class TimeSeriesDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        
    def __len__(self):
        return len(self.X)
        
    def __getitem__(self, i):
        return self.X[i], self.y[i]

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)
        
    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out

def run_forecasting(daily_counts):
    print("\n--- Running LSTM Forecasting ---")
    
    # Prepare Data
    data = daily_counts.sort_values('departure_date')['count'].values.reshape(-1, 1)
    
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(data)
    
    # Create Sequences
    def create_sequences(data, seq_length):
        xs, ys = [], []
        for i in range(len(data) - seq_length):
            x = data[i:(i+seq_length)]
            y = data[i+seq_length]
            xs.append(x)
            ys.append(y)
        return np.array(xs), np.array(ys)
    
    SEQ_LENGTH = 14 # Look back 2 weeks
    X, y = create_sequences(data_scaled, SEQ_LENGTH)
    
    # Split Train/Test
    train_size = int(len(X) * 0.8)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]
    
    train_dataset = TimeSeriesDataset(X_train, y_train)
    test_dataset = TimeSeriesDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
    
    # Model Setup
    model = LSTMModel(input_size=1, hidden_size=50, num_layers=2, output_size=1)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    # Training
    epochs = 100
    train_losses = []
    
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        
        if (epoch+1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss/len(train_loader):.4f}")
            
    # Evaluation
    model.eval()
    predictions = []
    actuals = []
    
    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            outputs = model(batch_X)
            predictions.extend(outputs.numpy())
            actuals.extend(batch_y.numpy())
            
    # Inverse Transform
    predictions = scaler.inverse_transform(np.array(predictions).reshape(-1, 1))
    actuals = scaler.inverse_transform(np.array(actuals).reshape(-1, 1))
    
    # Metrics
    mae = mean_absolute_error(actuals, predictions)
    rmse = np.sqrt(mean_squared_error(actuals, predictions))
    
    print(f"\nModel Performance:")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")
    
    # Plotting
    plt.figure(figsize=(12, 6))
    plt.plot(actuals, label='Actual Demand')
    plt.plot(predictions, label='LSTM Prediction')
    plt.title('Demand Forecasting (LSTM) - Test Set')
    plt.xlabel('Days')
    plt.ylabel('Bookings (DTD 30-60)')
    plt.legend()
    plt.savefig('simulation_results/forecast_exp_6m/forecast_results.png')
    print("Saved forecast plot.")

if __name__ == "__main__":
    # 1. Run Sim
    csv_path = run_6_month_simulation()
    
    # 2. Analyze
    daily_counts = analyze_data(csv_path)
    
    # 3. Forecast
    run_forecasting(daily_counts)
