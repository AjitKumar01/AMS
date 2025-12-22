# PyAirline RM - API Reference

## Base URL

```
http://localhost:8000
```

## Authentication

Currently, no authentication is required. For production use, implement OAuth2 or API keys.

---

## Endpoints

### Health Check

Check if the API server is running.

```http
GET /health
```

**Response:**
```json
{
    "status": "healthy",
    "version": "1.0.0"
}
```

---

### Simulations

#### Create Simulation

Start a new simulation run.

```http
POST /simulations
Content-Type: application/json
```

**Request Body:**

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `start_date` | string (ISO date) | No | "2025-12-01" | Simulation start date |
| `end_date` | string (ISO date) | No | "2025-12-07" | Simulation end date |
| `rm_method` | string | No | "EMSR-b" | RM algorithm: "EMSR-b", "EMSR-a", "BidPrice", "Simple" |
| `forecast_method` | string | No | "pickup" | Forecast method (see below) |
| `choice_model` | string | No | "mnl" | Choice model: "mnl", "enhanced", "cheapest", "custom" |
| `dynamic_pricing` | boolean | No | true | Enable dynamic pricing |
| `overbooking` | boolean | No | true | Enable overbooking |
| `demand_multiplier` | float | No | 1.0 | Scale demand (0.1-5.0) |
| `random_seed` | integer | No | 42 | Random seed for reproducibility |
| `selected_airlines` | array[string] | No | ["AA", "UA", "DL"] | Airlines to simulate |
| `single_flight_mode` | boolean | No | false | Simulate single route only |
| `route_origin` | string | No | null | Origin airport IATA code |
| `route_destination` | string | No | null | Destination airport IATA code |
| `enable_holidays` | boolean | No | true | Include holiday demand patterns |
| `customer_currency` | string | No | "USD" | Customer currency |
| `base_currency` | string | No | "USD" | Base/reporting currency |
| `demand_mean` | float | No | 100.0 | Mean daily demand |
| `demand_std` | float | No | 20.0 | Demand standard deviation |
| `business_proportion` | float | No | 0.30 | Proportion of business travelers (0-1) |
| `business_wtp` | float | No | 800.0 | Business WTP mean ($) |
| `leisure_wtp` | float | No | 300.0 | Leisure WTP mean ($) |
| `price_sensitivity` | float | No | -0.002 | Price coefficient (custom model) |
| `time_sensitivity` | float | No | -0.01 | Time coefficient (custom model) |

**Forecast Methods:**
- `pickup` - Traditional airline pickup method
- `additive_pickup` - Additive pickup adjustment  
- `multiplicative_pickup` - Multiplicative pickup
- `exponential_smoothing` - Exponential smoothing
- `historical_average` - Simple historical average
- `neural_network` - Neural network (requires torch)
- `xgboost` - XGBoost model (requires xgboost)
- `ensemble` - Ensemble of multiple methods

**Example Request:**
```json
{
    "start_date": "2025-01-01",
    "end_date": "2025-01-07",
    "selected_airlines": ["AA", "UA"],
    "route_origin": "JFK",
    "route_destination": "LAX",
    "demand_multiplier": 1.2,
    "business_proportion": 0.35
}
```

**Response:**
```json
{
    "simulation_id": "abc123-def456-...",
    "status": "pending"
}
```

---

#### Get Simulation Status

Check the progress of a running simulation.

```http
GET /simulations/{simulation_id}/status
```

**Response:**
```json
{
    "simulation_id": "abc123-def456-...",
    "status": "running",
    "progress": 65,
    "message": "Simulating American Airlines..."
}
```

**Status Values:**
- `pending` - Queued, not started
- `running` - Currently executing
- `completed` - Finished successfully
- `failed` - Error occurred

---

#### Get Simulation Results

Retrieve results after simulation completes.

```http
GET /simulations/{simulation_id}/results
```

**Response:**
```json
{
    "simulation_id": "abc123-def456-...",
    "status": "completed",
    "total_revenue": 1250000.00,
    "total_bookings": 4523,
    "avg_load_factor": 82.5,
    "airline_metrics": [
        {
            "airline_code": "AA",
            "airline_name": "American Airlines",
            "revenue": 650000.00,
            "bookings": 2345,
            "load_factor": 84.2,
            "avg_fare": 277.18
        },
        {
            "airline_code": "UA",
            "airline_name": "United Airlines",
            "revenue": 600000.00,
            "bookings": 2178,
            "load_factor": 80.8,
            "avg_fare": 275.48
        }
    ],
    "exported_files": {
        "American Airlines - bookings.csv": "/simulations/abc123/files/AA/bookings.csv"
    }
}
```

---

### Database Access

#### List Tables

Get available tables in simulation database.

```http
GET /simulations/{simulation_id}/db/tables
```

**Response:**
```json
{
    "tables": ["flights", "bookings", "customers"]
}
```

---

#### Query Table

Retrieve data from a simulation database table.

```http
GET /simulations/{simulation_id}/db/{table_name}?limit=100
```

**Query Parameters:**
- `limit` (integer, default: 100): Maximum rows to return

**Response:**
```json
[
    {
        "booking_id": "bk-001",
        "flight_code": "AA100",
        "departure_date": "2025-01-05",
        "origin": "JFK",
        "destination": "LAX",
        "cabin_class": "Y",
        "booking_class": "M",
        "fare": 350.00,
        "is_cancelled": 0
    },
    ...
]
```

---

#### Download Table as CSV

Download table data as CSV file.

```http
GET /simulations/{simulation_id}/db/{table_name}/csv
```

**Response:** CSV file download

---

### Airports

#### List Airports

Get all airports in the database.

```http
GET /airports?country=USA&search=new&limit=50
```

**Query Parameters:**
- `country` (string): Filter by country name
- `search` (string): Search in code, name, or city
- `limit` (integer, default: 100): Maximum results

**Response:**
```json
[
    {
        "iata_code": "JFK",
        "name": "John F. Kennedy International Airport",
        "city": "New York",
        "country": "USA",
        "latitude": 40.6413,
        "longitude": -73.7781
    },
    ...
]
```

---

#### Get Airport Details

Get details for a specific airport.

```http
GET /airports/{code}
```

**Response:**
```json
{
    "iata_code": "LHR",
    "name": "London Heathrow Airport",
    "city": "London",
    "country": "UK",
    "latitude": 51.4700,
    "longitude": -0.4543
}
```

**Errors:**
- `404 Not Found` - Airport not found

---

### File Downloads

#### Download Exported File

Download an exported CSV or other file.

```http
GET /simulations/{simulation_id}/files/{airline_code}/{filename}
```

**Response:** File download

---

## Error Responses

All errors return JSON with this format:

```json
{
    "detail": "Error message describing what went wrong"
}
```

**Common HTTP Status Codes:**
- `200 OK` - Success
- `400 Bad Request` - Invalid parameters
- `404 Not Found` - Resource not found
- `500 Internal Server Error` - Server error

---

## Rate Limiting

Currently no rate limiting. For production, implement:
- 100 requests/minute for read endpoints
- 10 simulations/hour per client

---

## WebSocket (Future)

Real-time simulation progress updates via WebSocket:

```
ws://localhost:8000/ws/simulations/{simulation_id}
```

---

## Examples

### Python (requests)

```python
import requests

# Create simulation
response = requests.post("http://localhost:8000/simulations", json={
    "start_date": "2025-01-01",
    "end_date": "2025-01-07",
    "route_origin": "JFK",
    "route_destination": "LAX"
})
sim_id = response.json()["simulation_id"]

# Poll for completion
import time
while True:
    status = requests.get(f"http://localhost:8000/simulations/{sim_id}/status").json()
    if status["status"] == "completed":
        break
    time.sleep(2)

# Get results
results = requests.get(f"http://localhost:8000/simulations/{sim_id}/results").json()
print(f"Total Revenue: ${results['total_revenue']:,.2f}")
```

### cURL

```bash
# Create simulation
curl -X POST http://localhost:8000/simulations \
  -H "Content-Type: application/json" \
  -d '{"route_origin": "HYD", "route_destination": "MAA"}'

# Check status
curl http://localhost:8000/simulations/{sim_id}/status

# Get results  
curl http://localhost:8000/simulations/{sim_id}/results

# Search airports
curl "http://localhost:8000/airports?search=london"
```
