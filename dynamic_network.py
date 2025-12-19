"""
Dynamic network creation from the airports database.

Allows creating routes and schedules for any combination of airports
stored in the database.
"""

import sqlite3
import math
from pathlib import Path
from datetime import date, time
from typing import Dict, List, Optional, Tuple

from core.models import Airport, Route, Aircraft, FlightSchedule, CabinClass

# Database path
DB_PATH = Path(__file__).parent / "database" / "airports.db"


def get_airport_from_db(iata_code: str) -> Optional[Airport]:
    """Fetch airport from database by IATA code."""
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Airport database not found at {DB_PATH}")
    
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT iata_code, name, city, country, latitude, longitude FROM airports WHERE iata_code = ?",
        (iata_code.upper(),)
    )
    row = cursor.fetchone()
    conn.close()
    
    if not row:
        return None
    
    return Airport(
        code=row[0],
        name=row[1],
        city=row[2],
        country=row[3],
        timezone=get_timezone_for_country(row[3]),  # Simplified timezone lookup
        lat=row[4],
        lon=row[5]
    )


def get_all_airports() -> List[Airport]:
    """Fetch all airports from database."""
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Airport database not found at {DB_PATH}")
    
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT iata_code, name, city, country, latitude, longitude FROM airports")
    rows = cursor.fetchall()
    conn.close()
    
    airports = []
    for row in rows:
        airports.append(Airport(
            code=row[0],
            name=row[1],
            city=row[2],
            country=row[3],
            timezone=get_timezone_for_country(row[3]),
            lat=row[4],
            lon=row[5]
        ))
    return airports


def get_timezone_for_country(country: str) -> str:
    """Get a representative timezone for a country."""
    # Simplified mapping - in production, use a proper timezone database
    tz_map = {
        'USA': 'America/New_York',
        'Canada': 'America/Toronto',
        'Mexico': 'America/Mexico_City',
        'UK': 'Europe/London',
        'France': 'Europe/Paris',
        'Germany': 'Europe/Berlin',
        'Spain': 'Europe/Madrid',
        'Italy': 'Europe/Rome',
        'Netherlands': 'Europe/Amsterdam',
        'Switzerland': 'Europe/Zurich',
        'Austria': 'Europe/Vienna',
        'Belgium': 'Europe/Brussels',
        'Denmark': 'Europe/Copenhagen',
        'Norway': 'Europe/Oslo',
        'Sweden': 'Europe/Stockholm',
        'Finland': 'Europe/Helsinki',
        'Ireland': 'Europe/Dublin',
        'Portugal': 'Europe/Lisbon',
        'Greece': 'Europe/Athens',
        'Turkey': 'Europe/Istanbul',
        'Russia': 'Europe/Moscow',
        'Poland': 'Europe/Warsaw',
        'Czech Republic': 'Europe/Prague',
        'Hungary': 'Europe/Budapest',
        'Japan': 'Asia/Tokyo',
        'China': 'Asia/Shanghai',
        'India': 'Asia/Kolkata',
        'Singapore': 'Asia/Singapore',
        'Thailand': 'Asia/Bangkok',
        'Malaysia': 'Asia/Kuala_Lumpur',
        'Indonesia': 'Asia/Jakarta',
        'Vietnam': 'Asia/Ho_Chi_Minh',
        'Philippines': 'Asia/Manila',
        'Hong Kong': 'Asia/Hong_Kong',
        'South Korea': 'Asia/Seoul',
        'Taiwan': 'Asia/Taipei',
        'UAE': 'Asia/Dubai',
        'Qatar': 'Asia/Qatar',
        'Saudi Arabia': 'Asia/Riyadh',
        'Israel': 'Asia/Jerusalem',
        'Jordan': 'Asia/Amman',
        'Oman': 'Asia/Muscat',
        'Kuwait': 'Asia/Kuwait',
        'Bahrain': 'Asia/Bahrain',
        'Australia': 'Australia/Sydney',
        'New Zealand': 'Pacific/Auckland',
        'Brazil': 'America/Sao_Paulo',
        'Colombia': 'America/Bogota',
        'Peru': 'America/Lima',
        'Chile': 'America/Santiago',
        'Argentina': 'America/Buenos_Aires',
        'Panama': 'America/Panama',
        'South Africa': 'Africa/Johannesburg',
        'Egypt': 'Africa/Cairo',
        'Morocco': 'Africa/Casablanca',
        'Ethiopia': 'Africa/Addis_Ababa',
        'Kenya': 'Africa/Nairobi',
        'Nigeria': 'Africa/Lagos',
        'Ghana': 'Africa/Accra',
        'Tunisia': 'Africa/Tunis',
        'Algeria': 'Africa/Algiers',
    }
    return tz_map.get(country, 'UTC')


def calculate_distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate great-circle distance between two points using Haversine formula."""
    R = 6371  # Earth's radius in km
    
    lat1_rad = math.radians(lat1)
    lat2_rad = math.radians(lat2)
    delta_lat = math.radians(lat2 - lat1)
    delta_lon = math.radians(lon2 - lon1)
    
    a = math.sin(delta_lat/2)**2 + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(delta_lon/2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
    
    return R * c


def estimate_flight_duration(distance_km: float) -> Tuple[int, int]:
    """
    Estimate flight duration based on distance.
    Returns (hours, minutes).
    
    Average cruise speed ~850 km/h, plus 30-45 min for taxi/takeoff/landing.
    """
    cruise_speed = 850  # km/h
    ground_time = 45  # minutes for taxi, takeoff, landing
    
    flight_hours = distance_km / cruise_speed
    total_minutes = int(flight_hours * 60 + ground_time)
    
    hours = total_minutes // 60
    minutes = total_minutes % 60
    
    return (hours, minutes)


def create_dynamic_route(origin_code: str, destination_code: str) -> Optional[Route]:
    """Create a route between two airports from the database."""
    origin = get_airport_from_db(origin_code)
    destination = get_airport_from_db(destination_code)
    
    if not origin or not destination:
        return None
    
    distance = calculate_distance_km(origin.lat, origin.lon, destination.lat, destination.lon)
    
    return Route(origin=origin, destination=destination, distance_km=distance)


def get_aircraft_for_distance(distance_km: float) -> Aircraft:
    """Select appropriate aircraft based on route distance."""
    if distance_km < 1500:
        # Short-haul: A320 or similar
        return Aircraft(
            type_code="A320",
            name="Airbus A320",
            capacity={
                CabinClass.FIRST: 0,
                CabinClass.BUSINESS: 12,
                CabinClass.PREMIUM_ECONOMY: 0,
                CabinClass.ECONOMY: 138
            }
        )
    elif distance_km < 5000:
        # Medium-haul: A330 or 787
        return Aircraft(
            type_code="A333",
            name="Airbus A330-300",
            capacity={
                CabinClass.FIRST: 0,
                CabinClass.BUSINESS: 45,
                CabinClass.PREMIUM_ECONOMY: 35,
                CabinClass.ECONOMY: 220
            }
        )
    else:
        # Long-haul: 777 or A350
        return Aircraft(
            type_code="B772",
            name="Boeing 777-200",
            capacity={
                CabinClass.FIRST: 8,
                CabinClass.BUSINESS: 52,
                CabinClass.PREMIUM_ECONOMY: 40,
                CabinClass.ECONOMY: 200
            }
        )


def create_dynamic_schedules(
    route: Route,
    airline_codes: List[str] = None,
    flights_per_day: int = 2
) -> Dict[str, List[FlightSchedule]]:
    """
    Create flight schedules for airlines on a given route.
    
    Args:
        route: The route to create schedules for
        airline_codes: List of airline codes (default: AA, UA, DL)
        flights_per_day: Number of flights per airline per day
    
    Returns:
        Dictionary mapping airline code to list of schedules
    """
    if airline_codes is None:
        airline_codes = ['AA', 'UA', 'DL']
    
    aircraft = get_aircraft_for_distance(route.distance_km)
    duration_h, duration_m = estimate_flight_duration(route.distance_km)
    
    # Create departure times spread throughout the day
    base_times = [
        time(7, 0),   # Early morning
        time(9, 30),  # Mid-morning
        time(12, 0),  # Noon
        time(14, 30), # Afternoon
        time(17, 0),  # Evening
        time(20, 0),  # Night
    ]
    
    schedules_by_airline = {}
    
    for i, airline_code in enumerate(airline_codes):
        schedules = []
        
        # Stagger departure times between airlines
        for j in range(min(flights_per_day, len(base_times))):
            time_idx = (i + j * len(airline_codes)) % len(base_times)
            dep_time = base_times[time_idx]
            
            # Calculate arrival time
            arr_hour = (dep_time.hour + duration_h) % 24
            arr_minute = dep_time.minute + duration_m
            if arr_minute >= 60:
                arr_hour = (arr_hour + 1) % 24
                arr_minute -= 60
            arr_time = time(arr_hour, arr_minute)
            
            flight_num = str(100 + i * 100 + j * 10)
            
            schedule = FlightSchedule(
                airline_code=airline_code,
                flight_number=flight_num,
                route=route,
                departure_time=dep_time,
                arrival_time=arr_time,
                days_of_week=[0, 1, 2, 3, 4, 5, 6],  # Daily
                aircraft=aircraft,
                valid_from=date(2020, 1, 1),
                valid_until=date(2030, 12, 31)
            )
            schedules.append(schedule)
        
        schedules_by_airline[airline_code] = schedules
    
    return schedules_by_airline


def create_dynamic_network(
    origin_code: str,
    destination_code: str,
    airline_codes: List[str] = None
) -> Optional[Dict]:
    """
    Create a complete network for a single route.
    
    Args:
        origin_code: Origin airport IATA code
        destination_code: Destination airport IATA code
        airline_codes: List of airline codes to include
    
    Returns:
        Dictionary with 'route', 'airports', 'schedules' or None if invalid
    """
    route = create_dynamic_route(origin_code, destination_code)
    if not route:
        return None
    
    schedules = create_dynamic_schedules(route, airline_codes)
    
    return {
        'route': route,
        'route_key': f"{origin_code}-{destination_code}",
        'airports': [route.origin, route.destination],
        'schedules_by_airline': schedules,
        'distance_km': route.distance_km,
        'duration': estimate_flight_duration(route.distance_km)
    }


def get_demand_parameters_for_route(route: Route) -> Dict:
    """
    Get demand parameters based on route characteristics.
    
    Longer routes and major hub connections get higher demand.
    """
    distance = route.distance_km
    
    # Base demand scales with route importance
    # Major international routes get higher demand
    is_international = route.origin.country != route.destination.country
    
    # Hub airports (simplified detection)
    major_hubs = {'JFK', 'LAX', 'LHR', 'CDG', 'FRA', 'DXB', 'SIN', 'HKG', 'NRT', 'SYD', 
                  'ATL', 'ORD', 'DFW', 'DEN', 'AMS', 'PEK', 'PVG', 'ICN', 'DEL', 'BOM'}
    is_hub_route = route.origin.code in major_hubs or route.destination.code in major_hubs
    
    # Calculate base demand
    if distance < 1000:
        base_demand = 120  # Short-haul regional
        business_prop = 0.55  # High business for short routes
        business_wtp = 500
        leisure_wtp = 200
    elif distance < 3000:
        base_demand = 150  # Medium-haul
        business_prop = 0.40
        business_wtp = 800
        leisure_wtp = 350
    elif distance < 8000:
        base_demand = 200  # Long-haul
        business_prop = 0.35
        business_wtp = 1200
        leisure_wtp = 500
    else:
        base_demand = 180  # Ultra long-haul
        business_prop = 0.30
        business_wtp = 1500
        leisure_wtp = 600
    
    # Adjustments
    if is_international:
        base_demand *= 1.2
        leisure_wtp *= 1.1
    
    if is_hub_route:
        base_demand *= 1.3
        business_prop = min(0.6, business_prop * 1.2)
    
    return {
        'mean_daily_demand': base_demand,
        'business_proportion': business_prop,
        'business_wtp_mean': business_wtp,
        'business_wtp_std': business_wtp * 0.25,
        'leisure_wtp_mean': leisure_wtp,
        'leisure_wtp_std': leisure_wtp * 0.35,
        'mean_advance_purchase': 21.0 if distance < 3000 else 35.0,
        'max_advance_days': 60 if distance < 3000 else 120
    }
