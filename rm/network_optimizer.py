
"""
Network Revenue Management Optimizer using Linear Programming.

Implements a deterministic Linear Programming (LP) model to solve the
Network RM problem. This provides a global optimum for the deterministic case
and generates bid prices (dual values) that capture network effects.

Reference:
    Williamson, E. L. (1992). Airline Network Seat Inventory Control.
    Talluri, K. T., & van Ryzin, G. J. (2004). Section 3.2.
"""

from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
import numpy as np
from scipy.optimize import linprog
import logging

from core.models import FlightDate, BookingClass, Route

@dataclass
class ItineraryProduct:
    """A product sold by the airline (Itinerary + Booking Class)."""
    product_id: str
    legs: List[str]  # List of flight_ids
    fare: float
    demand_mean: float
    booking_class: BookingClass

class NetworkLPOptimizer:
    """
    Deterministic Linear Programming Optimizer for Network RM.
    
    Objective: Maximize Total Revenue
    Variables: x_i = Number of seats to sell for product i
    Constraints:
        1. Capacity: Sum(x_i) <= Capacity_j for each leg j
        2. Demand: x_i <= Demand_i for each product i
        3. Non-negativity: x_i >= 0
    """
    
    def __init__(self):
        print(f"DEBUG: NetworkLPOptimizer logger name is {__name__}")
        self.logger = logging.getLogger('NetworkLPOptimizer')
        
    def optimize(
        self,
        flights: List[FlightDate],
        products: List[ItineraryProduct]
    ) -> Dict[str, float]:
        """
        Solve the Network LP and return bid prices for each leg.
        
        Args:
            flights: List of flight legs in the network
            products: List of products (itineraries) available
            
        Returns:
            Dictionary mapping flight_id -> bid_price (shadow price)
        """
        if not products or not flights:
            return {}
            
        # 1. Setup Variables
        # x_i for each product i
        num_products = len(products)
        num_legs = len(flights)
        
        # Objective: Maximize Revenue (Minimize -Revenue)
        # c = [-fare_1, -fare_2, ...]
        c = [-p.fare for p in products]
        
        # 2. Setup Constraints
        # A_ub * x <= b_ub
        
        # Capacity Constraints (one per leg)
        # Sum of x_i for all products using leg j <= Capacity_j
        A_capacity = np.zeros((num_legs, num_products))
        b_capacity = np.zeros(num_legs)
        
        flight_id_to_idx = {f.flight_id: i for i, f in enumerate(flights)}
        
        for j, product in enumerate(products):
            for leg_id in product.legs:
                if leg_id in flight_id_to_idx:
                    leg_idx = flight_id_to_idx[leg_id]
                    A_capacity[leg_idx, j] = 1.0
                    
        for i, flight in enumerate(flights):
            # Use remaining capacity
            # We typically optimize for the whole cabin or virtual capacity
            # For simplicity, we sum capacity across all cabins for now, 
            # or we should run this per cabin if they are physically separate.
            # Assuming single resource pool for simplicity of the LP example.
            total_capacity = sum(flight.capacity.values())
            total_booked = sum(flight.bookings.values())
            remaining = max(0, total_capacity - total_booked)
            b_capacity[i] = remaining
            
        # Demand Constraints (one per product)
        # x_i <= Demand_i
        # We can handle this as bounds on variables or explicit constraints.
        # Bounds are more efficient for simplex.
        bounds = []
        for p in products:
            # Upper bound is the mean demand forecast
            bounds.append((0, p.demand_mean))
            
        # 3. Solve LP
        # method='highs' is the modern solver in scipy
        res = linprog(
            c,
            A_ub=A_capacity,
            b_ub=b_capacity,
            bounds=bounds,
            method='highs'
        )
        
        if not res.success:
            self.logger.warning(f"LP Optimization failed: {res.message}")
            return {}
            
        # 4. Extract Dual Values (Shadow Prices)
        # In scipy.optimize.linprog with method='highs', duals are in res.ineqlin.marginals
        # Note: The sign might need adjustment depending on solver convention.
        # For maximization converted to minimization, shadow prices are typically negative.
        # We want the marginal value of increasing capacity, which should be positive.
        
        bid_prices = {}
        
        # Check if marginals are available (depends on scipy version/method)
        if hasattr(res, 'ineqlin') and hasattr(res.ineqlin, 'marginals'):
             # Shadow prices for capacity constraints
             # Since we minimized -Revenue, the duals are -MarginalRevenue
             # So we take absolute value or negate.
             shadow_prices = -res.ineqlin.marginals
             
             for i, flight in enumerate(flights):
                 bid_prices[flight.flight_id] = max(0.0, shadow_prices[i])
                 self.logger.debug(f"Bid Price for {flight.flight_id}: ${bid_prices[flight.flight_id]:.2f}")
        else:
            # Fallback for older scipy versions or different methods
            # Sometimes stored in res.slack or we have to infer
            self.logger.warning("Could not extract dual values from LP solver.")
            
        self.logger.info(f"Network LP Solved. Total Revenue: {-res.fun:.2f}")
        return bid_prices
