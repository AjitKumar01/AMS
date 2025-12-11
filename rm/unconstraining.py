
"""
Demand Unconstraining Algorithms.

Implements methods to estimate true demand from censored booking data.
When booking limits are reached or classes are closed, observed bookings
underestimate true demand. Unconstraining is critical for accurate forecasting.

References:
    Talluri, K. T., & van Ryzin, G. J. (2004). The Theory and Practice of Revenue Management.
    Section 9.3.2: Expectation-Maximization (EM) Method.
"""

from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
import numpy as np
from scipy import stats
from scipy.special import ndtr
import logging

@dataclass
class HistoricalFlightData:
    """Data for a single historical flight leg."""
    flight_id: str
    bookings: Dict[str, int]  # class_code -> count
    availability: Dict[str, bool]  # class_code -> was_open (True if never closed)
    capacity: int
    final_load: int

class DemandUnconstrainer:
    """
    Expectation-Maximization (EM) algorithm for demand unconstraining.
    
    Estimates the parameters (mean, std) of the underlying demand distribution
    given censored data (bookings constrained by limits).
    """
    
    def __init__(self):
        self.logger = logging.getLogger('DemandUnconstrainer')
        
    def unconstrain_demand(
        self,
        history: List[HistoricalFlightData],
        classes: List[str],
        max_iterations: int = 20,
        tolerance: float = 0.01
    ) -> Dict[str, Tuple[float, float]]:
        """
        Run EM algorithm to estimate true demand parameters for each class.
        Vectorized implementation for performance.
        
        Args:
            history: List of historical flight data
            classes: List of booking class codes to analyze
            max_iterations: Maximum EM iterations
            tolerance: Convergence threshold
            
        Returns:
            Dictionary mapping class_code -> (mean, std)
        """
        # Pre-process history into arrays for faster access
        n_flights = len(history)
        if n_flights == 0:
             return {cls: (0.0, 1.0) for cls in classes}

        history_bookings = {}
        history_availability = {}
        
        for cls in classes:
            bookings = np.zeros(n_flights)
            availability = np.ones(n_flights, dtype=bool)
            
            for i, h in enumerate(history):
                bookings[i] = h.bookings.get(cls, 0)
                availability[i] = h.availability.get(cls, True)
            
            history_bookings[cls] = bookings
            history_availability[cls] = availability

        # Initialize parameters based on observed data (ignoring censoring)
        params = {}
        for cls in classes:
            observed = history_bookings[cls]
            if len(observed) == 0:
                params[cls] = (0.0, 1.0)
                continue
                
            mean = np.mean(observed)
            std = np.std(observed)
            if std == 0:
                std = max(1.0, mean * 0.1) # Avoid zero std
            params[cls] = (mean, std)
            
        self.logger.debug(f"Initial parameters: {params}")
        
        for iteration in range(max_iterations):
            max_change = 0.0
            new_params = {}
            
            for cls in classes:
                current_mean, current_std = params[cls]
                observed = history_bookings[cls]
                was_open = history_availability[cls]
                is_censored = ~was_open
                
                # Initialize estimated demands with observed values
                estimated_demands = observed.copy()
                
                # Only process censored observations
                if np.any(is_censored):
                    censored_indices = np.where(is_censored)[0]
                    censored_obs = observed[censored_indices]
                    
                    if current_std > 0:
                        z = (censored_obs - current_mean) / current_std
                        
                        # Vectorized calculation
                        # Avoid numerical issues with extreme z values
                        mask_normal = z <= 5
                        
                        if np.any(mask_normal):
                            z_valid = z[mask_normal]
                            valid_indices = censored_indices[mask_normal]
                            
                            # Faster PDF/CDF using numpy/scipy.special
                            pdf = np.exp(-0.5 * z_valid**2) / np.sqrt(2 * np.pi)
                            cdf = ndtr(z_valid)
                            survival = 1.0 - cdf
                            
                            # Handle small survival to avoid division by zero
                            mask_surv = survival >= 1e-6
                            
                            correction = np.zeros_like(z_valid)
                            correction[mask_surv] = pdf[mask_surv] / survival[mask_surv]
                            
                            estimated_demands[valid_indices] = current_mean + current_std * correction
                            
                # M-Step: Re-estimate parameters
                new_mean = np.mean(estimated_demands)
                new_std = np.std(estimated_demands)
                
                # Ensure valid std
                if new_std < 1e-3:
                    new_std = max(1.0, new_mean * 0.1)
                
                new_params[cls] = (new_mean, new_std)
                
                # Track convergence
                change = abs(new_mean - current_mean)
                if current_mean > 0:
                    change /= current_mean
                max_change = max(max_change, change)
            
            params = new_params
            
            if max_change < tolerance:
                self.logger.info(f"EM converged after {iteration+1} iterations.")
                break
                
        return params

    def simple_imputation(
        self,
        history: List[HistoricalFlightData],
        classes: List[str]
    ) -> Dict[str, Tuple[float, float]]:
        """
        Simple unconstraining method (Mean Imputation).
        Replaces censored observations with the mean of uncensored observations.
        Less accurate than EM but faster.
        """
        params = {}
        for cls in classes:
            uncensored_vals = []
            censored_vals = []
            
            for flight in history:
                val = flight.bookings.get(cls, 0)
                was_open = flight.availability.get(cls, True)
                
                if was_open:
                    uncensored_vals.append(val)
                else:
                    censored_vals.append(val)
            
            if not uncensored_vals:
                # Fallback if no uncensored data
                all_vals = uncensored_vals + censored_vals
                params[cls] = (np.mean(all_vals), np.std(all_vals))
            else:
                mean_uncensored = np.mean(uncensored_vals)
                # For censored values, we know D >= val. 
                # If val > mean, we should probably keep val.
                # If val < mean, we replace with mean (simple assumption).
                
                final_vals = list(uncensored_vals)
                for val in censored_vals:
                    final_vals.append(max(val, mean_uncensored))
                    
                params[cls] = (np.mean(final_vals), np.std(final_vals))
                
        return params
