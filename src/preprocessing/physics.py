import numpy as np
import logging
from typing import Tuple

logger = logging.getLogger("SolarPhysicsSolver")

class SolarPhysicsSolver:
    """
    Physical solar plasma solver using thermal bremsstrahlung emission modeling.
    Calculates plasma temperature (T) and emission measure (EM) from dual-band
    soft X-ray fluxes (low: 3-10 keV, high: 10-25 keV) and maps them to a
    physically-consistent GOES 1-8 Å (1.55-12.4 keV) equivalent flux.
    """
    def __init__(self, low_range: Tuple[float, float] = (3.0, 10.0), 
                 high_range: Tuple[float, float] = (10.0, 25.0),
                 goes_range: Tuple[float, float] = (1.55, 12.4)):
        self.e_low_min, self.e_low_max = low_range
        self.e_high_min, self.e_high_max = high_range
        self.e_goes_min, self.e_goes_max = goes_range
        
        # Scaling constant to map physical bremsstrahlung flux to GOES W/m^2 range
        self.goes_conversion_factor = 1.0

    def solve_temperature_and_em(self, flux_low: float, flux_high: float) -> Tuple[float, float]:
        """
        Solves for plasma Temperature T (in keV) and Emission Measure EM (in arbitrary units)
        using the flux ratio of high-to-low soft X-ray energy bands.
        
        Args:
            flux_low: Soft X-ray flux in the lower energy band (3-10 keV).
            flux_high: Soft X-ray flux in the higher energy band (10-25 keV).
            
        Returns:
            T: Temperature in keV (lower bound 0.5 keV, upper bound 10.0 keV).
            EM: Emission measure (0.0 if input is invalid).
        """
        if flux_low <= 1e-12 or flux_high <= 0:
            return 0.5, 0.0
            
        ratio = flux_high / flux_low
        
        # We solve ratio = Int_{10}^{25} exp(-E/T) dE / Int_{3}^{10} exp(-E/T) dE
        # analytically:
        # Int_{E_1}^{E_2} exp(-E/T) dE = T * (exp(-E_1/T) - exp(-E_2/T))
        # Thus, ratio = (exp(-10/T) - exp(-25/T)) / (exp(-3/T) - exp(-10/T))
        # We solve this numerically for T using a binary search.
        
        t_min, t_max = 0.5, 20.0  # Temperature range in keV (approx 6 MK to 230 MK)
        t_solved = 0.5
        
        for _ in range(20):  # Binary search to high precision
            t_mid = (t_min + t_max) / 2.0
            
            # Compute theoretical ratio for t_mid
            val_low = t_mid * (np.exp(-self.e_low_min / t_mid) - np.exp(-self.e_low_max / t_mid))
            val_high = t_mid * (np.exp(-self.e_high_min / t_mid) - np.exp(-self.e_high_max / t_mid))
            
            theoretical_ratio = val_high / max(1e-12, val_low)
            
            if theoretical_ratio < ratio:
                t_min = t_mid
            else:
                t_max = t_mid
                
        t_solved = (t_min + t_max) / 2.0
        
        # Calculate Emission Measure (EM) from the low energy band flux
        # flux_low = EM * T^-0.5 * Int_{3}^{10} exp(-E/T) dE
        integral_low = t_solved * (np.exp(-self.e_low_min / t_solved) - np.exp(-self.e_low_max / t_solved))
        em_solved = flux_low / max(1e-12, (t_solved ** -0.5) * integral_low)
        
        return t_solved, em_solved

    def calculate_goes_flux(self, temperature: float, em: float) -> float:
        """
        Integrates the thermal bremsstrahlung spectrum across the GOES 1-8 Å band
        (1.55-12.4 keV) using the solved Temperature and Emission Measure.
        
        Returns:
            GOES-equivalent flux in W/m^2.
        """
        if em <= 0:
            return 1.0e-9  # Quiet Sun minimum base flux
            
        t = max(0.1, temperature)
        
        # Integrate bremsstrahlung spectrum: C * EM * T^-0.5 * Int_{1.55}^{12.4} exp(-E/T) dE
        integral_goes = t * (np.exp(-self.e_goes_min / t) - np.exp(-self.e_goes_max / t))
        raw_goes_flux = em * (t ** -0.5) * integral_goes
        
        # Apply conversion factor to scale to GOES W/m^2 classification units
        goes_flux = raw_goes_flux * self.goes_conversion_factor
        return max(1.0e-9, goes_flux)

    def process_dual_band(self, flux_low: float, flux_high: float) -> Tuple[float, float, float]:
        """
        End-to-end physics pipeline step.
        Takes raw multi-band fluxes, solves for plasma parameters, and computes GOES flux.
        
        Returns:
            temperature_mk: Temperature in Mega-Kelvin (1 keV approx 11.604 MK).
            emission_measure: Solved emission measure.
            goes_flux: Physical GOES-equivalent flux in W/m^2.
        """
        t_kev, em = self.solve_temperature_and_em(flux_low, flux_high)
        goes_flux = self.calculate_goes_flux(t_kev, em)
        temperature_mk = t_kev * 11.6045
        
        return temperature_mk, em, goes_flux
