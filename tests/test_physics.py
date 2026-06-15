import unittest
import numpy as np
from src.preprocessing.physics import SolarPhysicsSolver

class TestPhysicsSolver(unittest.TestCase):
    def setUp(self):
        self.solver = SolarPhysicsSolver()

    def test_temperature_solving_low_vs_high(self):
        # With high ratio of high-to-low flux, temperature should be higher
        t_low, em_low = self.solver.solve_temperature_and_em(100.0, 1.0)
        t_high, em_high = self.solver.solve_temperature_and_em(100.0, 15.0)
        
        self.assertGreater(t_high, t_low)
        self.assertGreater(em_low, 0.0)
        self.assertGreater(em_high, 0.0)

    def test_zero_or_low_flux_handling(self):
        # Test zero handling: should return base temperature and zero EM
        t, em = self.solver.solve_temperature_and_em(0.0, 0.0)
        self.assertEqual(t, 0.5)
        self.assertEqual(em, 0.0)
        
        # SXR goes flux should fall back to quiet sun base
        goes_flux = self.solver.calculate_goes_flux(t, em)
        self.assertEqual(goes_flux, 1.0e-9)

    def test_goes_equivalent_flux_integration(self):
        # A mock solar temperature of 2.5 keV and EM of 1.0e49
        t_kev = 2.5
        em = 1.0e-7
        
        goes_flux = self.solver.calculate_goes_flux(t_kev, em)
        
        # GOES equivalent flux should be in a valid physical range (e.g. > 1e-9 W/m^2)
        self.assertGreater(goes_flux, 1.0e-9)
        self.assertLess(goes_flux, 1.0e-2)

    def test_process_dual_band_end_to_end(self):
        t_mk, em, goes_flux = self.solver.process_dual_band(50.0, 5.0)
        
        # Mega-Kelvin conversion check (1 keV = 11.6045 MK)
        # So t_mk should be > 0.5 * 11.6045 = 5.8 MK
        self.assertGreater(t_mk, 5.8)
        self.assertGreater(em, 0.0)
        self.assertGreater(goes_flux, 1.0e-9)

if __name__ == "__main__":
    unittest.main()
