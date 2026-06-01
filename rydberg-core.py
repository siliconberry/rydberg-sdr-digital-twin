"""
================================================================================
Rydberg Digital Twin: Quantum Master Equation Solver
================================================================================
Author: Rajesh Thulasi, Dept of CSE
Institution: Hindustan Institute of Technology and Science (HITS), Chennai, India
License: MIT

Description:
This module contains the core object-oriented Lindblad solver for modeling 
4-level Rubidium (Rb) Rydberg atomic systems. It utilizes QuTiP to calculate 
steady-state density matrices, modeling Electromagnetically Induced Transparency 
(EIT) and Autler-Townes splitting under varied RF and optical laser parameters.

Usage:
Imported as a backend physics engine by the HIL deployment scripts.
================================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import qutip as qt
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - [%(levelname)s] - %(message)s')

class RydbergReceiver:
    """
    Digital Twin for a 4-Level Rydberg Atomic Receiver.
    Optimized for high-speed local workstation validation.
    """
    def __init__(self, probe_power: float = 0.5, coupling_power: float = 4.0):
        logging.info("Initializing Quantum States and Operators...")
        self.g  = qt.basis(4, 0)
        self.e  = qt.basis(4, 1)
        self.r1 = qt.basis(4, 2)
        self.r2 = qt.basis(4, 3)
        
        self.sigma_eg   = self.e * self.g.dag()
        self.sigma_r1e  = self.r1 * self.e.dag()
        self.sigma_r2r1 = self.r2 * self.r1.dag()
        
        self.Omega_p = probe_power
        self.Omega_c = coupling_power
        
        Gamma_e, Gamma_r1, Gamma_r2 = 3.0, 0.05, 0.05
        self.c_ops = [
            np.sqrt(Gamma_e) * self.g * self.e.dag(),
            np.sqrt(Gamma_r1) * self.e * self.r1.dag(),
            np.sqrt(Gamma_r2) * self.r1 * self.r2.dag()
        ]

    def sweep_rf_power_heatmap(self, detuning_range: np.ndarray, rf_powers: np.ndarray):
        """Generates a 2D Contour Map of Autler-Townes Splitting."""
        logging.info(f"Running 2D Sweep: Matrix Size [{len(rf_powers)}x{len(detuning_range)}] ({len(rf_powers)*len(detuning_range)} solves)")
        absorption_matrix = np.zeros((len(rf_powers), len(detuning_range)))
        
        for i, Omega_rf in enumerate(rf_powers):
            for j, delta_p in enumerate(detuning_range):
                H = -delta_p * (self.e * self.e.dag()) \
                    - delta_p * (self.r1 * self.r1.dag()) \
                    - delta_p * (self.r2 * self.r2.dag()) \
                    + 0.5 * self.Omega_p * (self.sigma_eg + self.sigma_eg.dag()) \
                    + 0.5 * self.Omega_c * (self.sigma_r1e + self.sigma_r1e.dag()) \
                    + 0.5 * Omega_rf * (self.sigma_r2r1 + self.sigma_r2r1.dag())
                
                rho_ss = qt.steadystate(H, self.c_ops)
                absorption_matrix[i, j] = qt.expect(self.e * self.e.dag(), rho_ss)
                
        self._plot_heatmap(detuning_range, rf_powers, absorption_matrix)

    def _plot_heatmap(self, x, y, z):
        plt.figure(figsize=(10, 7))
        # Use a raw string r'' to prevent invalid escape sequence syntax warnings
        plt.contourf(x, y, z, levels=100, cmap='viridis')
        plt.colorbar(label=r'Photodiode Absorption ($\mu$W)')
        plt.title('Rydberg Receiver Autler-Townes Splitting Map', fontsize=14, fontweight='bold')
        plt.xlabel('Probe Laser Detuning (MHz)', fontsize=12)
        plt.ylabel(r'HackRF Input Power ($\Omega_{rf}$)', fontsize=12)
        plt.tight_layout()
        plt.savefig('rydberg_heatmap_pro.png', dpi=300)
        logging.info("Heatmap saved successfully as 'rydberg_heatmap_pro.png'.")
        plt.show()

if __name__ == "__main__":
    rydberg_radio = RydbergReceiver(probe_power=0.5, coupling_power=4.0)
    
    # Optimized dimensions down from 150x100 to 60x40 for high performance locally
    detunings = np.linspace(-15, 15, 60)
    rf_power_levels = np.linspace(0, 10, 40)
    
    rydberg_radio.sweep_rf_power_heatmap(detunings, rf_power_levels)
