"""Compatibility imports; implementation lives in analysis_functions."""
try:
    from .analysis_functions import (critical_temperature, energy_per_spin, energy_statistics, block_bootstrap_energy, load_curves, analyze, design, fit_windows, comparison, direct_energy_scan, direct_peak_points)
except ImportError:
    from analysis_functions import (critical_temperature, energy_per_spin, energy_statistics, block_bootstrap_energy, load_curves, analyze, design, fit_windows, comparison, direct_energy_scan, direct_peak_points)
