"""Compatibility imports; implementation lives in analysis_functions."""
try:
    from .analysis_functions import (load_peak_shift_data, peak_temperatures, fit_temperature_differences, difference_diagnostics, fit_tc_fixed_p, difference_jackknife)
except ImportError:
    from analysis_functions import (load_peak_shift_data, peak_temperatures, fit_temperature_differences, difference_diagnostics, fit_tc_fixed_p, difference_jackknife)
