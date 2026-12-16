"""Compatibility imports; implementation lives in analysis_functions."""
try:
    from .analysis_functions import (validate_q, exact_tc, scaling_variable, get_peak_quadratic, load_peak_data, fit_fss, plot_fss, fit_fss_unknown, predict_fss_unknown)
except ImportError:
    from analysis_functions import (validate_q, exact_tc, scaling_variable, get_peak_quadratic, load_peak_data, fit_fss, plot_fss, fit_fss_unknown, predict_fss_unknown)
