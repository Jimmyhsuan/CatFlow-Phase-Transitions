"""Compatibility imports; implementation lives in analysis_functions."""
try:
    from .analysis_functions import (distribution_path, save_potts_distribution, distributions_complete, plot_potts_distributions, plot_saved_potts_distributions)
except ImportError:
    from analysis_functions import (distribution_path, save_potts_distribution, distributions_complete, plot_potts_distributions, plot_saved_potts_distributions)
