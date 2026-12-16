"""Numerical checks independent of the real archived cohorts."""
import unittest
import numpy as np
import pandas as pd

from Ising_model.fixed_l_exponents import (
    TC, second_moment_xi, prepare_curves, fit_windows,
)


class FixedLTests(unittest.TestCase):
    def test_fourier_length_and_invalid_modes(self):
        L, target = 32, 3.5
        k = 2*np.pi*np.fft.fftfreq(L)
        dispersion = 4*(np.sin(k[:, None]/2)**2 + np.sin(k[None, :]/2)**2)
        spectrum = 1/(1 + target**2*dispersion)
        C = np.fft.ifft2(spectrum).real
        self.assertAlmostEqual(second_moment_xi(C), target, places=12)
        self.assertTrue(np.isnan(second_moment_xi(np.zeros((L, L)))))
        self.assertTrue(np.isnan(second_moment_xi(np.eye(2, 3))))

    def test_known_power_and_logarithm_with_whole_curve_bootstrap(self):
        t = np.geomspace(.03, .14, 12)
        curves = {}
        for name, exponent in [('beta', .125), ('gamma', 1.75), ('nu', 1.), ('cv_plus', .6)]:
            curves[name] = {}
            T = TC*(1-t if name == 'beta' else 1+t)
            y = (.6*-np.log(t)+1 if name == 'cv_plus' else
                 t**(exponent if name == 'beta' else -exponent))
            for source in ('MC', 'CatFlow'):
                curves[name][source] = dict(x=T, y=y, boot=np.tile(y, (100, 1)), n_repeats=6)
        # Supply a valid measured xi gate at exactly the same temperatures.
        # Override only gate thresholds here to admit this analytic synthetic curve.
        fits, _ = fit_windows(curves, 512, temperature_windows=((.025, .15),),
                              xi_min=0, xi_fraction=1)
        for name, expected in [('beta', .125), ('gamma', 1.75), ('nu', 1.), ('cv_plus', .6)]:
            for r in fits.loc[fits.observable == name].itertuples():
                self.assertAlmostEqual(r.estimate, expected, places=11)
                self.assertAlmostEqual(r.bootstrap_sd, 0, places=11)

    def test_sparse_data_never_fabricates_an_exponent(self):
        curve = dict(x=np.array([1.5, TC, 3.]), y=np.ones(3),
                     boot=np.ones((100, 3)), n_repeats=6)
        fits, _ = fit_windows({'gamma': {'MC': curve, 'CatFlow': curve}}, 32)
        self.assertTrue(fits.estimate.isna().all())
        self.assertTrue(fits.status.eq('insufficient_window_points').all())

    def test_spatial_exponent_and_strict_gate(self):
        r = np.arange(1, 17)
        c = dict(x=r, y=r**(-.25), boot=np.tile(r**(-.25), (100, 1)), n_repeats=4)
        fits, _ = fit_windows({'eta': {'MC': c, 'CatFlow': c}}, 64,
                              spatial_windows=((3, 10),))
        np.testing.assert_allclose(fits.estimate, .25, atol=1e-12)
        t = np.linspace(.04, .14, 8)
        c = dict(x=TC*(1-t), y=t**.125, boot=np.tile(t**.125, (100, 1)), n_repeats=4)
        fits, _ = fit_windows({'beta': {'MC': c, 'CatFlow': c}}, 32, require_xi_gate=True)
        self.assertTrue(fits.estimate.isna().all())

    def test_common_temperatures_and_bootstrap_reproducibility(self):
        rows = []
        for source in ('MC', 'CatFlow'):
            for v in (1, 2, 3):
                for T in (2., 2.1, 2.2):
                    if (source, v, T) == ('MC', 3, 2.1):
                        continue
                    rows.append(dict(source=source, version=v, T=T, channel='csv',
                                     mabs=v*T/10, cv=v+T, chi=np.nan, xi=np.nan, C=None))
        a, _ = prepare_curves(pd.DataFrame(rows), 32, n_boot=100, seed=17)
        b, _ = prepare_curves(pd.DataFrame(rows), 32, n_boot=100, seed=17)
        np.testing.assert_array_equal(a['beta']['MC']['x'], [2., 2.2])
        np.testing.assert_array_equal(a['beta']['MC']['boot'], b['beta']['MC']['boot'])
        # Values at both temperatures share the same resampled repeat mean.
        np.testing.assert_allclose(a['beta']['MC']['boot'][:, 0]/2,
                                   a['beta']['MC']['boot'][:, 1]/2.2)


if __name__ == '__main__':
    unittest.main()
