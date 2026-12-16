import unittest
import numpy as np
import pandas as pd
from Potts_model.analysis_functions import fit_fss_unknown, predict_fss_unknown

class UnknownFSSTests(unittest.TestCase):
    def test_recover_unlisted_exponent_and_tc(self):
        L=np.array([12,16,20,24,32,48,64.])
        stats=pd.DataFrame({'L':L,'Tc_mean':.8765+.15*(L/24)**(-1.37)})
        r=fit_fss_unknown(stats)
        self.assertAlmostEqual(r['Tc'],.8765,places=6)
        self.assertAlmostEqual(r['p'],1.37,places=5)
        np.testing.assert_allclose(predict_fss_unknown(r,1/L),stats.Tc_mean,atol=1e-7)
        self.assertAlmostEqual(float(predict_fss_unknown(r,0)),r['Tc'])
        self.assertLess(r['loo_rmse'],1e-7)

    def test_q_labels_do_not_affect_fit(self):
        L=np.array([16,20,24,28,32.]);y=1+.1*(L/24)**(-.7)
        a=fit_fss_unknown(pd.DataFrame(dict(L=L,Tc_mean=y,q=2)),compute_loo=False)
        b=fit_fss_unknown(pd.DataFrame(dict(L=L,Tc_mean=y,q=6)),compute_loo=False)
        self.assertEqual(a['Tc'],b['Tc']);self.assertEqual(a['p'],b['p'])

    def test_bound_and_insufficient_data(self):
        L=np.array([16,20,24,28,32.])
        stats=pd.DataFrame(dict(L=L,Tc_mean=1+.1*(L/24)**(-3.)))
        r=fit_fss_unknown(stats,p_bounds=(.1,1.),compute_loo=False)
        self.assertEqual(r['status'],'p_at_bound')
        self.assertTrue(np.isnan(r['Tc_ci_low']))
        with self.assertRaises(ValueError):fit_fss_unknown(stats.iloc[:3])

if __name__=='__main__':unittest.main()
