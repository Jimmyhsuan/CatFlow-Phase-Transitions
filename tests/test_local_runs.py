"""Data-free checks. Temporary, analytic inputs are created inside each test."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from analysis.runs import discover, paired_errors
from analysis.scaling import theory, fitted_nu, exponent_fits


def fixture(root,sizes=(16,),versions=(1,),q=None):
    """Smooth magnetic moments for plumbing tests, not a physical dataset."""
    family = 'potts' if q else 'ising'
    model = f'Potts_q{q}' if q else 'Ising'
    tag = model+'_L32_ens40_dT0.05'
    folder = root/family/('model_'+tag)
    summaries,obs = folder/'analysis/batches', folder/'observables'
    summaries.mkdir(parents=True)
    obs.mkdir()
    tc = (1 if q else 2)/np.log1p(np.sqrt(q or 2))
    t = np.linspace(tc-.4,tc+.4,101)
    for L in sizes:
        for v in versions:
            run = f'{tag}_v{v}'
            info = dict(L=L,L0=32,model_tag=tag,seed=10+v,training_delta_T=.05,
                        training_ensemble_size=40,inference_delta_T=.008,checkpoint_filename=tag+'.pth')
            if q:
                info.update(q=q,version=v,J=1.,checkpoint_sha256='test',batch_id=f'B{L}_{v}',seed_mc=v+10)
            paths = []
            for s in ['MC','CatFlow']:
                path=obs/f'{L}_{v}_{s}.csv'
                paths.append('unavailable/old/location/'+path.name)
                x = t-(tc+.7/L+.0001*v)
                m2 = .40*np.exp(-.8*np.tanh(x*L/4))
                chi = .02*L**1.6*np.exp(-40*x*x)
                m = np.sqrt(m2-chi*t/L**2)
                pd.DataFrame(dict(info,source=s,run_tag=run,n_samples=20,Temperature=t,
                                  Magnetization=m,m2_mean=m2,Susceptibility=chi,Binder_Cumulant=.4)).to_csv(path,index=False)
            row = dict(info,n_temperatures=len(t),complete=True)
            if q:
                row.update(run_tag=run,mc_observables_path=paths[0],cat_observables_path=paths[1])
            else:
                row.update(version_idx=v,version_data=run,mc_path=paths[0],catflow_path=paths[1])
            pd.DataFrame([row]).to_csv(summaries/f'{model}_Batch_{L}_{v}.csv',index=False)
    return obs


class TestLocalRuns(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_no_inputs(self):
        self.assertEqual(discover(self.root),[])

    def test_relocatable_paired_curve(self):
        fixture(self.root)
        g, = discover(self.root)
        metrics = next(paired_errors(g))
        self.assertEqual(metrics['MC_status'],'ok')
        self.assertEqual(metrics['MSE'],0)
        self.assertEqual(metrics['height_error_pct'],0)
        self.assertEqual(metrics['temperature_error_pct'],0)

    def test_invalid_grid(self):
        f = fixture(self.root)/'16_1_MC.csv'
        df = pd.read_csv(f)
        df.loc[0,'Temperature'] -= .1
        df.to_csv(f,index=False)
        with self.assertRaisesRegex(ValueError,'grid'):
            discover(self.root)

    def test_wrong_seed(self):
        f = fixture(self.root)/'16_1_MC.csv'
        pd.read_csv(f).assign(seed=800).to_csv(f,index=False)
        with self.assertRaisesRegex(ValueError,'seed'):
            discover(self.root)

    def test_duplicate(self):
        fixture(self.root)
        path = next(self.root.rglob('*_Batch_*.csv'))
        path.with_name('Ising_Batch_duplicate.csv').write_bytes(path.read_bytes())
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            discover(self.root)

    def test_missing_partner(self):
        (fixture(self.root)/'16_1_CatFlow.csv').unlink()
        with self.assertRaises(FileNotFoundError):
            discover(self.root)

    def check_scaling(self, q):
        sizes = [16,20,24,28,32]
        fixture(self.root,sizes,(1,2,3),q)
        g, = discover(self.root)
        fits,peaks = theory(g,sizes)
        self.assertEqual(len(peaks),10)
        self.assertTrue((fits.Tc_sd>0).all())
        if q is None:
            self.assertAlmostEqual(fits.Tc.iloc[0],g.tc+.0002,places=4)
        manifest = self.root/'input.csv'
        pd.DataFrame(g.records).to_csv(manifest,index=False)
        for logs in ([False,True] if q==4 else [False]):
            result = fitted_nu(g,sizes,self.root,manifest,logs,count=5)
            exps, lines = exponent_fits(g,sizes,result)
            self.assertEqual(len(lines),30)
            self.assertEqual(len(exps),10)
            self.assertTrue(np.isfinite(exps.estimate).all())
            self.assertTrue(np.isfinite(result['summary'].Tc_X).all())

    def test_ising_scaling(self):
        self.check_scaling(None)

    def test_potts_scaling(self):
        self.check_scaling(4)
