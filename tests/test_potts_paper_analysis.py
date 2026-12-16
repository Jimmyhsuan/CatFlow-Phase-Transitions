"""Scientific invariants for PRE supplemental analysis (no MC/inference)."""
import unittest
from unittest.mock import patch
from pathlib import Path
import tempfile
import hashlib
import numpy as np
import pandas as pd

from Potts_model.paper_analysis import (
    estimate, peak, Q4_LOG_POWERS, THEORY, curve_points, run_analysis, load_inputs,
)


def scaling_points(q, corrected=False):
    L=np.array([16,20,24,28,32],float)
    nu=THEORY[q]['nu']
    logs=Q4_LOG_POWERS if corrected else {}
    factor=lambda key: np.log(L)**logs.get(key,0.)
    return pd.DataFrame(dict(q=q,source='CatFlow',L=L,
        D2_height=L**(1/nu)*factor('D2'),
        Susceptibility_height=L**(THEORY[q]['gamma']/nu)*factor('Susceptibility'),
        Capacity_height=(2*np.log(L)+1 if q==2 else
                         L**(THEORY[q]['alpha']/nu)*factor('Capacity')),
        M_Tc=L**(-THEORY[q]['beta']/nu)*factor('Magnetization'),
        Susceptibility_T=.9+.2*L**(-1/nu)*(np.log(L)**.75 if corrected else 1.)))


class PaperAnalysisTests(unittest.TestCase):
    def test_covariance_nu_shared_by_composite_exponents_and_tc(self):
        points=scaling_points(3)
        result=estimate(points,3).set_index('quantity')
        for key,value in THEORY[3].items():
            self.assertAlmostEqual(result.loc[key,'estimate'],value,places=11)
        self.assertAlmostEqual(result.loc['Tc','estimate'],.9,places=11)
        # Change only D2: beta and gamma must change with the SAME nu.
        points.D2_height=points.L**2
        changed=estimate(points,3).set_index('quantity')
        self.assertAlmostEqual(changed.loc['nu','estimate'],.5)
        for key in ['beta','gamma','alpha']:
            self.assertAlmostEqual(changed.loc[key,'estimate']/result.loc[key,'estimate'],.5/THEORY[3]['nu'])

    def test_q4_log_signs_and_tc_shift(self):
        result=estimate(scaling_points(4,True),4,'leading_log').set_index('quantity')
        for key,value in THEORY[4].items():
            self.assertAlmostEqual(result.loc[key,'estimate'],value,places=11)
        self.assertAlmostEqual(result.loc['Tc','estimate'],.9,places=11)
        pure=estimate(scaling_points(4,True),4).set_index('quantity')
        self.assertGreater(abs(pure.loc['nu','estimate']-2/3),.01)

    def test_q2_heat_fit_has_background_and_no_fabricated_alpha(self):
        result=estimate(scaling_points(2),2).set_index('quantity')
        self.assertNotIn('alpha',result.index)
        self.assertAlmostEqual(result.loc['C_log_A','estimate'],2.)
        self.assertAlmostEqual(result.loc['C_log_B','estimate'],1.)
        self.assertTrue(np.isnan(result.loc['C_log_A','relative_error_pct']))

    def test_unresolved_and_boundary_peaks_rejected(self):
        t=np.linspace(.8,1.2,9)
        self.assertEqual(peak(t,t)['status'],'boundary')
        self.assertTrue(np.isnan(peak(t,t)['height']))
        self.assertEqual(peak(t,np.ones(len(t)))['status'],'flat')
        p=peak(t,3-4*(t-1.012)**2)
        self.assertAlmostEqual(p['T'],1.012)
        self.assertAlmostEqual(p['height'],3.)

    def test_no_continuous_nu_for_first_order(self):
        p=scaling_points(3)
        p.Capacity_height=p.L**2; p.Susceptibility_height=2*p.L**2
        p.Susceptibility_T=.8+3*p.L**-2
        r=estimate(p,6).set_index('quantity')
        self.assertNotIn('nu',r.index)
        self.assertAlmostEqual(r.loc['p_C','estimate'],2.)
        self.assertEqual(r.loc['p_C','theory'],2.)
        self.assertAlmostEqual(r.loc['p_chi','estimate'],2.)
        self.assertAlmostEqual(r.loc['Tc','estimate'],.8)

    def test_bootstrap_changes_whole_version_curves_before_peak_search(self):
        t=np.linspace(.8,1.2,9)
        a=np.ones((3,len(t),5))
        for k,center in enumerate([.9,1.,1.1]):
            a[k,:,0]=3-(t-center)**2
            a[k,:,2]=4-(t-center)**2
            a[k,:,3]=5-(t-center)**2
        curves={(3,'CatFlow',16):dict(T=t,values=a)}
        p=curve_points(curves,3,'CatFlow',(0,0,0)).iloc[0]
        self.assertAlmostEqual(p.D2_T,.9)
        self.assertAlmostEqual(p.Susceptibility_T,.9)
        p=curve_points(curves,3,'CatFlow',(0,1,2)).iloc[0]
        self.assertAlmostEqual(p.D2_T,1.)

    def test_size_limit_rejected_before_reading_or_writing(self):
        with self.assertRaisesRegex(ValueError,'L0'):
            run_analysis('/nonexistent','/nonexistent',sizes=(16,32,64),declared_L0=32)

    def test_generation_digest_absence_is_disclosed_and_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);checkpoint=root/'weights.pth'
            checkpoint.write_bytes(b'synthetic-test-checkpoint')
            records={}
            t=np.linspace(.8,1.2,7)
            for version in [1,2,3]:
                r=dict(batch_id=f'test-{version}',checkpoint_path=str(checkpoint),
                       batch_manifest_path='test-manifest',n_temperatures=len(t))
                for source,prefix in [('MC','mc'),('CatFlow','cat')]:
                    p=root/f'{source}-{version}.csv'
                    pd.DataFrame(dict(q=3,L=16,L0=32,version=version,source=source,
                        batch_id=r['batch_id'],Temperature=t,n_samples=1500,D2_status='ok',
                        D2=1.,Magnetization=.5,Susceptibility=1.,Capacity=1.,m2_mean=.3)).to_csv(p,index=False)
                    r[f'{prefix}_observables_path']=str(p)
                records[version]=r
            selector=lambda *a,**k:records[a[3]]
            jsd=lambda r:pd.DataFrame(dict(Temperature=t,JSD_E=0.,JSD_M=0.))
            with patch('Potts_model.paper_analysis.load_batch_results',side_effect=selector),\
                 patch('Potts_model.paper_analysis.read_batch_jsd',side_effect=jsd):
                curves,inputs,*_=load_inputs(root,[3],[16],[1,2,3],32)
                self.assertEqual(len(curves),2)
                self.assertFalse(inputs.generation_checkpoint_digest_recorded.any())
                self.assertTrue(inputs.checkpoint_binding.str.contains('absent').all())
                self.assertTrue(inputs.checkpoint_sha256.eq(hashlib.sha256(checkpoint.read_bytes()).hexdigest()).all())
                records[1]['checkpoint_sha256']='wrong-generation-digest'
                with self.assertRaisesRegex(ValueError,'hash mismatch'):
                    load_inputs(root,[3],[16],[1,2,3],32)


if __name__=='__main__':
    unittest.main()
