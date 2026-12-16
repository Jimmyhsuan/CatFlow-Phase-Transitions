"""Paired Potts covariance, experiment isolation, storage and peak resolution."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from Potts_model.analysis_functions import (
    covariance_d2, observable_row, save_observables_with_d2, load_observable_csv,
    load_moments, derivative_curves, fit_derivative_peaks, format_run_tag,
    diagnostic_temperature_points, temperature_grid, dataset_directory,
    export_derivative_analysis, save_potts_distribution,
)
from Potts_model.inference_funciton import run_potts_scan


def metadata(version=1, q=3):
    return dict(q=q,L0=8,seed=17,run_tag=format_run_tag('v1',.025,.05,version,8),
                model_tag='v1',training_delta_T=.025,inference_delta_T=.05,J=1.)


def save_path(root, L=4, q=3, version=1, source='MC'):
    tag=metadata(version,q)['run_tag'];src='Cat' if source=='CatFlow' else 'MC'
    return Path(root)/'observables'/f'Potts_Data_{src}_Model_L{L}_{tag}_q{q}.csv'


class PottsD2Tests(unittest.TestCase):
    def test_temperature_grid_deduplicates_float_endpoint(self):
        targets=diagnostic_temperature_points(1.13,1.30,2)
        base=temperature_grid(1.13,1.30,.01)
        self.assertEqual(len(base),18)
        np.testing.assert_allclose(np.diff(base),.01,rtol=0,atol=1e-12)
        grid=temperature_grid(1.13,1.30,.01,targets.values())
        self.assertEqual(len(grid),19)
        self.assertEqual(len(np.unique(grid.round(6))),len(grid))
        self.assertIn(targets['Tc'],grid)
        self.assertEqual(grid[-1],1.30)

    def test_paired_total_energy_and_majority_magnetization(self):
        s=torch.stack([torch.zeros((3,3),dtype=torch.long),
                       torch.tensor([[0,1,2],[1,2,0],[2,0,1]]),
                       torch.tensor([[0,0,0],[0,1,1],[0,2,2]])])
        a=s.numpy();E=-((a==np.roll(a,1,-1)).astype(float)+(a==np.roll(a,1,-2))).sum((1,2))
        m=(3*np.stack([(a==k).mean((1,2)) for k in range(3)],-1).max(-1)-1)/2
        result=covariance_d2(s,3,batch_size=1)
        self.assertEqual(result['n_samples'],3)
        self.assertAlmostEqual(result['D2'],E.mean()-(E*m*m).mean()/(m*m).mean(),places=13)
        self.assertAlmostEqual(result['E_total_mean'],E.mean())
        self.assertGreater(result['D2'],0)
        self.assertAlmostEqual(covariance_d2(s,3,J=2)['D2'],2*result['D2'])

    def test_zero_m2_and_invalid_states(self):
        s=torch.tensor([[[0,1],[1,0]]])
        r=covariance_d2(s,2)
        self.assertEqual(r['D2_status'],'zero_m2');self.assertTrue(np.isnan(r['D2']))
        for bad in [s+2,s.float()+.5,s[:, :, :1]]:
            with self.assertRaises(ValueError):covariance_d2(bad,2)

    def test_normalizations_and_proxy(self):
        s=torch.stack([torch.zeros((2,2),dtype=torch.long),torch.tensor([[0,1],[1,0]])])
        for source in ['MC','CatFlow']:
            row=observable_row(s,2.,2,source=source,metadata=metadata(q=2))
            self.assertEqual(row['Energy'],-1.)
            self.assertEqual(row['Capacity'],2.)
            self.assertEqual(row['Susceptibility'],.5)
            self.assertEqual(row['D2_method'],'covariance' if source=='MC' else 'covariance_proxy')

    def test_whole_curve_regeneration_and_latest_filename(self):
        with tempfile.TemporaryDirectory() as root:
            s=torch.zeros((3,4,4),dtype=torch.long)
            old=pd.DataFrame([observable_row(s,.9,3,source='MC',metadata=metadata())])
            path=save_path(root);save_observables_with_d2(old,path);before=path.read_bytes()
            new=old.copy();new['Energy']=-.25;new['D2']=-3.
            a=save_observables_with_d2(new,path);new['D2']=-7.
            b=save_observables_with_d2(new,path)
            self.assertNotEqual(a,b);self.assertEqual(path.read_bytes(),before)
            selected,chosen=load_observable_csv(root,'MC',4,1,3,'v1',8,.025,.05)
            self.assertEqual(chosen,b);self.assertEqual(selected.D2.iloc[0],-7.)
            self.assertEqual(selected.Energy.iloc[0],-.25)
            # mtime does not determine selection.
            import os
            os.utime(a,(2000000000,2000000000))
            self.assertEqual(load_observable_csv(root,'MC',4,1,3,'v1',8,.025,.05)[1],b)

    def test_q_and_model_isolation_metadata_rejection(self):
        with tempfile.TemporaryDirectory() as root:
            frame=pd.DataFrame([observable_row(torch.zeros((2,4,4),dtype=torch.long),1.,3,source='MC',metadata=metadata())])
            path=save_path(root);save_observables_with_d2(frame,path)
            self.assertIsNone(load_observable_csv(root,'MC',4,1,2,'v1',8,.025,.05)[0])
            self.assertIsNone(load_observable_csv(root,'MC',4,1,3,'v2',8,.025,.05)[0])
            frame['q']=2;frame.to_csv(path,index=False)
            with self.assertRaises(ValueError):load_observable_csv(root,'MC',4,1,3,'v1',8,.025,.05)

    def test_csv_precedence_no_temperature_stitch_and_npz_fallback(self):
        with tempfile.TemporaryDirectory() as root:
            s=torch.randint(3,(5,4,4));meta=metadata()
            save_potts_distribution(s,.8,root,'MC','different_1',3)
            a=load_moments(root,3,[4],[1],ks=(2,),model_tag='v1',train_L=8,training_delta_t=.025,inference_delta_t=.05)
            self.assertEqual(a.input_format.tolist(),['NPZ'])
            frame=pd.DataFrame([observable_row(s,1.,3,source='MC',metadata=meta)])
            frame['D2']=-12.;save_observables_with_d2(frame,save_path(root))
            a=load_moments(root,3,[4],[1],ks=(1,2),model_tag='v1',train_L=8,training_delta_t=.025,inference_delta_t=.05)
            self.assertEqual(a[a.k==2].input_format.tolist(),['D2_csv'])
            self.assertEqual(a[a.k==2]['T'].tolist(),[1.])
            self.assertEqual(a[a.k==2].covariance.tolist(),[-12.])
            self.assertEqual(a[a.k==1].input_format.tolist(),['NPZ'])

    def test_equal_run_weights_common_grid_and_numerical_derivative(self):
        rows=[]
        for version,offset in [(1,0.),(2,2.)]:
            for T in [1.,1.1,1.2,1.3,1.4]+([1.5] if version==1 else []):
                rows.append(dict(q=3,source='MC',L=8,k=2,version=version,T=T,
                                 covariance=2*T+offset,moment=np.exp(1/T),input_path='fake',input_format='D2_csv'))
        curves,inv=derivative_curves(pd.DataFrame(rows))
        c=curves[curves.method=='covariance']
        np.testing.assert_allclose(c.D,2*c['T']+1)
        self.assertEqual(len(c),5)
        np.testing.assert_allclose(curves[curves.method=='temperature_derivative'].D,1,atol=.02)

    def test_interior_peak_scaling_and_q_separation(self):
        rows=[]
        for q,p in [(2,1.),(3,1.2)]:
            for L in [8,16,32]:
                for T in np.linspace(.7,1.3,7):
                    rows.append(dict(q=q,source='MC',method='covariance',k=2,L=L,T=T,D=-L**p*(1-(T-1)**2)))
        peaks,fits=fit_derivative_peaks(pd.DataFrame(rows))
        for q,p in [(2,1.),(3,1.2)]:
            r=fits[(fits.q==q)&(fits.source=='MC')&(fits.method=='covariance')&(fits.k==2)].iloc[0]
            self.assertAlmostEqual(r.nu,1/p,places=10);self.assertEqual(r.status,'ok')
        for count in [3,4]:
            g=pd.DataFrame(rows).groupby(['q','source','method','k','L']).head(count)
            p,f=fit_derivative_peaks(g)
            self.assertTrue(p.D_peak.isna().all());self.assertTrue(f.nu.isna().all())
        g=pd.DataFrame(rows);g['D']=g['T']
        p,f=fit_derivative_peaks(g)
        self.assertTrue((p.status=='boundary_peak').all());self.assertTrue(f.nu.isna().all())

    def test_three_diagnostics_full_curve_metadata_for_both_sources(self):
        targets=diagnostic_temperature_points(.6,1.4,3)
        grid=temperature_grid(.6,1.4,.2,targets.values())
        s=torch.randint(3,(5,4,4))
        with tempfile.TemporaryDirectory() as root:
            for source in ['MC','CatFlow']:
                frame,path=run_potts_scan(None,grid,L=4,q=3,source=source,save_dir=root,
                                         metadata=metadata(),diagnostic_temperatures=targets,
                                         sample_provider=lambda T:s,ensemble_size=5)
                self.assertEqual(len(frame),len(grid));self.assertTrue(frame.D2.notna().all())
                archives=list((Path(root)/'distributions').glob(f'Potts_{source}_*.npz'))
                self.assertEqual(len(archives),3)
                phases=set()
                for a in archives:
                    with np.load(a,allow_pickle=False) as d:
                        phases.add(str(d['phase']));self.assertEqual(int(d['q']),3)
                        self.assertEqual(int(d['L0']),8)
                        for key in ['TL','Tc','TH','seed','n_samples','training_delta_T','inference_delta_T','energy_total']:
                            self.assertIn(key,d)
                self.assertEqual(phases,{'TL','Tc','TH'})
                initial=path.read_bytes()
                _,rerun=run_potts_scan(None,grid,L=4,q=3,source=source,save_dir=root,
                                       metadata=metadata(),diagnostic_temperatures=targets,
                                       sample_provider=lambda T:s,save_distributions=False)
                self.assertEqual(initial,path.read_bytes());self.assertIn('covariance',str(rerun))
                self.assertEqual(len(pd.read_csv(rerun)),len(grid))

    def test_export_provenance(self):
        moments=pd.DataFrame([dict(q=3,source='MC',L=8,version=1,T=T,k=2,moment=.5,
                                   covariance=T,input_path='/test/input.csv',input_format='D2_csv')
                              for T in np.linspace(.7,1.3,7)])
        with tempfile.TemporaryDirectory() as root:
            out=Path(root)/'analysis';export_derivative_analysis(moments,out)
            self.assertEqual(len(list(out.glob('*.csv'))),6)
            self.assertEqual(pd.read_csv(out/'inputs.csv').input_path.iloc[0],'/test/input.csv')

    def test_unknown_archive_metadata_and_exact_new_npz_fallback(self):
        with tempfile.TemporaryDirectory() as root:
            meta=metadata();meta['training_delta_T']=None
            meta['run_tag']=format_run_tag('v1',None,.05,1,8)
            s=torch.randint(3,(5,4,4))
            path=save_potts_distribution(s,.9,root,'MC',meta['run_tag'],3,metadata=meta)
            with np.load(path,allow_pickle=False) as data:
                for key in data.files: value=data[key]
                self.assertEqual(data['training_delta_T'].item(),'unknown')
            a=load_moments(root,3,[4],[1],ks=(2,),model_tag='v1',train_L=8,
                           training_delta_t=None,inference_delta_t=.05,allow_legacy=False)
            self.assertEqual(len(a),1);self.assertEqual(a.input_format.iloc[0],'NPZ')

    def test_strict_selection_excludes_unverified_legacy(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'Potts_Data_MC_Model_L4_different_1_q3.csv'
            pd.DataFrame(dict(Temperature=[1.],Energy=[-1.])).to_csv(path,index=False)
            self.assertIsNone(load_observable_csv(root,'MC',4,1,3,allow_legacy=False)[0])
            self.assertIsNotNone(load_observable_csv(root,'MC',4,1,3,allow_legacy=True)[0])

    def test_physical_couplings_do_not_mix(self):
        with tempfile.TemporaryDirectory() as root:
            s=torch.zeros((3,4,4),dtype=torch.long)
            for J in [1.,2.]:
                folder=dataset_directory(root,3,'v1',8,.025,J)
                frame=pd.DataFrame([observable_row(s,1.,3,source='MC',metadata=metadata(),J=J)])
                save_observables_with_d2(frame,save_path(folder))
            for J in [1.,2.]:
                frame,path=load_observable_csv(root,'MC',4,1,3,'v1',8,.025,.05,J)
                self.assertEqual(frame.J.iloc[0],J)
                self.assertEqual(frame.Energy.iloc[0],-2*J)


if __name__=='__main__':unittest.main()
