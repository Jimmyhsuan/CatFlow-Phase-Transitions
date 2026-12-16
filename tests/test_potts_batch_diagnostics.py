import tempfile
import unittest
from unittest.mock import MagicMock, patch
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from Potts_model.analysis_functions import (
    discrete_jsd,collect_potts_jsd_samples,compare_potts_jsd,format_run_tag,
    diagnostic_temperature_points,load_batch_results,read_batch_jsd,
    read_diagnostic_manifest,plot_batch_diagnostics,load_observable_csv,load_moments)
from Potts_model.inference_funciton import run_potts_batch,run_potts_scan


class PottsBatchTests(unittest.TestCase):
    def setUp(self):
        self.targets=diagnostic_temperature_points(.8,1.4,2)
        self.grid=np.array([.8,1.,self.targets['Tc'],1.3,1.4])
        self.meta=dict(L0=8,seed=42,run_tag=format_run_tag('v1',None,.1,1,8),
                       model_tag='v1',training_delta_T=None,inference_delta_T=.1,J=1.)
        ordered=torch.zeros((4,4),dtype=torch.long)
        balanced=(torch.arange(4)[:,None]+torch.arange(4)[None,:])%2
        self.uniform=torch.stack([ordered]*4)
        self.mixed=torch.stack([ordered,balanced,ordered,balanced])

    def batch(self,root,peak=1.,**kwargs):
        def cat(T):return self.mixed if T==peak else self.uniform
        def mc(T):return self.mixed[:3] if T==peak else self.uniform[:3]
        kwargs.setdefault('ensemble_size_cat',4)
        kwargs.setdefault('ensemble_size_mc',3)
        return run_potts_batch(None,self.grid,L=4,q=2,save_dir=root,metadata=self.meta,
                               diagnostic_temperatures=self.targets,
                               sample_providers={'CatFlow':cat,'MC':mc},bins=8,batch_size=2,**kwargs)

    def test_resume_skips_complete_legacy_batch_without_writing(self):
        with tempfile.TemporaryDirectory() as root:
            first=self.batch(root,show_progress=False)
            # Old complete batches predate temperature batching metadata.
            manifest=Path(first['batch_manifest_path'])
            old=pd.read_csv(manifest).drop(columns=['temperature_batch_size_cat','temperature_batch_size_mc',
                'cat_distribution_paths','mc_distribution_paths'])
            old.to_csv(manifest,index=False)
            before={p:p.read_bytes() for p in Path(root).rglob('*') if p.is_file()}
            with patch('Potts_model.inference_funciton.tqdm') as progress, \
                 patch('Potts_model.inference_funciton.run_potts_scan',side_effect=AssertionError('must not resample')):
                resumed=self.batch(root,resume_completed=True,temperature_batch_size_cat=2,temperature_batch_size_mc=4)
            self.assertTrue(resumed['skipped_existing'])
            self.assertEqual(resumed['batch_id'],first['batch_id'])
            progress.assert_not_called()
            self.assertEqual(before,{p:p.read_bytes() for p in Path(root).rglob('*') if p.is_file()})

    def test_resume_requires_matching_grid_and_can_find_an_older_match(self):
        with tempfile.TemporaryDirectory() as root:
            first=self.batch(root,show_progress=False)
            grid=np.sort(np.r_[self.grid,1.2])
            changed=run_potts_batch(None,grid,L=4,q=2,save_dir=root,metadata=self.meta,
                diagnostic_temperatures=self.targets,resume_completed=True,show_progress=False,
                sample_providers={'CatFlow':lambda T:self.mixed,'MC':lambda T:self.mixed[:3]},
                ensemble_size_cat=4,ensemble_size_mc=3,bins=8,batch_size=2)
            self.assertFalse(changed['skipped_existing'])
            self.assertNotEqual(changed['batch_id'],first['batch_id'])
            resumed=self.batch(root,resume_completed=True,show_progress=False)
            self.assertTrue(resumed['skipped_existing'])
            self.assertEqual(resumed['batch_id'],first['batch_id'])

    def test_resume_rejects_missing_archives_and_changed_sampling(self):
        with tempfile.TemporaryDirectory() as root:
            first=self.batch(root,show_progress=False)
            diagnostic=read_diagnostic_manifest(first,'MC')
            Path(diagnostic.distribution_path.iloc[0]).unlink()
            repaired=self.batch(root,resume_completed=True,show_progress=False)
            self.assertFalse(repaired['skipped_existing'])
            self.assertNotEqual(repaired['batch_id'],first['batch_id'])
            changed=self.batch(root,resume_completed=True,num_steps=11,show_progress=False)
            self.assertFalse(changed['skipped_existing'])
            self.assertNotEqual(changed['batch_id'],repaired['batch_id'])

    def test_resume_respects_explicit_regeneration_and_three_point_outputs(self):
        with tempfile.TemporaryDirectory() as root:
            options=dict(save_jsd_curve=False,save_chi_peak_diagnostic=False,show_progress=False)
            first=self.batch(root,**options)
            resumed=self.batch(root,resume_completed=True,**options)
            self.assertTrue(resumed['skipped_existing'])
            self.assertEqual(resumed['batch_id'],first['batch_id'])
            regenerated=self.batch(root,resume_completed=True,regenerate_sample_archives=True,**options)
            self.assertFalse(regenerated['skipped_existing'])

    def test_resume_checks_checkpoint_contents(self):
        with tempfile.TemporaryDirectory() as root:
            checkpoint=Path(root)/'weight.pth';checkpoint.write_bytes(b'first checkpoint')
            meta={**self.meta,'checkpoint_path':str(checkpoint)}
            def run():
                return run_potts_batch(None,self.grid,L=4,q=2,save_dir=root,metadata=meta,
                    diagnostic_temperatures=self.targets,resume_completed=True,show_progress=False,
                    sample_providers={'CatFlow':lambda T:self.mixed,'MC':lambda T:self.mixed[:3]},
                    ensemble_size_cat=4,ensemble_size_mc=3,bins=8,batch_size=2)
            first=run()
            self.assertTrue(run()['skipped_existing'])
            checkpoint.write_bytes(b'changed checkpoint')
            changed=run()
            self.assertFalse(changed['skipped_existing'])
            self.assertNotEqual(first['checkpoint_sha256'],changed['checkpoint_sha256'])

    def test_discrete_jsd_extremes_and_unequal_counts(self):
        self.assertAlmostEqual(discrete_jsd([0,0,1,1],[0,1]),0)
        self.assertAlmostEqual(discrete_jsd([0,0],[1,1,1]),np.log(2))
        self.assertAlmostEqual(discrete_jsd([0,1],[1,2]),discrete_jsd([1,2],[0,1]))
        with self.assertRaises(ValueError):discrete_jsd([], [1])

    def test_separate_progress_bars_for_both_sources(self):
        with tempfile.TemporaryDirectory() as root:
            bars=[MagicMock(),MagicMock()]
            with patch('Potts_model.inference_funciton.tqdm',side_effect=bars) as factory:
                self.batch(root)
                self.assertEqual(factory.call_count,2)
                for source,bar,call in zip(['CatFlow','MC'],bars,factory.call_args_list):
                    self.assertEqual(call.kwargs['total'],len(self.grid))
                    self.assertIn('L=4',call.kwargs['desc'])
                    self.assertTrue(call.kwargs['desc'].startswith(source+':'))
                    self.assertEqual(bar.update.call_count,len(self.grid))
                    self.assertTrue(all(c.args==(1,) for c in bar.update.call_args_list))
                    sources={c.kwargs['source'] for c in bar.set_postfix.call_args_list if 'source' in c.kwargs}
                    self.assertEqual(sources,{source})
                    bar.close.assert_called_once()

    def test_temperature_batches_reach_both_samplers_and_keep_rows_paired(self):
        mixed=self.mixed
        calls={'CatFlow':[],'MC':[]}
        class FakeGenerator:
            def __init__(self,model,temperatures,ensemble_size,num_steps,temp_chunk_size,*args,**kwargs):
                self.temperatures=temperatures
                calls['CatFlow'].append(list(temperatures))
                self.chunk_size=temp_chunk_size
            def generate_chunks(self):
                assert len(self.temperatures)<=self.chunk_size
                yield torch.stack([mixed for _ in self.temperatures]),None
        class FakeMC:
            def __init__(self,**kwargs):
                self.temperatures=kwargs['T'].tolist()
                calls['MC'].append(self.temperatures)
                assert kwargs['pt_enabled'] is False
            def __call__(self,**kwargs):
                # Same per-temperature sweeps and thinning as the unbatched run.
                assert kwargs==dict(n_sweeps=80,n_therm=800,decorrelate=40)
                return torch.stack([mixed for _ in self.temperatures])
        with tempfile.TemporaryDirectory() as root:
            with patch('Potts_model.inference_funciton.generate_with_torchdiffeq',FakeGenerator), \
                 patch('Potts_model.lattice_field_mcmc.PottsModel2D',FakeMC):
                record=run_potts_batch(None,self.grid,L=4,q=2,save_dir=root,metadata=self.meta,
                    diagnostic_temperatures=self.targets,temperature_batch_size_cat=2,
                    temperature_batch_size_mc=3,ensemble_size_cat=4,ensemble_size_mc=4,n_chains=2,
                    save_distributions=False,save_chi_peak_diagnostic=False,show_progress=False)
            self.assertEqual([len(c) for c in calls['CatFlow']],[2,2,1])
            self.assertEqual([len(c) for c in calls['MC']],[3,2])
            np.testing.assert_allclose(np.concatenate(calls['CatFlow']),self.grid,rtol=0,atol=0)
            np.testing.assert_allclose(np.concatenate(calls['MC']),self.grid,rtol=0,atol=1e-7)
            for key,batch_size in [('cat',2),('mc',3)]:
                frame=pd.read_csv(record[key+'_observables_path'])
                np.testing.assert_allclose(frame.Temperature,self.grid)
                self.assertTrue(frame.n_samples.eq(4).all())
                self.assertTrue(frame.temperature_batch_size.eq(batch_size).all())
                self.assertTrue(frame.D2.notna().all())
            jsd=read_batch_jsd(record)
            np.testing.assert_allclose(jsd.JSD_E,0)
            np.testing.assert_allclose(jsd.JSD_M,0)

    def test_temperature_batch_size_validation(self):
        with tempfile.TemporaryDirectory() as root:
            for invalid in [0,-1,1.5,True]:
                with self.assertRaises(ValueError):self.batch(root,temperature_batch_size_cat=invalid)
                with self.assertRaises(ValueError):self.batch(root,temperature_batch_size_mc=invalid)
                with self.assertRaises(ValueError):
                    run_potts_scan(None,self.grid,L=4,q=2,source='MC',save_dir=root,
                        metadata=self.meta,diagnostic_temperatures=self.targets,
                        temperature_batch_size=invalid,sample_provider=lambda T:self.mixed)
            self.assertEqual(list(Path(root).iterdir()),[])

    def test_progress_excludes_cached_sources_and_closes_on_error(self):
        with tempfile.TemporaryDirectory() as root:
            options=dict(save_jsd_curve=False,save_chi_peak_diagnostic=False,save_distributions=False)
            self.batch(root,**options)
            with patch('Potts_model.inference_funciton.tqdm') as factory:
                self.batch(root,**options)
                factory.assert_not_called()
            # If only the MC CSV is missing, only the MC bar is created.
            for path in Path(root).rglob('Potts_Data_MC_*.csv'):
                path.unlink()
            with patch('Potts_model.inference_funciton.tqdm') as factory:
                self.batch(root,**options)
                factory.assert_called_once()
                self.assertTrue(factory.call_args.kwargs['desc'].startswith('MC:'))
                self.assertEqual(factory.return_value.update.call_count,len(self.grid))
                factory.return_value.close.assert_called_once()
        with tempfile.TemporaryDirectory() as root:
            with patch('Potts_model.inference_funciton.tqdm') as factory:
                with self.assertRaisesRegex(RuntimeError,'sampling failed'):
                    run_potts_batch(None,self.grid,L=4,q=2,save_dir=root,metadata=self.meta,
                        diagnostic_temperatures=self.targets,
                        sample_providers={'CatFlow':lambda T:(_ for _ in ()).throw(RuntimeError('sampling failed'))})
                factory.return_value.close.assert_called_once()

    def test_potts_support_and_q_isolation(self):
        a=collect_potts_jsd_samples(self.mixed,2)
        np.testing.assert_array_equal(a['energy_label'],[-32,0,-32,0])
        np.testing.assert_array_equal(a['magnetization_label'],[16,8,16,8])
        self.assertEqual(compare_potts_jsd(a,a)['JSD_M'],0)
        for key,value in [('q',3),('L',8),('J',2.)]:
            b={**a,key:value}
            with self.assertRaises(ValueError):compare_potts_jsd(a,b)

    def test_four_diagnostics_and_csv_to_plot(self):
        with tempfile.TemporaryDirectory() as root:
            r=self.batch(root)
            jsd=read_batch_jsd(r)
            self.assertEqual(len(jsd),len(self.grid))
            self.assertTrue((jsd.n_cat==4).all());self.assertTrue((jsd.n_mc==3).all())
            self.assertTrue(jsd.JSD_E.between(0,np.log(2)).all())
            for source,key in [('CatFlow','cat'),('MC','mc')]:
                d=read_diagnostic_manifest(r,source)
                self.assertEqual(set(d.phase),{'TL','Tc_exact','Tchi_peak','TH'})
                self.assertEqual(d.distribution_path.nunique(),4)
                peak=d[d.phase=='Tchi_peak'].iloc[0]
                self.assertEqual(peak.Temperature,1.);self.assertEqual(peak.peak_status,'ok')
                for path in d.distribution_path:
                    with np.load(path,allow_pickle=False) as archive:
                        for field in archive.files:val=archive[field]
                        self.assertEqual(str(archive['batch_id']),r['batch_id'])
                        self.assertIn('energy_total',archive)
                frame=pd.read_csv(r[key+'_observables_path'])
                self.assertTrue(frame.batch_id.eq(r['batch_id']).all())
                self.assertTrue(frame.D2.notna().all())
            fig=plot_batch_diagnostics(r);self.assertEqual(len(fig.axes),12);plt.close(fig)
            fig,ax=plt.subplots();ax.plot(jsd.Temperature,jsd.JSD_E);plt.close(fig)
            self.assertEqual(len(list(Path(root).rglob('*.npz'))),8)
            self.assertFalse(any('jsd_samples' in str(p) for p in Path(root).rglob('*')))

    def test_peak_at_tc_has_two_labels_one_archive(self):
        with tempfile.TemporaryDirectory() as root:
            r=self.batch(root,peak=self.targets['Tc'])
            for source in ['MC','CatFlow']:
                d=read_diagnostic_manifest(r,source).set_index('phase')
                self.assertEqual(d.distribution_path.nunique(),3)
                self.assertEqual(d.loc['Tc_exact','distribution_path'],d.loc['Tchi_peak','distribution_path'])
                with np.load(d.loc['Tchi_peak','distribution_path']) as data:
                    self.assertEqual(set(data['phases']),{'Tc_exact','Tchi_peak'})

    def test_tied_boundary_first_and_distinct_source_peaks(self):
        with tempfile.TemporaryDirectory() as root:
            r=self.batch(root,peak=-1)
            d=read_diagnostic_manifest(r,'MC')
            self.assertTrue((d.n_peak_ties==len(self.grid)).all())
            self.assertTrue(d.peak_at_boundary.all())
            self.assertTrue(d.peak_status.eq('boundary_tied').all())
            self.assertEqual(d[d.phase=='Tchi_peak'].Temperature.iloc[0],self.grid[0])
        with tempfile.TemporaryDirectory() as root:
            r=run_potts_batch(None,self.grid,L=4,q=2,save_dir=root,metadata=self.meta,
                diagnostic_temperatures=self.targets,sample_providers={
                    'CatFlow':lambda T:self.mixed if T==1. else self.uniform,
                    'MC':lambda T:self.mixed if T==1.3 else self.uniform})
            cat=read_diagnostic_manifest(r,'CatFlow');mc=read_diagnostic_manifest(r,'MC')
            self.assertEqual(cat.T_chi_peak.iloc[0],1.)
            self.assertEqual(mc.T_chi_peak.iloc[0],1.3)
            self.assertEqual(len(read_batch_jsd(r)),len(self.grid))

    def test_regeneration_preserves_files_and_complete_batch_selection(self):
        with tempfile.TemporaryDirectory() as root:
            a=self.batch(root)
            paths=[a['cat_observables_path'],a['mc_observables_path'],a['jsd_path']]
            before={p:Path(p).read_bytes() for p in paths}
            b=self.batch(root)
            self.assertNotEqual(a['batch_id'],b['batch_id'])
            self.assertIn('covariance',b['cat_observables_path'])
            for p,content in before.items():self.assertEqual(Path(p).read_bytes(),content)
            selection=dict(model_tag='v1',train_L=8,training_delta_t=None,inference_delta_t=.1)
            picked=load_batch_results(root,2,4,1,**selection)
            self.assertEqual(picked['batch_id'],b['batch_id'])
            for source,key in [('MC','mc'),('CatFlow','cat')]:
                frame,path=load_observable_csv(root,source,4,1,2,**selection)
                self.assertEqual(str(path),b[key+'_observables_path'])
            m=load_moments(root,2,[4],[1],ks=(2,),**selection)
            self.assertEqual(set(m.input_path),{b['mc_observables_path'],b['cat_observables_path']})
            # Incomplete newest batch must not become the selected JSD/observable source.
            Path(b['jsd_path']).unlink()
            picked=load_batch_results(root,2,4,1,**selection)
            self.assertEqual(picked['batch_id'],a['batch_id'])
            self.assertIsNone(load_batch_results(root,3,4,1,**selection))

    def test_invalid_settings_before_generation(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(ValueError):self.batch(root,run_mc=False)
            with self.assertRaises(ValueError):self.batch(root,save_distributions=False)
            targets={**self.targets,'Tc':1.2}
            with self.assertRaises(ValueError):
                run_potts_batch(None,self.grid,L=4,q=2,save_dir=root,metadata=self.meta,
                                 diagnostic_temperatures=targets)
            self.assertEqual(list(Path(root).iterdir()),[])

    def test_old_three_point_mode_still_available(self):
        with tempfile.TemporaryDirectory() as root:
            r=self.batch(root,save_jsd_curve=False,save_chi_peak_diagnostic=False)
            self.assertEqual(r['jsd_path'],'')
            self.assertEqual(r['cat_diagnostic_temperatures_path'],'')
            self.assertEqual(len(list(Path(root).rglob('*.npz'))),6)

    def test_truncated_latest_curve_falls_back_to_complete_batch(self):
        with tempfile.TemporaryDirectory() as root:
            a=self.batch(root);b=self.batch(root)
            path=Path(b['mc_observables_path'])
            pd.read_csv(path).iloc[:-1].to_csv(path,index=False)
            selection=dict(model_tag='v1',train_L=8,training_delta_t=None,inference_delta_t=.1)
            selected=load_batch_results(root,2,4,1,**selection)
            self.assertEqual(selected['batch_id'],a['batch_id'])
            frame,path=load_observable_csv(root,'MC',4,1,2,**selection)
            self.assertTrue(frame.batch_id.eq(a['batch_id']).all())

    def test_diagnostic_manifest_rejects_other_batch_and_source(self):
        with tempfile.TemporaryDirectory() as root:
            r=self.batch(root)
            path=Path(r['mc_diagnostic_temperatures_path'])
            frame=pd.read_csv(path);frame['source']='CatFlow';frame.to_csv(path,index=False)
            with self.assertRaises(ValueError):read_diagnostic_manifest(r,'MC')
            jsd=Path(r['jsd_path']);frame=pd.read_csv(jsd);frame['q']=3;frame.to_csv(jsd,index=False)
            with self.assertRaises(ValueError):read_batch_jsd(r)

if __name__=='__main__':unittest.main()
