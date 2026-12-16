import ast
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from Ising_model.critical_observables import (
    TC, CriticalRunWriter, collect_critical_samples, summarize_modes,
    xi_from_structure,
)
from Ising_model.fixed_l_exponents import load_fixed_l, prepare_curves, second_moment_xi
from Ising_model.lattice_field_mcmc.matter_fields.nearest_neighbor_coupling.spin_distribution_stats import SpinDistributionStats


ROOT = Path(__file__).resolve().parents[1]


class CriticalObservableTests(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(41)
        # Nonuniform ensemble site means exercise the connected subtraction.
        self.spins = 2*torch.randint(0, 2, (48, 8, 8), generator=generator)-1
        self.spins[:12] = 1
        self.spins[:24, 0, 0] = 1

    def test_fourier_samples_match_full_fft_and_signed_chi(self):
        samples = collect_critical_samples(self.spins, batch_size=7)
        fft = np.fft.fft2(self.spins.numpy())
        np.testing.assert_allclose(samples['fourier_modes'],
            np.column_stack([fft[:, 0, 0], fft[:, 1, 0], fft[:, 0, 1]]), atol=1e-12)
        obs = summarize_modes(samples['fourier_modes'], 8, 2.4)
        m = self.spins.numpy().mean(axis=(1, 2))
        self.assertAlmostEqual(obs['chi_signed'], 64*m.var()/2.4, places=12)
        stats = SpinDistributionStats('ising', L=8)
        stats.update(self.spins)
        C = stats.result(2.4)['C_2d']
        spectrum = np.fft.fft2(C).real
        self.assertAlmostEqual(obs['S0_connected'], spectrum[0, 0], places=6)
        self.assertAlmostEqual(obs['Skmin_connected'], (spectrum[1, 0]+spectrum[0, 1])/2, places=6)
        self.assertAlmostEqual(obs['xi_second_moment'], second_moment_xi(C), places=6)

    def test_chain_major_indices_and_invalid_lengths(self):
        samples = collect_critical_samples(self.spins, n_chains=3, decorrelate=7)
        np.testing.assert_array_equal(samples['chain_id'], np.repeat(np.arange(3), 16))
        np.testing.assert_array_equal(samples['sample_in_chain'], np.tile(np.arange(16), 3))
        np.testing.assert_array_equal(samples['sweep_index'], np.tile(np.arange(1, 17)*7, 3))
        with self.assertRaises(ValueError):
            collect_critical_samples(self.spins, n_chains=5, decorrelate=1)
        invalid = summarize_modes(collect_critical_samples(torch.ones((4, 8, 8)))['fourier_modes'], 8, 2.)
        self.assertTrue(np.isnan(invalid['xi_second_moment']))
        self.assertEqual(invalid['xi_status'], 'nonpositive_Skmin')
        self.assertTrue(np.isnan(xi_from_structure(1, 2, 8)))

    def create_execution(self, root, versions=(1, 2, 3), temperatures=(2.4, TC, 2.5)):
        for source in ('MC', 'CatFlow'):
            for version in versions:
                metadata = dict(L0=8, model_tag='test_model', run_tag=f'test_{version}',
                    seed=40+version, training_delta_T=.05, inference_delta_T=.01,
                    checkpoint_filename='test_model.pth', training_ensemble_size=48)
                writer = CriticalRunWriter(root, L=8, version=version,
                    source=source, temperatures=temperatures, metadata=metadata,
                    n_chains=3 if source == 'MC' else None,
                    decorrelate=7 if source == 'MC' else None)
                rows = []
                for T in temperatures:
                    fields = writer.add(self.spins.roll(version, 0), T)
                    rows.append(dict(Temperature=float(np.float32(T)), Magnetization=.1,
                        Capacity=.2, Susceptibility=.3, **fields))
                writer.finish(pd.DataFrame(rows), 'old.csv')

    def load(self, root):
        return load_fixed_l(root, L=8, train_L=8, versions=(1, 2, 3), model_tag='test_model',
            training_delta_T=.05, inference_delta_T=.01)

    def test_round_trip_paired_execution_and_bootstrap(self):
        with tempfile.TemporaryDirectory() as root:
            self.create_execution(root)
            raw, inventory = self.load(root)
            self.assertEqual(len(inventory), 18)
            self.assertEqual(len(raw), 36)
            curves, coverage = prepare_curves(raw, 8, n_boot=100)
            self.assertEqual(len(curves['gamma']['MC']['x']), 3)
            self.assertEqual(len(curves['eta']['MC']['x']), 5)
            np.testing.assert_allclose(curves['nu']['MC']['y'], curves['nu']['MC']['boot'][0])
            self.assertNotIn('execution_id', inventory)
            # No legacy CSV was required; beta/Cv were recomputed from same-version E/M.
            self.assertFalse(np.allclose(raw.mabs, .1))

    def test_missing_pair_tampering_and_identity_never_fall_back(self):
        with tempfile.TemporaryDirectory() as root:
            self.create_execution(root)
            directory = Path(root)/'analysis/critical_samples/L8_v1/MC'
            manifest = directory/'manifest.json'
            original = manifest.read_text()
            record = json.loads(original)
            record['model_tag'] = 'wrong_checkpoint'
            manifest.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, 'model_tag'):
                self.load(root)
            manifest.write_text(original)
            sample = directory/record['samples'][0]['path']
            with sample.open('ab') as f:
                f.write(b'tampered')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                self.load(root)
            manifest.unlink()
            with self.assertRaises(FileNotFoundError):
                self.load(root)

    def test_incomplete_writer_does_not_commit_manifest(self):
        with tempfile.TemporaryDirectory() as root:
            writer = CriticalRunWriter(root, L=8, version=1,
                source='CatFlow', temperatures=[2.4, 2.5], metadata={})
            fields = writer.add(self.spins, 2.4)
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                writer.finish(pd.DataFrame([dict(Temperature=2.4, **fields)]), 'old.csv')
            self.assertFalse((writer.directory/'manifest.json').exists())
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                writer.add(self.spins, 2.4)

    def test_rerun_replaces_version_and_rejects_partial_replacement(self):
        with tempfile.TemporaryDirectory() as root:
            self.create_execution(root)
            directory = Path(root)/'analysis/critical_samples/L8_v1/MC'
            old_samples = set(directory.glob('T*.npz'))
            other = Path(root)/'analysis/critical_samples/L8_v2/MC/manifest.json'
            other_bytes = other.read_bytes()
            metadata = json.loads((directory/'manifest.json').read_text())
            metadata = {k: metadata[k] for k in ('L0', 'model_tag', 'run_tag', 'seed',
                'training_delta_T', 'inference_delta_T', 'checkpoint_filename', 'training_ensemble_size')}
            writer = CriticalRunWriter(root, L=8, version=1, source='MC',
                temperatures=[2.6], metadata=metadata, n_chains=3, decorrelate=7)
            self.assertFalse((directory/'manifest.json').exists())
            self.assertTrue(all(not p.exists() for p in old_samples))
            with self.assertRaises(FileNotFoundError):
                self.load(root)
            fields = writer.add(-self.spins, 2.6)
            writer.finish(pd.DataFrame([dict(Temperature=2.6, **fields)]), 'replaced.csv')
            self.assertEqual(len(list(directory.glob('T*.npz'))), 1)
            self.assertEqual(other.read_bytes(), other_bytes)
            with self.assertRaisesRegex(ValueError, 'same temperature grid'):
                self.load(root)
            self.create_execution(root)
            raw, inventory = self.load(root)
            self.assertEqual(len(inventory), 18)
            self.assertEqual(len(raw), 36)

    def test_different_source_grids_are_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            self.create_execution(root)
            directory = Path(root)/'analysis/critical_samples/L8_v1/MC'
            manifest_path = directory/'manifest.json'
            manifest = json.loads(manifest_path.read_text())
            manifest['temperatures'] = manifest['temperatures'][:-1]
            manifest['samples'] = manifest['samples'][:-1]
            summary = directory/'observables.csv'
            pd.read_csv(summary).iloc[:-1].to_csv(summary, index=False)
            manifest['summary_sha256'] = hashlib.sha256(summary.read_bytes()).hexdigest()
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'same temperature grid'):
                self.load(root)

    def test_notebook_catflow_and_mc_functions_with_tiny_stubs(self):
        """Execute the actual notebook functions, no model load or MC simulation."""
        notebook = json.loads((ROOT/'inference/ising_inference.ipynb').read_text())
        tree = ast.parse(''.join(notebook['cells'][5]['source']))
        selected = ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef)
            and node.name in ('make_critical_writer', 'run_catflow_once', 'run_mc_once')], type_ignores=[])
        from Ising_model.lattice_field_mcmc import IsingModel2D
        from Ising_model.lattice_field_mcmc.matter_fields.nearest_neighbor_coupling.spin_distribution_stats import compute_ising_d2
        from Ising_model.data_naming import observable_filename_for_run

        spins = self.spins.float()
        class TinySampler(IsingModel2D):
            def __init__(self, L, T, n_chains, device):
                torch.nn.Module.__init__(self)
                self.L, self.T, self.J, self.device = L, T, 1., device
            def forward(self, **kwargs):
                return spins[None].repeat(len(self.T), 1, 1, 1)

        class TinyGenerator:
            def generate_chunks(self):
                yield spins[None].repeat(2, 1, 1, 1), torch.tensor([[2.4], [2.5]])

        with tempfile.TemporaryDirectory() as root:
            def save_csv(frame, path, source):
                Path(path).parent.mkdir(parents=True, exist_ok=True)
                frame.to_csv(path, index=False)
                return path
            env = dict(np=np, pd=pd, torch=torch, Path=Path, os=__import__('os'),
                time=__import__('time'), CriticalRunWriter=CriticalRunWriter,
                IsingModel2D=TinySampler, generate_with_torchdiffeq=lambda **kwargs:TinyGenerator(),
                compute_ising_d2=compute_ising_d2, observable_filename_for_run=observable_filename_for_run,
                save_observables_with_d2=save_csv, update_chi_peak=lambda *args:None,
                save_chi_peak_results=lambda *args:'', cleanup=lambda:None,
                diagnostic_phase=lambda *args:None, diagnostic_temperatures={}, tqdm=lambda a, **kw:a,
                temperature_values=[2.4, 2.5], device='cpu', L_pre=8, L_load=8, n_chains=3,
                ensemble_number_catflow=48, num_generation_steps=2, factor_therm=1,
                factor_decorrelate=1, training_delta_T=.05, precision=.01, version_idx=1,
                seed=41, training_ensemble_size=48, model_tag='Ising_L8_ens48_dT0.05',
                version_data='Ising_L8_ens48_dT0.05_dTtrain0.05_dTeval0.01_different_1_TrainL8', save_dir=root,
                save_jsd_curve=False, save_critical_samples=True)
            exec(compile(selected, 'notebook functions', 'exec'), env)
            for source, function in [('CatFlow', 'run_catflow_once'), ('MC', 'run_mc_once')]:
                args = (None, env['version_data']) if source == 'CatFlow' else (env['version_data'],)
                frame = env[function](*args)
                self.assertEqual(len(frame), 2)
                self.assertIn('chi_signed', frame)
                self.assertIn('xi_second_moment', frame)
                self.assertIn('Susceptibility', frame)
                self.assertTrue(Path(frame.attrs['critical_manifest']).is_file())
            # Turning off the feature preserves the legacy observable interface.
            env['save_critical_samples'] = False
            for function in ('run_catflow_once', 'run_mc_once'):
                args = (None, env['version_data']) if function == 'run_catflow_once' else (env['version_data'],)
                frame = env[function](*args)
                self.assertNotIn('chi_signed', frame)
                self.assertEqual(frame.attrs['critical_manifest'], '')
            for index in (9,):
                source = ''.join(notebook['cells'][index]['source'])
                self.assertNotIn('critical_execution_id', source)
                self.assertNotIn('Skip version=', source)
                self.assertIn("'cat_critical_manifest': cat_critical_manifest", source)


if __name__ == '__main__':
    unittest.main()
