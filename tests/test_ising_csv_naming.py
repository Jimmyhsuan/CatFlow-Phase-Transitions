"""Descriptive names, and new read compatibility."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from Ising_model.analysis_functions import load_observable_csv
from Ising_model.data_naming import (
    observable_filename, observable_filename_for_run, training_filename,
    resolve_csv_path, select_csv_dataset,
)



class TestCsvNaming(unittest.TestCase):
    def test_filename_contains_each_requested_field_once(self):
        expected = 'Ising_CatFlow_L16_TrainL32_dTtrain0.05_ens6450_dTeval0.01_v21.csv'
        self.assertEqual(observable_filename('CatFlow',16,32,.05,6450,.01,21),expected)
        self.assertEqual(observable_filename_for_run('CatFlow',16,
            'Ising_L32_ens6450_dT0.05_dTtrain0.05_dTeval0.01_different_21_TrainL32'),expected)
        # New generation uses the configured count even if a legacy tag has no
        # auditable historical count; historical migration must still reject it.
        self.assertIn('_ens3200_', observable_filename_for_run('MC',16,
            'T0.05_2_dTtrain0.1_dTeval0.01_different_21_TrainL16',3200))
        with self.assertRaises(ValueError):
            observable_filename_for_run('MC',16,
                'Ising_L32_ens6450_dT0.05_dTtrain0.05_dTeval0.01_different_21_TrainL32',3200)
        self.assertEqual(training_filename(32,.05,6450),
                         'Ising_Train_MC_TrainL32_dTtrain0.05_ens6450.csv')
        for args in [('Other',16,32,.05,6450,.01,21),('MC',16,32,.05,0,.01,21),
                     ('MC',16,32,.05,6450,0,21),('MC',16,32,.05,6450,.01,'../21')]:
            with self.assertRaises(ValueError): observable_filename(*args)

    def test_read_new_filename_and_preserve_metadata_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);obs=root/'observables';obs.mkdir()
            tag='Ising_L32_ens6450_dT0.05'
            run=f'{tag}_dTtrain0.05_dTeval0.01_different_21_TrainL32'
            path=obs/observable_filename('MC',16,32,.05,6450,.01,21)
            frame=pd.DataFrame(dict(Temperature=[2.,2.1],D2=[1.,2.],source='MC',
                                   L=16,L0=32,model_tag=tag,run_tag=run))
            frame.to_csv(path,index=False)
            loaded,actual=load_observable_csv(root,'MC',16,21,tag,None,32,.05,.01)
            self.assertEqual(actual,path)
            self.assertEqual(loaded.D2.tolist(),[1.,2.])
            frame.assign(L0=64).to_csv(path,index=False)
            with self.assertRaisesRegex(ValueError,'Incompatible L0'):
                load_observable_csv(root,'MC',16,21,tag,None,32,.05,.01)

