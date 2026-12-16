import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/Potts_model'))
from Potts_model.analysis_functions import energy_per_spin, energy_statistics, block_bootstrap_energy

class EnergyFSSTest(unittest.TestCase):
    def test_constant(self):
        s=energy_statistics(np.full(20,-2.),16,1.)
        self.assertEqual(s['delta'],0.)
        self.assertEqual(s['C'],0.)

    def test_two_phase(self):
        s=energy_statistics([-1.7,-.9]*20,16,1.)
        self.assertAlmostEqual(s['delta'],.8)
        self.assertAlmostEqual(s['delta'],2/16*np.sqrt(s['C']))

    def test_bonds_and_normalization(self):
        self.assertTrue(np.all(energy_per_spin(np.zeros((3,4,4),int))==-2))
        x=np.indices((4,4)).sum(axis=0)%2
        self.assertEqual(float(energy_per_spin(x[None])[0]),0)
        self.assertTrue(np.all(energy_per_spin(np.zeros((2,4,4)),J=2)==-4))

    def test_block_constant_and_validation(self):
        d=block_bootstrap_energy(np.full((2,20),-2.),4,1.,5,n_boot=20)
        self.assertTrue((d.delta==0).all())
        with self.assertRaises(ValueError):
            block_bootstrap_energy(np.zeros(20),4,1.,2)

if __name__=='__main__': unittest.main()
