"""Optional Ising diagnostics, from the paired distributions saved at inference."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

from .runs import SOURCES,checked


def distributions(g):
    """Return distribution and correlation error rows and spatial profiles for the paired runs
    in g.
    """
    rows, profiles = [], []
    folder = g.directory/'distributions'
    for L in g.sizes:
        for v in g.versions(L):
            by_source = {}
            for source, prefix in zip(SOURCES, ('MC','Cat')):
                obs = g.frames[L,v,source].iloc[0]
                archive = {}
                for path in sorted(folder.glob(f'Ising_{prefix}_L{L}_{obs.run_tag}_T*.npz')):
                    with np.load(checked(path, g.directory),allow_pickle=False) as z:
                        identity = dict(L=L,L0=g.L0,model_tag=g.tag,source=prefix,
                                        seed=obs.seed,run_tag=obs.run_tag,n_samples=obs.n_samples,
                                        connected_convention='site_mean')
                        if any(z[key].item()!=val for key,val in identity.items()):
                            raise ValueError(f'Incompatible archive {path}')
                        t = float(z['temperature'])
                        if t in archive or not np.isclose(t,g.grid(L),atol=1e-6,rtol=0).any():
                            raise ValueError(f'Unexpected temperature in {path}')
                        m = z['magnetization_total'].astype(float).ravel()/L**2
                        C = z['C_2d'].astype(float)
                        if (C.shape!=(L,L) or len(m)!=obs.n_samples or not np.all(np.abs(m)<=1)
                                or not np.isclose(C.sum(), L**2*m.var(),rtol=1e-5,atol=1e-6)):
                            raise ValueError(f'Invalid connected-correlation sum or magnetization in {path}')
                        archive[t] = (np.histogram(m,bins=60,range=(-1,1))[0],C)
                        if abs(t-g.tc)<1e-6:
                            profiles.extend(dict(L=L,version=v,source=source,T=t,r_over_L=r/L,
                                                 scaled_C=L**.25*c) for r,c in zip(z['r'],z['C_axis']))
                by_source[source] = archive
            a,b = by_source.values()
            if a.keys()!=b.keys():
                raise ValueError(f'Unpaired diagnostic archives in {folder}')
            for t in a:
                counts,mc = a[t]
                other,cf = b[t]
                delta = cf-mc
                norm = mc.sum()
                rows.append(dict(L=L,version=v,T=t,L_over_L0=L/g.L0,
                                 JSD_bits=jensenshannon(counts,other,base=2)**2,
                                 R_m=delta.sum()/norm if norm>1e-12 else np.nan,
                                 R_abs=np.abs(delta).sum()/norm if norm>1e-12 else np.nan))
    return pd.DataFrame(rows),pd.DataFrame(profiles)
