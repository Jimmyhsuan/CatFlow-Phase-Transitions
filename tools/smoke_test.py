"""Run all five notebooks with tiny CPU settings in a disposable project copy."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from package import ROOT, NOTEBOOKS, paths, source_only

# Run each notebook with its own interpreter, as in a fresh Jupyter kernel.
RUN = """
import json,sys,torch
from IPython.display import display
torch.set_num_threads(1)
with open(sys.argv[1], encoding='utf-8') as book:
    cells=json.load(book)['cells']
for index,cell in enumerate(cells):
    if cell['cell_type']=='code':
        exec(compile(''.join(cell['source']),f'{sys.argv[1]} cell {index}','exec'),globals())
"""


def configure(directory):
    for rel in paths():
        path = directory/rel
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(source_only(rel))
    for rel in NOTEBOOKS:
        if rel.startswith('plotting/'):
            continue
        path = directory/rel
        notebook = json.loads(path.read_text(encoding='utf-8'))
        cell, = (c for c in notebook['cells'] if 'parameters' in c['metadata'].get('tags', []))
        options = {}
        options.update(n_chains=2,factor_therm=1,factor_decorrelate=1,training_checkpoint_revision=None)
        if 'ising' in rel:
            if rel.startswith('training'):
                options.update(T_start=1.5,T_end=3.0,precision=.5)
            else:
                options.update(T_start=1.5,T_end=3.0,precision=.25,training_delta_T=.5)
        else:
            options.update(q=2)
            if rel.startswith('training'):
                options.update(T_start=.8,T_end=1.4,precision=.025)
            else:
                options.update(J=1.,precision=.05,ensemble_number_mc=8,training_delta_T=.6/23)
        if rel.startswith('training'):
            options.update(L=8,ensemble_number=8,epochs=2,seed=42)
        else:
            options.update(L_list=[8],L_load=8,training_ensemble_size=8,version_indices=[1,2],
                           load_model_for_each_L=False,ensemble_number_catflow=8,num_generation_steps=2)
        # Override only the test copy, leaving the user's notebook untouched.
        cell['source'] = [''.join(cell['source']).rstrip() + '\n']
        cell['source'].extend(f'{k} = {v!r}\n' for k, v in options.items())
        path.write_text(json.dumps(notebook, indent=1) + '\n', encoding='utf-8')
    # The smoke test always covers both models, regardless of local plotting filters.
    (directory/'plotting/plotting_config.py').write_text(
        "MODELS=('ising','potts')\nMODEL_TAGS=VERSIONS=FIT_SIZES=()\n"
        "RUN_FIXED_L=RUN_DM=True\nISING_BOOTSTRAPS=500\n",encoding='utf-8')


def verify(directory):
    configure(directory)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', MPLBACKEND='Agg',
               OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1',PYTHONPATH='',MPLCONFIGDIR=str(directory/'.mpl'))
    for name in NOTEBOOKS:
        path = directory/name
        print('Running',name,flush=True)
        log = directory/(path.stem+'.log')
        with log.open('wb') as output:
            result = subprocess.run([sys.executable,'-c',RUN,str(path)],cwd=path.parent,
                                    env=env,stdout=output,stderr=subprocess.STDOUT)
        if result.returncode:
            print(log.read_text(encoding='utf-8',errors='replace')[-3500:],file=sys.stderr)
            raise RuntimeError(f'{name} failed')
    import pandas as pd
    plots = directory/'plotting'
    tables = list((plots/'tables').glob('*/paired_errors.csv'))
    if len(tables)!=1:
        raise AssertionError('Expected a single analysis run')
    frame = pd.read_csv(tables[0])
    if frame.groupby('model').size().to_dict()!={'Ising':2,'Potts_q2':2} or frame.MSE.isna().any():
        raise AssertionError('Missing paired Ising or Potts curves')
    pdfs = list((plots/'figures').glob('*/*.pdf'))
    if len(pdfs)<7 or any(not p.read_bytes().startswith(b'%PDF') for p in pdfs):
        raise AssertionError('Missing or invalid preview figures')
    print(f'OK · {len(frame)} pairs, {len(pdfs)} PDFs, {len(list(tables[0].parent.glob("*.csv")))} CSV files')
    print('Pipeline test only. These estimates have no physical interpretation.')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--keep',action='store_true',help='Keep the independent test project under data/smoke_test')
    if parser.parse_args().keep:
        dest = ROOT/'data/smoke_test'
        dest.mkdir(parents=True,exist_ok=False)
        print('Test directory', dest)
        verify(dest)
    else:
        with TemporaryDirectory(prefix='catflow-') as tmp:
            verify(Path(tmp))
