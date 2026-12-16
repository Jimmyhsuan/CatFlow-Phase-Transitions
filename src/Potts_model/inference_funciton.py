import torch
import torch.nn as nn
from torchdiffeq import odeint
from tqdm.auto import tqdm
import gc
import math
try:
    from .data_naming import scan_filename
except ImportError:
    from data_naming import scan_filename
try:
    from .checkpoint_naming import resolve_recorded_checkpoint
except ImportError:
    from checkpoint_naming import resolve_recorded_checkpoint
try:
    from .catflow_potts_function import timestep_scheduler
except ImportError:
    from catflow_potts_function import timestep_scheduler

class ODEFunc(nn.Module):
    """Map a Potts state and flow time to a conditional velocity using the trained model.

    Args:
        model: Conditional neural network returning q-channel Potts logits.
        cond (torch.Tensor): Temperature condition for each generated sample.
        device: Computation device.
        eps (float): Small stabilizer in the denominator near ``t = 1``.
    """

    def __init__(self, model, cond, device, eps=5e-3):
        """Store the model, conditioning tensor cond, device and denominator offset eps."""
        super().__init__()
        self.model = model
        self.cond = cond
        self.device = device
        self.eps = eps
    
    def forward(self, t, state):
        """Return the Potts velocity tensor for state at flow time t."""
        model_input = state.float().permute(0, 3, 1, 2)
        time_input = t.expand(state.shape[0]).to(self.device) 
        model_output = self.model(model_input, time_input, [self.cond.view(-1), ]).permute(0, 2, 3, 1)
        model_output_softmax = torch.softmax(model_output, dim=-1, dtype=torch.float32)
        velocity = (model_output_softmax - state)/(1. - t + self.eps)
        return velocity

class generate_with_torchdiffeq:
    """Generate chunks of Potts configurations and labels for the supplied model and
    temperatures.

    The generator splits the requested temperature grid into chunks to bound
    peak memory usage. For each temperature, it produces ``ensemble_size``
    lattice configurations and returns the corresponding temperature labels.

    Args:
        model: Trained conditional CatFlow model.
        temperature_list: Iterable of target temperatures.
        ensemble_size (int): Number of configurations generated per
            temperature.
        num_steps (int): Number of fixed integration steps on [0, 1].
        temp_chunk_size (int): Number of temperatures processed per chunk.
        lattice_w (int): Lattice width.
        lattice_h (int): Lattice height.
        device: Computation device.
        q (int): Number of Potts states.
        eps (float): Stabilizer used in the ODE velocity.
    """
    def __init__(self, model, temperature_list, ensemble_size, num_steps, 
                 temp_chunk_size, lattice_w, lattice_h, device, q, eps, verbose=True,
                 solver='heun3'):
        """Configure the q-state sampler with the model, temperature grid, lattice and solver
        settings.
        """
        self.model = model
        self.temperature_list = temperature_list
        self.ensemble_size = ensemble_size
        self.num_steps = num_steps
        self.temp_chunk_size = temp_chunk_size
        self.lattice_h = lattice_h
        self.lattice_w = lattice_w
        self.device = device
        self.q = q
        self.eps = eps
        self.verbose = verbose
        if isinstance(num_steps, bool) or int(num_steps) != num_steps or num_steps <= 0:
            raise ValueError('num_steps must be a positive integer')
        if solver not in {'euler', 'midpoint', 'heun2', 'heun3', 'rk4'}:
            raise ValueError('Unsupported ODE solver')
        self.solver = solver

    def generate_chunks(self):
        """Yields generated samples one temperature chunk at a time.

        Yields:
            tuple[torch.Tensor, torch.Tensor]: Potts-state configurations with
            shape ``[num_temperatures_in_chunk, ensemble_size, H, W]`` and
            matching temperature labels with shape
            ``[num_temperatures_in_chunk, ensemble_size]``.
        """
        self.model.to(self.device)
        self.model.eval()

        num_temps = len(self.temperature_list)
        temp_chunks = [self.temperature_list[i:i + self.temp_chunk_size] 
                       for i in range(0, num_temps, self.temp_chunk_size)]

        if self.verbose:
            print("Starting OPTIMIZED chunked generation with torchdiffeq - Generator mode.")
            print(f"Total chunks: {len(temp_chunks)}, Temp chunk size: {self.temp_chunk_size}")
        
        # Match Ising: num_steps counts actual integration steps, not output points.
        t_span = torch.tensor([0.0, 1.0], device=self.device)

        chunks = tqdm(temp_chunks, desc="Processing chunks") if self.verbose else temp_chunks
        for temp_chunk in chunks:
            chunk_num_temps = len(temp_chunk)
            chunk_batch_size = chunk_num_temps * self.ensemble_size
            
            target_temps_tensor = torch.tensor(temp_chunk, dtype=torch.float32, device=self.device)
            conditional_input_tensor = torch.repeat_interleave(target_temps_tensor, self.ensemble_size)

            initial_simplex_state = torch.randn(chunk_batch_size, self.lattice_h, self.lattice_w, self.q, device=self.device)

            ode_func = ODEFunc(model=self.model, 
                               cond=conditional_input_tensor, 
                               device=self.device,
                               eps=self.eps,
                               )

            with torch.no_grad():
                solution = odeint(
                    ode_func,
                    initial_simplex_state,
                    t_span,
                    method=self.solver,
                    options={'step_size': 1.0 / self.num_steps},
                )
                final_simplex_state = solution[-1]

            final_spins_flat1 = torch.argmax(final_simplex_state, dim=-1)

            data_chunk1 = final_spins_flat1.view(chunk_num_temps, self.ensemble_size, self.lattice_h, self.lattice_w)
            labels_chunk = conditional_input_tensor.view(chunk_num_temps, self.ensemble_size)

            yield data_chunk1.cpu(), labels_chunk.cpu()

            del data_chunk1, labels_chunk, conditional_input_tensor, initial_simplex_state, solution, final_simplex_state
            import gc
            gc.collect(generation=1)
            torch.cuda.empty_cache()

        if self.verbose:
            print("\n--- Chunked generation finished ---")


def build_potts_model(q, device='cpu'):
    """Return a q-channel Potts U-Net on device."""
    try:
        from .ML_model.Flow_model import FlowUNet
    except ImportError:
        from ML_model.Flow_model import FlowUNet
    return FlowUNet(in_channels=q, out_channels=q, model_channels=32,
                    downsample_out_ch_mult=(1,1,2), start_attn_level=2,
                    num_blocks=1, dropout=.2, num_heads=4, num_conditions=1,
                    emb_dim=32, padding_mode='circular').to(device)


def load_potts_model(path, q, device='cpu', expected_metadata=None):
    """Load the q-state checkpoint at path, check expected_metadata and return the model in
    evaluation mode.
    """
    from pathlib import Path
    path = resolve_recorded_checkpoint(path)
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    model=build_potts_model(q,device)
    checkpoint=torch.load(path,map_location=device,weights_only=False)
    metadata=checkpoint.get('metadata',{})
    for key,value in (expected_metadata or {}).items():
        if key == 'training_delta_T' and metadata.get(key) is not None and value is not None:
            if not math.isclose(float(metadata[key]), float(value), rel_tol=1e-8, abs_tol=1e-12):
                raise ValueError(f'Checkpoint {key} mismatch: {metadata[key]} != {value}')
            continue
        if key in metadata and metadata[key] != value:
            raise ValueError(f'Checkpoint {key} mismatch: {metadata[key]} != {value}')
    state=checkpoint.get('model_state_dict',checkpoint)
    model.load_state_dict({k.removeprefix('_orig_mod.'):v for k,v in state.items()})
    return model.eval()


def run_potts_scan(model, temperatures, *, L, q, source, save_dir, metadata,
                   diagnostic_temperatures, device='cpu', ensemble_size=1500,
                   num_steps=10, n_chains=30, factor_therm=50, factor_decorrelate=10,
                   batch_size=64, bins=80, save_distributions=True,
                   overwrite_existing=False, sample_provider=None, sample_callback=None,
                   save_chi_peak_diagnostic=False, progress=None, verbose=True,
                   temperature_batch_size=1, solver='heun3', save_critical_samples=False):
    """Run a Potts temperature scan for source at L and q and return the observables table and
    output path.

    Compute a full curve, with optional compact samples at every temperature.

    sample_provider(T) is an optional sampler hook for reproducible small tests.
    MC chain metadata describes the procedure; it does not establish independence.
    temperature_batch_size runs independent temperatures in parallel; it does
    not change the ensemble size or the MC sweeps/thinning per temperature.
    """
    import numpy as np
    import pandas as pd
    from pathlib import Path
    try:
        from .analysis_functions import observable_row, save_potts_distribution, save_observables_with_d2
        from .lattice_field_mcmc import PottsModel2D
    except ImportError:
        from analysis_functions import observable_row, save_potts_distribution, save_observables_with_d2
        from lattice_field_mcmc import PottsModel2D
    if source not in ('MC','CatFlow') or ensemble_size <= 0 or n_chains <= 0:
        raise ValueError('Require MC/CatFlow and positive ensemble size/chain count')
    if isinstance(num_steps,bool) or int(num_steps)!=num_steps or num_steps<=0:
        raise ValueError('num_steps must be a positive integer')
    if solver not in {'euler','midpoint','heun2','heun3','rk4'}:
        raise ValueError('Unsupported ODE solver')
    if (isinstance(temperature_batch_size,(bool,np.bool_))
            or not isinstance(temperature_batch_size,(int,np.integer)) or temperature_batch_size<=0):
        raise ValueError('temperature_batch_size must be a positive integer')
    if source=='MC' and sample_provider is None and (ensemble_size<n_chains or ensemble_size%n_chains):
        raise ValueError('MC ensemble_size must be a positive multiple of n_chains')
    grid=np.asarray(temperatures,dtype=float)
    if (grid.ndim!=1 or not len(grid) or not np.isfinite(grid).all() or (grid<=0).any()
            or len(np.unique(grid.round(6)))!=len(grid)):
        raise ValueError('Require unique positive finite temperatures')
    legacy_tc_label='Tc' in diagnostic_temperatures
    diagnostic_temperatures=dict(diagnostic_temperatures)
    if 'Tc' in diagnostic_temperatures:
        diagnostic_temperatures['Tc_exact']=diagnostic_temperatures.pop('Tc')
    if set(diagnostic_temperatures) != {'TL','Tc_exact','TH'}:
        raise ValueError('Require TL/Tc_exact/TH diagnostics')
    if save_chi_peak_diagnostic and not save_distributions:
        raise ValueError('Peak diagnostics require save_distributions=True')
    for T in diagnostic_temperatures.values():
        if not np.any(np.isclose(grid,T,rtol=0,atol=2e-7)):
            raise ValueError('Diagnostic temperature absent from scan grid')
    rows=[]
    metadata = dict(metadata, solver=solver, integration_grid='fixed_step_0_1',
                    step_size=1.0/num_steps)
    critical_writer = None
    if save_critical_samples:
        from Potts_model.critical_observables import CriticalRunWriter
        critical_writer = CriticalRunWriter(save_dir, L=L, q=q,
            version=int(metadata['version']), source=source, temperatures=grid,
            metadata={**metadata, 'n_therm': int(factor_therm*L**2) if source=='MC' else -1,
                      'num_generation_steps': num_steps if source=='CatFlow' else -1},
            n_chains=n_chains if source=='MC' else None,
            decorrelate=max(1,int(factor_decorrelate*L)) if source=='MC' else None)
    peak=None; diagnostic_paths={}
    diagnostic_dir=None
    if save_chi_peak_diagnostic:
        try:
            from .analysis_functions import unique_output
        except ImportError:
            from analysis_functions import unique_output
        diagnostic_root=Path(save_dir)/'analysis'/'diagnostics'/'chi_peak'
        stem=f'Potts_{source}_L{L}_{metadata["run_tag"]}_q{q}'
        if metadata.get('output_format') == 'ising' and overwrite_existing:
            import shutil
            diagnostic_dir=diagnostic_root/stem
            if diagnostic_dir.exists():
                shutil.rmtree(diagnostic_dir)
        else:
            diagnostic_dir=unique_output(diagnostic_root,stem,suffix='')
        diagnostic_dir.mkdir(parents=True)
    def temperature_samples():
        """Yield each requested temperature and its spins from the configured provider or
        sampler.
        """
        for start in range(0,len(grid),temperature_batch_size):
            batch_grid=grid[start:start+temperature_batch_size]
            if progress is not None:
                progress.set_postfix(source=source,T=f'{batch_grid[0]:.6g}–{batch_grid[-1]:.6g}')
            if sample_provider is not None:
                for temperature in batch_grid:
                    yield float(temperature),sample_provider(float(temperature))
                continue
            if source=='CatFlow':
                generator=generate_with_torchdiffeq(model,batch_grid.tolist(),ensemble_size,num_steps,
                    temperature_batch_size,L,L,device,q,5e-3,verbose=verbose,solver=solver)
                # This window fits one chunk; consume it fully so cleanup runs.
                chunks=list(generator.generate_chunks())
                sample_batch=chunks[0][0]
                del chunks,generator
            else:
                sampler=PottsModel2D(L=L,T=torch.tensor(batch_grid,device=device,dtype=torch.float32),
                    q=q,n_chains=n_chains,J=float(metadata.get('J',1.)),
                    device=torch.device(device),use_amp=False,pt_enabled=False,verbose=verbose)
                decorrelate=max(1,int(factor_decorrelate*L))
                sample_batch=sampler(n_sweeps=(ensemble_size//n_chains)*decorrelate,
                    n_therm=int(factor_therm*L**2),decorrelate=decorrelate)
                del sampler
            if tuple(sample_batch.shape)!=(len(batch_grid),ensemble_size,L,L):
                raise ValueError('Sampler temperature-batch shape mismatch')
            for temperature,spins in zip(batch_grid,sample_batch):
                yield float(temperature),spins
            del sample_batch

    for temperature,spins in temperature_samples():
        if progress is not None:
            progress.set_postfix(source=source,T=f'{temperature:.6g}')
        if tuple(spins.shape[1:]) != (L,L):
            raise ValueError('Sampler lattice shape mismatch')
        J=float(metadata.get('J',1.))
        row=observable_row(spins,float(temperature),q,source=source,metadata=metadata,J=J,batch_size=batch_size)
        # Both physical samplers condition on the same float32 representation.
        row['Temperature_conditioning']=float(np.float32(temperature))
        row.update(n_chains=n_chains if source=='MC' else np.nan,
                   decorrelate=max(1,int(factor_decorrelate*L)) if source=='MC' else np.nan,
                   n_therm=int(factor_therm*L**2) if source=='MC' else np.nan,
                   temperature_batch_size=int(temperature_batch_size),
                   num_generation_steps=num_steps if source=='CatFlow' else np.nan)
        if critical_writer is not None:
            row.update(critical_writer.add(spins, float(temperature)))
        rows.append(row)
        if sample_callback is not None:
            sample_callback(float(temperature),spins,row)
        chi=row['Susceptibility']
        if save_chi_peak_diagnostic and np.isfinite(chi):
            if peak is None or chi>peak['chi']:
                peak=dict(chi=float(chi),temperature=float(temperature),spins=spins.detach().cpu().clone(),ties=1)
            elif chi==peak['chi']:
                peak['ties']+=1
        phase=next((key for key,T in diagnostic_temperatures.items()
                    if np.isclose(temperature,T,rtol=0,atol=2e-7)),None)
        if save_distributions and phase:
            archive_meta={**metadata,**diagnostic_temperatures,'phase':phase,
                          'D2_method':row['D2_method'],'n_chains':row['n_chains'],
                          'decorrelate':row['decorrelate'],'n_therm':row['n_therm'],
                          'temperature_batch_size':int(temperature_batch_size),
                          'num_generation_steps':row['num_generation_steps']}
            if legacy_tc_label and not save_chi_peak_diagnostic:
                archive_meta['Tc']=diagnostic_temperatures['Tc_exact']
                archive_meta['phase']='Tc' if phase=='Tc_exact' else phase
            archive_meta['phases']=[archive_meta['phase']]
            archive_dir = save_dir if metadata.get('output_format') == 'ising' else diagnostic_dir or save_dir
            archive=save_potts_distribution(spins,float(temperature),archive_dir,source,metadata['run_tag'],q,
                                    J,batch_size,bins,metadata=archive_meta,
                                    overwrite_existing=overwrite_existing if archive_dir==save_dir else False)
            diagnostic_paths[float(temperature)]=archive
        del spins
        if progress is not None:
            progress.update(1)
    frame=pd.DataFrame(rows)
    prefix='Cat' if source=='CatFlow' else 'MC'
    path=Path(save_dir)/'observables'/scan_filename(source,L,q,metadata)
    output=save_observables_with_d2(frame,path,overwrite_existing=overwrite_existing)
    if critical_writer is not None:
        frame.attrs['critical_manifest']=critical_writer.finish(frame, output)
    if save_chi_peak_diagnostic:
        boundary=peak is not None and peak['temperature'] in (float(grid.min()),float(grid.max()))
        ties=peak['ties'] if peak else 0
        status=('invalid_susceptibility' if peak is None else
                'boundary_tied' if boundary and ties>1 else 'boundary_peak' if boundary else
                'tied_maximum_first' if ties>1 else 'ok')
        if peak is not None:
            T=peak['temperature']
            # Resolve an already-saved diagnostic to the same sampled temperature.
            shared=next((t for t in diagnostic_paths if np.isclose(t,T,rtol=0,atol=2e-7)),None)
            if shared is None:
                peakmeta={**metadata,**diagnostic_temperatures,'phase':'Tchi_peak',
                          'phases':['Tchi_peak'],'peak_status':status,'chi_peak':peak['chi']}
                diagnostic_paths[T]=save_potts_distribution(
                    peak['spins'],T,diagnostic_dir,source,metadata['run_tag'],q,J,batch_size,bins,metadata=peakmeta)
            else:
                T=shared
                # Only this scan's new archive is annotated; historical files are untouched.
                with np.load(diagnostic_paths[T],allow_pickle=False) as archive:
                    arrays={k:archive[k] for k in archive.files}
                arrays['phases']=np.concatenate([np.atleast_1d(arrays['phases']),np.array(['Tchi_peak'])])
                arrays['peak_status']=status;arrays['chi_peak']=peak['chi']
                with Path(diagnostic_paths[T]).open('wb') as stream:np.savez_compressed(stream,**arrays)
            peak_path=str(diagnostic_paths[T].resolve())
        else:peak_path=''
        diagnostic_rows=[]
        for phase,target in diagnostic_temperatures.items():
            actual=next(t for t in diagnostic_paths if np.isclose(t,target,rtol=0,atol=2e-7))
            diagnostic_rows.append(dict(phase=phase,Temperature=actual,distribution_path=str(diagnostic_paths[actual].resolve())))
        diagnostic_rows.append(dict(phase='Tchi_peak',Temperature=peak['temperature'] if peak else np.nan,
                                    distribution_path=peak_path))
        table=pd.DataFrame(diagnostic_rows)
        for key,value in {**metadata,'source':source,'q':q,'L':L,'J':J,
                          'Tc_exact':diagnostic_temperatures['Tc_exact'],
                          'T_chi_peak':peak['temperature'] if peak else np.nan,
                          'chi_peak':peak['chi'] if peak else np.nan,'peak_status':status,
                          'peak_at_boundary':boundary,'n_peak_ties':ties,
                          'peak_method':'sampled_grid_maximum_first_tie',
                          'observables_path':str(output.resolve())}.items():table[key]=value
        manifest=diagnostic_dir/'diagnostic_temperatures.csv'
        table.to_csv(manifest,index=False,mode='x')
        frame.attrs['diagnostic_temperatures_path']=str(manifest.resolve())
        del peak
    import json
    frame.attrs['distribution_paths']=json.dumps([str(p.resolve()) for p in diagnostic_paths.values()])
    return frame,output


def _completed_potts_batch(save_dir, grid, *, L, q, metadata, targets, run_mc,
                           save_jsd_curve, save_chi_peak_diagnostic, scan_options,
                           ensemble_size_cat, ensemble_size_mc):
    """Check existing outputs against the requested grid and run settings and return a reusable
    record or None.

    Read-only resume check, including old complete manifests without batching fields.

    Execution batch sizes and statistics chunk sizes do not invalidate an
    existing ensemble. Sampling counts, seeds, grids and physics must match.
    """
    import json
    import re
    import zipfile
    import numpy as np
    import pandas as pd
    from pathlib import Path
    try:
        from .analysis_functions import load_batch_results,read_batch_jsd,read_diagnostic_manifest
    except ImportError:
        from analysis_functions import load_batch_results,read_batch_jsd,read_diagnostic_manifest

    root=Path(save_dir)
    match=re.search(r'_different_(.+)_TrainL',metadata['run_tag'])
    version=metadata.get('version',match.group(1) if match else None)
    if version is None:
        return None
    J=float(metadata.get('J',1.))
    source_specs=[('CatFlow','cat',ensemble_size_cat,int(metadata['seed']))]
    if run_mc:
        source_specs.append(('MC','mc',ensemble_size_mc,int(metadata.get('seed_mc',(int(metadata['seed'])+1)%(2**32)))))
    def column_matches(frame,key,value):
        """Return whether frame contains key and all its entries match value."""
        if key not in frame:
            return False
        if value is None:
            return bool((frame[key].isna()|frame[key].astype(str).eq('unknown')).all())
        if isinstance(value,(int,float,np.integer,np.floating)):
            return bool(np.isclose(pd.to_numeric(frame[key],errors='coerce'),value,rtol=0,atol=1e-10).all())
        return bool(frame[key].astype(str).eq(str(value)).all())
    def same_grid(frame):
        """Return whether the temperatures in frame match the requested scan grid."""
        return ('Temperature' in frame and len(frame)==len(grid)
                and np.allclose(frame.Temperature.to_numpy(float),grid,rtol=0,atol=2e-7))
    def archive_matches(path,T,source,count,record):
        """Return whether the archive at path matches T, source, sample count and the batch
        record.
        """
        with np.load(path,allow_pickle=False) as archive:
            expected={'batch_id':record['batch_id'],'q':q,'L':L,'J':J,'source':source,'n_samples':count}
            for key,value in expected.items():
                if key not in archive:
                    return False
                actual=archive[key].item()
                if isinstance(value,(int,float)):
                    if not np.isclose(actual,value,rtol=0,atol=1e-10):return False
                elif str(actual)!=str(value):return False
            if not np.isclose(float(archive['temperature']),T,rtol=0,atol=2e-7):return False
            for key in ['energy_per_spin','magnetization_per_spin']:
                if key not in archive or archive[key].shape!=(count,) or not np.isfinite(archive[key]).all():
                    return False
            bins=int(scan_options.get('bins',80))
            return all(key in archive and archive[key].shape==(bins,) for key in ['e_counts','m_counts'])

    paths=sorted(root.rglob(f'Potts_Batch_L{L}_{metadata["run_tag"]}_q{q}_*.csv'),
                 key=lambda p:p.name,reverse=True)
    for manifest in paths:
        try:
            record=load_batch_results(root,q,L,version,model_tag=metadata.get('model_tag','v1'),
                train_L=metadata['L0'],training_delta_t=metadata.get('training_delta_T'),
                inference_delta_t=metadata.get('inference_delta_T'),J=J,_file_index=[manifest])
            if record is None:continue
            checkpoint=metadata.get('checkpoint_path')
            if checkpoint:
                if resolve_recorded_checkpoint(str(record.get('checkpoint_path',''))).resolve()!=Path(checkpoint).resolve():continue
                old_hash=record.get('checkpoint_sha256')
                if old_hash is not None and pd.notna(old_hash):
                    if old_hash!=metadata.get('checkpoint_sha256'):continue
                elif not Path(checkpoint).is_file() or Path(checkpoint).stat().st_mtime>manifest.stat().st_mtime:
                    # Old manifests have no digest; require the same unchanged path.
                    continue
            valid=True
            for source,key,count,seed in source_specs:
                frame=pd.read_csv(record[key+'_observables_path'])
                expected=dict(batch_id=record['batch_id'],q=q,L=L,L0=metadata['L0'],J=J,
                    source=source,run_tag=metadata['run_tag'],model_tag=metadata.get('model_tag','v1'),
                    training_delta_T=metadata.get('training_delta_T'),
                    inference_delta_T=metadata.get('inference_delta_T'),seed=seed,n_samples=count)
                if source=='CatFlow':
                    expected['num_generation_steps']=scan_options.get('num_steps',10)
                    expected.update(solver=scan_options.get('solver','heun3'),
                                    integration_grid='fixed_step_0_1',
                                    step_size=1.0/scan_options.get('num_steps',10))
                else:
                    expected.update(n_chains=scan_options.get('n_chains',30),
                        n_therm=int(scan_options.get('factor_therm',50)*L**2),
                        decorrelate=max(1,int(scan_options.get('factor_decorrelate',10)*L)))
                if not same_grid(frame) or not {'D2','m2_mean','E_m2_mean','D2_status'}.issubset(frame):
                    valid=False;break
                if not all(column_matches(frame,k,v) for k,v in expected.items()):
                    valid=False;break
            if not valid:continue
            if save_jsd_curve:
                jsd=read_batch_jsd(record)
                if (not same_grid(jsd) or not column_matches(jsd,'n_cat',ensemble_size_cat)
                        or not column_matches(jsd,'n_mc',ensemble_size_mc)
                        or not np.isfinite(jsd[['JSD_E','JSD_M']].to_numpy(float)).all()):continue
            if scan_options.get('save_distributions',True):
                for source,key,count,_ in source_specs:
                    if save_chi_peak_diagnostic:
                        diagnostic=read_diagnostic_manifest(record,source)
                        for phase,T in targets.items():
                            row=diagnostic.loc[diagnostic.phase==phase]
                            if len(row)!=1 or not np.isclose(float(row.iloc[0].Temperature),T,rtol=0,atol=2e-7):
                                valid=False;break
                        for row in diagnostic.itertuples():
                            if not archive_matches(row.distribution_path,float(row.Temperature),source,count,record):
                                valid=False;break
                    else:
                        saved=record.get(key+'_distribution_paths')
                        archives=(json.loads(saved) if isinstance(saved,str) and saved else
                            list(root.rglob(f'Potts_{source}_L{L}_{metadata["run_tag"]}_q{q}_T*.npz')))
                        for T in targets.values():
                            if not any(archive_matches(p,T,source,count,record) for p in archives):
                                valid=False;break
                    if not valid:break
            if valid:
                return {**record,'skipped_existing':True}
        except (OSError,ValueError,KeyError,TypeError,EOFError,zipfile.BadZipFile):
            # A partial/corrupt batch must never cause valid older batches to be skipped.
            continue
    return None


def run_potts_batch(model, temperatures, *, L, q, save_dir, metadata,
                    diagnostic_temperatures, save_jsd_curve=True,
                    save_chi_peak_diagnostic=True, run_mc=True,
                    regenerate_sample_archives=False, overwrite_existing=False,
                    ensemble_size_cat=1500, ensemble_size_mc=1500,
                    sample_providers=None, show_progress=True,
                    temperature_batch_size_cat=1, temperature_batch_size_mc=1,
                    resume_completed=False, **scan_options):
    """Run or resume the requested Potts scans and return the completed batch record with
    output paths.

    One paired batch with explicit product paths and a completion manifest.

    With JSD enabled, both sources are newly sampled. Only the first source's
    E/M labels are retained across temperatures; MC consumes each pair and frees
    it immediately. save_critical_samples writes compact E/m/Fourier archives,
    without retaining full spin configurations for every temperature.
    CatFlow and MC have separate temperature batch sizes and progress bars.
    resume_completed skips only complete, compatible batches. Explicit overwrite
    or regeneration still forces a new batch; interrupted scans restart together.
    """
    import numpy as np
    import pandas as pd
    import random
    from pathlib import Path
    try:
        from .analysis_functions import (collect_potts_jsd_samples,compare_potts_jsd,
                                          unique_output,exact_tc)
    except ImportError:
        from analysis_functions import (collect_potts_jsd_samples,compare_potts_jsd,
                                         unique_output,exact_tc)
    if save_jsd_curve and not run_mc:
        raise ValueError('save_jsd_curve requires both freshly sampled MC and CatFlow')
    if save_chi_peak_diagnostic and not scan_options.get('save_distributions',True):
        raise ValueError('Peak diagnostics require save_distributions=True')
    for batch_size in (temperature_batch_size_cat,temperature_batch_size_mc):
        if (isinstance(batch_size,(bool,np.bool_)) or not isinstance(batch_size,(int,np.integer)) or batch_size<=0):
            raise ValueError('Temperature batch sizes must be positive integers')
    targets=dict(diagnostic_temperatures)
    if 'Tc' in targets:targets['Tc_exact']=targets.pop('Tc')
    J=float(metadata.get('J',1.))
    if not np.isclose(targets['Tc_exact'],exact_tc(q,J),rtol=0,atol=2e-7):
        raise ValueError('Diagnostic Tc_exact does not match Potts q,J')
    # Validate the common grid before either source starts or any output is written.
    grid=np.asarray(temperatures,dtype=float)
    if grid.ndim!=1 or not len(grid) or not np.isfinite(grid).all() or (grid<=0).any() or len(set(grid.round(6)))!=len(grid):
        raise ValueError('Invalid common temperature grid')
    if set(targets)!={'TL','Tc_exact','TH'} or not 0<targets['TL']<targets['Tc_exact']<targets['TH']:
        raise ValueError('Require TL < Tc_exact < TH')
    if any(not np.any(np.isclose(grid,T,rtol=0,atol=2e-7)) for T in targets.values()):
        raise ValueError('Diagnostic temperature absent from common grid')
    metadata=dict(metadata)
    num_steps=scan_options.get('num_steps',10)
    solver=scan_options.get('solver','heun3')
    if isinstance(num_steps,bool) or int(num_steps)!=num_steps or num_steps<=0:
        raise ValueError('num_steps must be a positive integer')
    if solver not in {'euler','midpoint','heun2','heun3','rk4'}:
        raise ValueError('Unsupported ODE solver')
    metadata.update(solver=scan_options.get('solver','heun3'),
                    integration_grid='fixed_step_0_1',
                    step_size=1.0/scan_options.get('num_steps',10))
    checkpoint=metadata.get('checkpoint_path')
    if checkpoint and Path(checkpoint).is_file():
        import hashlib
        metadata['checkpoint_sha256']=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    root=Path(save_dir).resolve()
    save_critical_samples=scan_options.get('save_critical_samples',False)
    if resume_completed and not (regenerate_sample_archives or overwrite_existing or save_critical_samples):
        completed=_completed_potts_batch(root,grid,L=L,q=q,metadata=metadata,targets=targets,
            run_mc=run_mc,save_jsd_curve=save_jsd_curve,
            save_chi_peak_diagnostic=save_chi_peak_diagnostic,scan_options=scan_options,
            ensemble_size_cat=ensemble_size_cat,ensemble_size_mc=ensemble_size_mc)
        if completed is not None:
            return completed
    identity=unique_output(root/'analysis'/'batches',f'Potts_Batch_L{L}_{metadata["run_tag"]}_q{q}')
    batch_id=identity.stem
    base={**metadata,'q':q,'L':L,'J':J,'batch_id':batch_id,
          'temperature_batch_size_cat':int(temperature_batch_size_cat),
          'temperature_batch_size_mc':int(temperature_batch_size_mc)}
    seed=int(metadata['seed']);base['seed_cat']=seed;base['seed_mc']=int(metadata.get('seed_mc',(seed+1)%(2**32)))
    retained={};jsd_rows=[];products={};fresh_sources=[]
    def cat_callback(T,spins,row):
        """Cache the CatFlow energy and magnetization labels from spins at T for the paired MC
        comparison.
        """
        if T in retained:raise ValueError('Duplicate CatFlow JSD temperature')
        retained[T]=collect_potts_jsd_samples(spins,q,J)
    def mc_callback(T,spins,row):
        """Compare MC spins with cached CatFlow labels at T and append the divergences to the
        batch rows.
        """
        if T not in retained:raise ValueError('Missing exact CatFlow temperature for JSD')
        result=compare_potts_jsd(retained.pop(T),collect_potts_jsd_samples(spins,q,J))
        jsd_rows.append({**base,**result,'Temperature':T,
                         'Temperature_conditioning':float(np.float32(T))})
    sources=[('CatFlow','Cat',ensemble_size_cat,cat_callback)]
    if run_mc:
        sources.append(('MC','MC',ensemble_size_mc,mc_callback))
    force_fresh=save_jsd_curve or save_chi_peak_diagnostic or regenerate_sample_archives or overwrite_existing or resume_completed or save_critical_samples
    version=metadata.get('version',metadata.get('run_tag',''))
    scan_options.setdefault('verbose',False)
    try:
        for source,prefix,count,callback in sources:
            path=root/'observables'/scan_filename(source,L,q,metadata)
            fresh=force_fresh or not path.exists()
            if fresh:
                fresh_sources.append(source)
                source_seed=base['seed_cat'] if source=='CatFlow' else base['seed_mc']
                random.seed(source_seed);np.random.seed(source_seed);torch.manual_seed(source_seed)
                if torch.cuda.is_available():torch.cuda.manual_seed_all(source_seed)
                progress=tqdm(total=len(grid),desc=f'{source}: q={q}, L={L}, version={version}',
                              unit='T',dynamic_ncols=True,disable=not show_progress)
                try:
                    frame,path=run_potts_scan(
                        model if source=='CatFlow' else None,grid,L=L,q=q,source=source,save_dir=root,
                        metadata={**base,'seed':source_seed},diagnostic_temperatures=targets,
                        ensemble_size=count,overwrite_existing=overwrite_existing,
                        sample_callback=callback if save_jsd_curve else None,
                        save_chi_peak_diagnostic=save_chi_peak_diagnostic,
                        temperature_batch_size=temperature_batch_size_cat if source=='CatFlow' else temperature_batch_size_mc,
                        sample_provider=(sample_providers or {}).get(source),progress=progress,**scan_options)
                    progress.set_postfix(stage='complete')
                finally:
                    progress.close()
                diagnostic=frame.attrs.get('diagnostic_temperatures_path','')
            else:
                diagnostic=''
            key='cat' if source=='CatFlow' else 'mc'
            products[key+'_observables_path']=str(path.resolve())
            products[key+'_diagnostic_temperatures_path']=diagnostic
            products[key+'_distribution_paths']=frame.attrs.get('distribution_paths','[]') if fresh else '[]'
            products[key+'_critical_manifest']=frame.attrs.get('critical_manifest','') if fresh else ''
        if retained:raise ValueError('Unpaired CatFlow temperatures remain')
        jsd_path=''
        if save_jsd_curve:
            if len(jsd_rows)!=len(grid):raise ValueError('Incomplete JSD curve')
            jsd=pd.DataFrame(jsd_rows)
            for key,value in products.items():jsd[key]=value
            stem=f'Potts_JSD_L{L}_{metadata["run_tag"]}_q{q}'
            if metadata.get('output_format')=='ising' and overwrite_existing:
                jsd_path=root/'analysis'/'jsd'/f'{stem}.csv'
                jsd_path.parent.mkdir(parents=True,exist_ok=True)
                jsd.to_csv(jsd_path,index=False)
            else:
                jsd_path=unique_output(root/'analysis'/'jsd',stem)
                jsd.to_csv(jsd_path,index=False,mode='x')
            jsd_path=str(jsd_path.resolve())
        record={**base,**products,'jsd_path':jsd_path,'complete':True,
                'save_jsd_curve':save_jsd_curve,'save_chi_peak_diagnostic':save_chi_peak_diagnostic,
                'save_critical_samples':save_critical_samples,
                'n_temperatures':len(grid),'sources_regenerated':','.join(fresh_sources)}
        pd.DataFrame([record]).to_csv(identity,index=False,mode='x')
        record['batch_manifest_path']=str(identity.resolve())
        record['skipped_existing']=False
        return record
    finally:
        retained.clear()
