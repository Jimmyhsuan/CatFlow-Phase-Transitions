# CatFlow

*Probing Phase Transitions from Sparse Spin Configuration Data with Categorical Flow Matching*

This repository contains the code to sample training configurations, train a temperature-conditioned model, generate new configurations, compute independent Monte Carlo (MC) references and plot the results for the two-dimensional Ising and Potts models.

**New simulations require no data download.** The training and inference notebooks generate their own inputs. The code-only export omits the authors' samples, checkpoints, fitted values, manuscript artwork and notebook outputs. Rerunning the workflow produces new estimates. Exact agreement with published point estimates or figure layouts is not expected.

## One notebook for paper figures and new runs

Open [CatFlow_paper_results.ipynb](plotting/CatFlow_paper_results.ipynb) in a fresh Python kernel from this project. Choose the input in the first code cell and run all cells. Only the selected part runs. Scroll to a figure heading to see the plot directly below its analysis. Numerical tables are written to CSV. In generated mode the notebook also flags missing inputs and unresolved analyses.

| INPUT_MODE | Input selection | What runs |
|---|---|---|
| "auto" | Use this project's data/generated directory when it exists. Otherwise look for the paper archive. | A or B |
| "paper" | Use the archived snapshot only. An incomplete snapshot raises an error. | A |
| "generated" | Read this project's training and inference batches only. | B |

### A. Reproduce the archived results

Provide the original snapshot separately. Set PAPER_DATA in the first cell to its directory, or use one of the following locations relative to the project root. The search order is data/paper/, data/, then ../CatFlow/data/. An explicit path also selects the paper archive in auto mode. The snapshot contains ising/, potts/, manifests/ and reference/. Preserve the original Ising catalog and its file rename records. No Python code, weights or notebooks from another checkout are needed.

| Paper figures | What the code plots |
|---|---|
| 2–3 | Temperature interpolation, susceptibility peak errors and curve MSE |
| 4–5 | Magnetic observables across sizes and signed magnetization distributions |
| 6–7 | Theoretical shift fits and Potts transition temperatures, including the logarithmic correction at q = 4 |
| 9–10 | Matched-size peak and curve errors |
| 11 | Effective exponents from temperature scans at fixed size |
| 12–13 | Binder cumulants and spatial correlations |
| 14–15 | Scaling fits for Ising and Potts, including a separate q = 4 logarithmic fit |
| 16 | Transition temperatures with independently fitted correlation-length exponents |
| 17 | Pure-power sensitivity scans with 25 trial powers per model using the peaks from Fig. 6 |

Part A draws **15 result figures in paper order**. Figures 1 and 8 are illustrations and are excluded. No artwork directory or PDF converter is required. The original plotting routines produce the curves, insets and legends. The notebook displays their figures or the PNGs just written by the interpolation and training-budget routines.

The 32 PDF files in plotting/figures/paper/ retain the original filenames. Some filenames predate the paper numbering. Use the panel column of plotting/tables/paper/paper_figures.csv for the display order, filename and SHA-256 of each PDF. Tables I–IV and numerical summaries are in plotting/tables/paper/. The file fig04_missing_pairs.csv records incomplete pairs encountered during the size scan. Rerunning the same selection refreshes those files.

### B. Analyze your own data

Select "generated" and follow the quick start below. This path needs no paper files. It reports coverage and produces the comparisons supported by the available models, sizes and sampling runs. The Fig. 17 scan takes CatFlow peak positions from each successful theoretical fit. It exports point estimates for available selections separately and never fills gaps with paper results.

## Quick start

Use a Python 3.11 environment with the project dependencies. Run the following from the project root.

~~~bash
conda env create -f environment.yml
conda activate catflow
python tools/smoke_test.py
~~~

The CPU smoke test runs all five notebooks in fresh Python processes inside a temporary copy. It uses two training epochs, L = 8, eight samples per temperature, two inference versions and two generation steps. It checks that both models produce paired observables, numerical error tables and readable PDF headers. These tiny runs test the workflow only. The estimates are unsuitable for physical interpretation. To keep the demonstration, run with the `--keep` option. This creates a separate project in `data/smoke_test/` and refuses to replace an earlier copy.

## Generate your own results

~~~bash
python -m jupyterlab
~~~

Edit the **first code cell** in each training or inference notebook to set the run parameters. Launch each notebook in a fresh kernel from the project root or its own folder and run the cells in order. You can run either model on its own.

PyTorch uses CUDA when available and falls back to the CPU otherwise. The default runs require much more memory and compute than the smoke test. Training saves a copy of the parameters in `training_settings.json` with its results.

| Step | Ising | Potts |
|---|---|---|
| 1. Sample MC configurations and train | [Training notebook](training/ising_training.ipynb) | [Training notebook](training/potts_training.ipynb) |
| 2. Load the checkpoint, generate configurations and sample reference MC | [Inference notebook](inference/ising_inference.ipynb) | [Inference notebook](inference/potts_inference.ipynb) |
| 3. Analyze and plot | [Shared notebook](plotting/CatFlow_paper_results.ipynb) | Same notebook for both models |

In generated mode, the shared notebook discovers completed batches. [Plotting settings](plotting/plotting_config.py) control which models, checkpoint tags, versions and lattice sizes enter the analysis. Empty filter tuples select all available entries. Run the notebook from the beginning after changing filters. A training-only run permits inspection of MC diagnostics. Without paired inference data the other sections explain what is missing.

### Match the training and inference settings

| Training | Inference | Meaning |
|---|---|---|
| L | L_load | Training lattice size. Use multiples of four throughout. |
| ensemble_number | training_ensemble_size | MC configurations per training temperature before augmentation |
| Actual temperature spacing | training_delta_T | Spacing of the saved training grid. The inference precision sets a separate grid. |
| training_checkpoint_revision | training_checkpoint_revision | Use the same positive revision in both notebooks for an additional checkpoint with otherwise identical settings. |
| q for Potts | q for Potts | Each q requires its own training run. The default is 2. |

- **Ising** defaults to L = 32, training spacing 0.25 and 1,600 samples per temperature. Inference evaluates L = 32 at spacing 0.01. Each of versions 21–24 is a new sampling run.
- **Potts** defaults to L = 32, q = 2 and 9,000 samples per temperature. The retained training grid uses `int((T_end-T_start)//precision)+1` points. For 0.8 to 1.4 with requested precision 0.025 this gives 24 points, with actual spacing about 0.02608695652. Use the actual value in inference. The default inference sizes are 16, 20, 24, 28 and 32 with versions 1–3. When changing q, check that the training interval covers the intended inference interval.
- **Independent runs** use a training seed and an inference seed computed as `base_seed + version_idx - 1`. Keep the same version indices across sizes in a scaling study. Choose unused indices for new inference runs. Choose a new revision for retraining. Use MC sample counts divisible by the number of chains.
- **Size transfer** keeps `load_model_for_each_L` `False`. With this setting one checkpoint serves every entry in `L_list`. Setting it to `True` requires a separate trained checkpoint for each size. The reference formulas in the shared notebook assume unit coupling.
- **Floating-point reproducibility** depends on the hardware, numerical libraries and stochastic training. Record the configuration, environment, seeds, code version and local checkpoint when comparing experiments.

### Which experiments produce which plots

| Analysis | Inputs to generate |
|---|---|
| Interpolation and natural cubic spline | Training MC plus paired evaluation at the training size |
| Peak temperature, peak height, MSE and MAE | Matched MC and CatFlow temperature sweeps. Repeat with different training spacings and budgets for the spacing comparison. |
| Magnetization, susceptibility, Binder cumulant and curve differences | One or more evaluation sizes per checkpoint. Use 16, 32 and 64 for a size-transfer example at training size 32. |
| Signed magnetization distributions and connected correlations | Ising diagnostic archives saved by inference at low, critical and high temperatures |
| Single-size effective exponents | At least three dense Ising runs at the training size, with critical sample archives. Inspect fit coverage before interpreting estimates. |
| Theoretical finite-size shifts | At least three sizes at or below the training size, with matching versions and interior susceptibility peaks. Use the same protocol at several q values for the Potts comparison. |
| Exponents and transition temperatures from the logarithmic derivative of the magnetic second moment | Train at 32. Use dense sweeps at 16, 20, 24, 28 and 32, e.g. spacing 0.01. Use repeated Ising versions or three Potts versions at q = 2, 3 or 4. For q = 4 the notebook also reports the leading-log fit. For q = 5 and 6 the theoretical fit uses the volume shift. The separate power scan tests trial exponents without assigning a continuous exponent. |

The notebook records peak status, excludes unresolved peaks from peak errors, and reports MAE and MSE on complete matched curves. It keeps the signed connected susceptibility used for fixed-size fits separate from the modified susceptibility used for peak analysis. Bootstrap and jackknife uncertainties describe repeat sampling for the fitted checkpoint. They do not include training variability or fit-window systematics.

## Files created locally

~~~text
data/
  checkpoints/{ising,potts}/       trained weights
  generated/{ising,potts}/         training settings, observables and batch records
plotting/
  figures/paper/                   archived-run plots in the figure index
  tables/paper/                    numerical summaries and figure index
  figures/training/                MC diagnostics
  figures/<selection>/             PDF plots for the selected data
  tables/<selection>/              CSV tables, input inventory and skipped analyses
~~~

The code creates directories as needed. Keep each generated model directory intact. The loader resolves paired observable files inside the local directory and verifies identifiers, sample counts and temperatures. It creates an input manifest with relative paths and hashes. Review `skipped_analyses.csv` for missing sizes, incomplete fits or unavailable diagnostics. Repeating the same selection refreshes the corresponding figures and tables.

## Tests and code-only export

~~~bash
PYTHONPATH=src python -m unittest discover -s tests
python tools/package.py
~~~

The tests generate temporary inputs. The export command creates `dist/CatFlow_GitHub.zip` from selected source files and clears execution counts, output cells and runtime metadata in the exported copies. It leaves the local notebooks untouched. Choose a new destination with `--output` for later exports. Check the extracted archive before uploading. Git ignore rules exclude run directories, model weights and figures. Git can still track output embedded inside an already tracked notebook, so use the exported copy when sharing changes.

The shared implementation lives under [src](src). See [CITATION.cff](CITATION.cff) for citation information and [LICENSE](LICENSE) for distribution notes. The vendored lattice sampler retains its [third-party license](src/Potts_model/third_party/Lattice-Field-MCMC-GPU/LICENSE).
