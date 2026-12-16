"""Optional CatFlow runner. Use these commands from the release root.

    python -m src.catflow_workflow plan
    python -m src.catflow_workflow plan all --model ising
    python -m src.catflow_workflow run training --model ising
    python -m src.catflow_workflow run inference --model ising
    python -m src.catflow_workflow run plotting

Use 'potts' for Potts. 'run all' executes both models in release order
followed by one analysis notebook. The research settings may be expensive.
The 'plan' command only checks input files and syntax. It cannot check
checkpoint compatibility, memory requirements or coverage of the data.

Edit the first code cell of each training or inference notebook. The model
option applies to training and inference only. Plotting always uses the
filters in plotting/plotting_config.py, including after a one-model run.
The original notebooks own all file writes and numerical settings. If a
notebook fails, earlier results remain on disk and later jobs do not run.
Run only trusted Python notebooks. This runner does not support IPython
magic commands or interactive cells. Use Jupyter for inline displays.
"""
