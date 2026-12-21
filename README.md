# Federated relational data synthesis

This repository adapts PrivPetal to generate differentially private synthetic tables from data held by multiple clients. The goal is to capture patterns across clients and relationships between tables, such as households and their members, while keeping source records on each client.

The experiments compare two variants with centralized PrivPetal on California census, Instacart and Airbnb data. With **central DP**, a trusted server adds noise to the combined client summaries. With **local DP**, each client adds noise before sharing its summaries.

## Prerequisites

- Install [Miniforge](https://github.com/conda-forge/miniforge#install) in `$HOME/miniforge3` to match the Slurm scripts.
- Create and activate the `MLenv` environment with the [core packages](codebase/src/pyproject.toml) and [CuPy](https://docs.cupy.dev/en/stable/install.html) for the California GPU run.

```bash
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda create -n MLenv -c conda-forge python=3.11 "numpy>=1.24" "pandas>=2" "scipy>=1.11" "networkx>=3.2" "threadpoolctl>=3.1" cupy
conda activate MLenv
```

- For centralized comparisons, install Git and clone [PrivPetal](https://github.com/caicre/PrivPetal) from `published-code/`. Keep the `.git` directory so the code can verify the required commit.

```bash
git clone https://github.com/caicre/PrivPetal.git PrivPetal
git -C PrivPetal checkout --detach 1793df8532a8a71393cf66508ed58ed70e8e61e3
```

## Resources

All four [comparison jobs](codebase/scripts/) share the largest per-job resource requests.

- **System memory** — 64 GiB
- **CPU** — 8 CPUs per task, one task per job
- **GPU** — 1 CUDA-capable NVIDIA GPU with a [configured memory budget](codebase/src/configs/) of 16 GiB
- **Disk space** — Plan for 10 GB of free space for data, partitions and outputs. Allow more if retaining multiple runs.

## Directory layout

```text
published-code/
├── PrivPetal/                      # Git checkout for the original baseline
├── data/
│   ├── data_preparation.md
│   ├── California/                 # downloaded tables and domains
│   └── California-Federated/K=5/   # prepared client partitions
└── codebase/
    ├── scripts/                    # Slurm jobs
    ├── logs/                       # Slurm logs
    └── src/
        ├── configs/                # preparation and experiment settings
        ├── main/                   # preparation and synthesis code
        ├── multi_fk_synthesis/
        ├── non_dp/
        └── output/California/      # synthetic tables and reports
```

## Run a California experiment

1. From `published-code/`, run `cd codebase`. Follow the [California data guide](data/data_preparation.md#california-1) to download the four input files and save the uniform preparation JSON as `src/configs/california-uniform-prepare.json`.
2. Prepare the five client partitions once. Skip this command if the uniform partition already exists.

   ```bash
   PYTHONPATH=src python -m main.implementation.prepare --config src/configs/california-uniform-prepare.json
   ```

3. Check the local DP experiment and run it if preflight succeeds. **Reruns can overwrite previous results.** Change the output directory in the [config](codebase/src/configs/california-full-federated-local.json) to keep them.

   ```bash
   export PYTHONPATH="$PWD/src"
   config=src/configs/california-full-federated-local.json
   python -m main.implementation preflight --config "$config" &&
     python -m main.implementation run-experiment --config "$config"
   ```

4. Look under `src/output/California/` for `synthetic_parent.csv` (households), `synthetic_child.csv` (individuals) and `run_report.json`.
