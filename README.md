# PyModuleMapGraph

This project implements python wrappings to the
[ModuleMapGraph](https://gitlab.cern.ch/gnn4itkteam/ModuleMapGraph) software
to perform track reconstruction for HEP.

## Installation

### Prerequisites

* **CVMFS** is mounted and accessible (e.g. `/cvmfs/sft.cern.ch` is present).
* A **recent CUDA compiler (`nvcc`)** is available on your system (e.g. via `module load`).
* **Python 3.9+** and `pip` are available.

> Tip: verify CUDA compiler with:
>
> ```bash
> nvcc --version
> ```

### Quick start

```bash
# 1) Clone the repository
git clone https://gitlab.cern.ch/gnn4itkteam/pymodulemapgraph.git
cd pymodulemapgraph
```

The available versions are here: 
https://gitlab.cern.ch/gnn4itkteam/pymodulemapgraph/-/packages



```bash
# 2) Source LCG 107 (CUDA-enabled) environment
source /cvmfs/sft.cern.ch/lcg/views/LCG_107_cuda/x86_64-el9-gcc11-opt/setup.sh
```

```bash
# 3) Load a recent NVHPC toolchain to get a modern nvcc (example: CC-IN2P3)
module load HPC_GPU/nvhpc/24.5
```

```bash
# 4) (Recommended) Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

```bash
# 5) Install PyMMG
pip install .
```
or if you want to install PyMMG with a specific version of ModuleMapGraph (replace '1.0.20' by the desired ModuleMapGraph version)

```bash
# 5) Install PyMMG
pip install --index-url https://gitlab.cern.ch/api/v4/projects/210408/packages/pypi/simple pymodulemapgraph==1.0.20
```


```bash
# 6) Test the installation
python -c "import pymmg, sys; print('pymmg imported OK'); print('Version:', getattr(pymmg, '__version__', 'unknown'))"
```

### Notes & Troubleshooting

* If `module` is not found, ensure your site’s environment modules are initialized (e.g. `source /etc/profile` or your site-specific init script).
* If `nvcc` isn’t found after step 3, check your site’s CUDA/NVHPC module names and pick an equivalent recent version.
* If you’re not at CC-IN2P3, replace the `module load` line with your site’s CUDA/NVHPC module providing `nvcc`.
* If building wheels fails, confirm that:

  * You’re still inside the LCG 107 CUDA view (`echo $CMAKE_PREFIX_PATH` should list the LCG paths).
  * `pip`, `setuptools`, and `wheel` are up to date: `pip install -U pip setuptools wheel`.


