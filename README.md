# cricksaw-analysis

Postprocessing and analysis of Cricksaw data

# Installation

## Cellfinder

`cellfinder` install is described there: https://docs.brainglobe.info/cellfinder/installation/cluster-installation/slurm

It has been tested with `cudatoolkit=11.2 cudnn=8.1`

Following the first steps, you might get some library errors:

```
2021-12-19 20:40:30.766514: W tensorflow/stream_executor/platform/default/dso_loader.cc:64] Could not load dynamic library 'libcudart.so.11.0'; dlerror: libcudart.so.11.0: cannot open shared object file: No such file or directory; LD_LIBRARY_PATH: /usr/local/cuda/lib64
```

This can be fixed by pointing to the library folder of your cuda environment:
`export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:~/.conda/envs/cellfinder/lib/`

Trying to update with `pip --upgrade` can break things.

When reinstalling I ran into ``GLIBCXX_3.4.30' not found ` errors. This can be fixed by installing the right version of gcc:
```bash
conda install -c conda-forge gcc
```
## Cricksaw analysis

The project is managed with [`uv`](https://docs.astral.sh/uv/). After cloning:

```bash
cd cricksaw-analysis
uv sync --frozen
uv run python -c "import cricksaw_analysis"
```

Optional dependencies are grouped in extras:

- `cellfinder`: cell detection (installs `torch`), `uv sync --extra cellfinder`
- `elastix`: legacy elastix registration (`cricksaw_analysis.elastix_registration`),
  `uv sync --extra elastix`. Functions reading the ARA label tree also need
  [`lasagna`](https://github.com/SainsburyWellcomeCentre/lasagna), which must be
  installed manually (the `lasagna` project on PyPI is an unrelated package).

To install in an existing environment instead: `pip install 'path/to/cricksaw-analysis'`

## Development

```bash
uv sync
uv run ruff format
uv run ruff check --fix
uv run ty check
uv run pytest
```

# Registration

## Brainreg on camp

Whole-brain registration to the Allen Mouse Brain Atlas can be submitted via SLURM using `scripts/brainreg.sh`.

The script handles:
- **Subfolders**: Auto-detects `downsampled_stacks` location if placed in a nested subfolder (e.g. `Sridharh_BRAC_12160_1f/`), or accepts an explicit `SUBFOLDER`.
- **Channel detection**: Automatically matches `ch02` and `ch03` stacks. If only one channel is present, it runs single-channel registration (omits `-a`).
- **Resolution**: Detects whether stacks are in `010_micron` or `025_micron` and configures the matching Allen atlas (`allen_mouse_10um` / `allen_mouse_25um`) and voxel dimensions.

### Usage

Both `PROJECT` and `MOUSE` must be specified:

```bash
# Standard run:
PROJECT=alexanm1_3dvision MOUSE=BRAC11225.4f sbatch scripts/brainreg.sh

# Run with custom parameters:
PROJECT=alexanm1_3dvision MOUSE=BRAC12160.1f RESOLUTION=25 sbatch scripts/brainreg.sh
PROJECT=alexanm1_3dvision MOUSE=BRAC12160.1f SUBFOLDER=Sridharh_BRAC_12160_1f sbatch scripts/brainreg.sh
```

### Parameters / Environment Variables
| Variable | Description | Required / Default |
|---|---|---|
| `PROJECT` | Name of project folder under `/nemo/lab/.../projects` | **Required** |
| `MOUSE` | Mouse directory name | **Required** |
| `SUBFOLDER` | Optional subfolder containing `downsampled_stacks` | Auto-detected |
| `RESOLUTION` | Voxel resolution in microns (`10` or `25`) | Auto-detected (`10` -> `25`) |

## Elastix on camp

Running elastix on camp requires a singularity container and elastix binaries
that are both in `/camp/home/blota/home/shared/resources/elastix`. See
`scripts/analysis/cricksaw-register.sh` for an example of how to use them.
