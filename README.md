# RECAST paper: figure code

This repository redraws the figures of the paper "RECAST: reference-conditioned attribution of single-cell
transcriptomes for subtype-specific gene signature prioritization" from the result tables of its analyses, and holds
the analysis scripts that computed those tables.

The RECAST software itself is a separate repository: <https://github.com/martinghl/recast>.

## Redraw the figures

You need Linux (x86-64) and conda, mamba or
[micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html). Then:

    git clone https://github.com/martinghl/recast-paper
    cd recast-paper
    bash reproduce.sh

The first run creates two conda environments in `envs/` (Python and R, about 3 GB). Drawing then takes about
3 minutes. No GPU, raw data or model weights are needed.

The finished figures are written to `figures/`:

    Figure2.pdf ... Figure6.pdf
    SupplementaryFigure1.pdf ... SupplementaryFigure10.pdf

Fig. 1 is a hand-drawn diagram, so it is not here. To draw again, delete `build/` and `figures/` first. To draw some
figures only: `envs/progression/bin/python draw_figures.py --envs envs --only "Fig. 4" "Supplementary Fig. 9"`.

## What is in this repository

| Path | Contents |
|---|---|
| `reproduce.sh` | Sets up the two environments, then runs `draw_figures.py` |
| `draw_figures.py` | Copies `code/` to `build/`, runs the drawing scripts there in order and copies the finished figures to `figures/` |
| `code/` | The drawing scripts and the result tables they read, one folder per figure |
| `environment/` | The two conda environment files and the figure font (Liberation Sans) |
| `analysis/` | The notebooks and scripts that computed the result tables in `code/` from the expression counts of the public datasets (see `analysis/README.md`) |

## How `code/` is organized

Each figure has its own folder: `figure02/` to `figure06/` and `supplementary_figure01/` to `supplementary_figure10/`.
In each folder:

- the numbered scripts are the steps that make the figure, run in the order of their numbers (`01_draw.py`; Fig. 2
  first computes the tables of panels c and d with `01_marker_recovery.py`, then draws with `02_draw.py`);
- the other scripts draw single panels or read the tables, and their names say which (for example
  `figure04/panels_b_to_f.py`); the docstring of each numbered script lists them;
- `data/` holds the result tables that belong to this figure.

Two folders are shared: `shared_data/` holds the tables that several figures read (for example the marker benchmark of
Fig. 3 and Supplementary Fig. 3), and `common/` holds the code they share (style, colours, page assembly, and the box
plots of the marker benchmark).

The scripts write their output to an `out/` folder next to them. `draw_figures.py` runs them in a copy of `code/`
under `build/`, so that `code/` itself is never changed.

## Where the result tables come from

`analysis/` holds the notebooks that computed the tables, without their outputs. They start from the public datasets, in
the form described in `analysis/README.md`, and need, for some steps, a GPU and the SCimilarity model, so they do not run
from this repository alone.
`analysis/MAP.tsv` traces each figure panel and each sheet of the Supplementary Data to the script that draws it, the
tables it reads and the notebooks that computed them; `analysis/README.md` explains the rest.

The figures drawn here look the same as those in the paper. The PDF files differ byte for byte, because each file
stores the time at which it was made.

## License

MIT (`LICENSE`). The font in `environment/fonts/` is under the SIL Open Font License 1.1.
