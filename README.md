# REUSE

**Evolutionary Search for Dual-Target Molecular Generation with Diffusion Models**

Qingyuan Zeng<sup>*</sup>, Pengxiang Cai<sup>*</sup>, Zixin Guan, Ziyang Chen, Anglin Liu, Xinyao LAI, Jintai Chen<sup>†</sup>

\* Equal contribution. † Corresponding author.

Accepted at the 41st AAAI Conference on Artificial Intelligence (AAAI-27).

REUSE generates candidate ligands for a pair of protein targets by searching the input noise space of a frozen TargetDiff model. It selects candidates using molecular property filters and Vina docking scores for both targets.

[arXiv preprint](https://arxiv.org/abs/2605.25681) · [Demo notebook](notebooks/demo.ipynb) · [Saved results](demo_data/results.csv) · [Citation](#citation)

This release includes the TargetDiff checkpoint and 16 prepared target pairs from the DualDiff benchmark. The notebook includes saved outputs for three selected ligands per pair and can be viewed without installing the runtime.

## Installation

To run the demo, use Linux with an NVIDIA GPU and a CUDA 12.1-compatible driver. Run the commands below from the repository root with Conda installed. The CLI uses the bundled [TargetDiff checkpoint](weights/pretrained_diffusion.pt).

```bash
conda env create -f environment.yml
conda activate reuse
python -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install --only-binary=:all: torch-scatter==2.1.2 torch-cluster==1.6.3 -f https://data.pyg.org/whl/torch-2.1.0+cu121.html
```

## Quick start

```bash
python -m reuse list
python -m reuse run --idx 9500
```

The CLI uses `cuda:0` by default and writes each run to a new directory under `runs/`. Use `--device` to select a GPU and `--output-dir` to set the output location.

| Output | Contents |
| --- | --- |
| `ligands.sdf` | Structures of the three selected ligands |
| `metrics.csv` | Per-ligand docking scores and molecular properties |
| `summary.json` | Panel averages, run metadata, and file checksums |
| `run.log` | Progress and timing for each stage |

Vina scores are in kcal/mol. `vina_weaker` is the higher (less favorable) of the two target scores for each candidate.

## Demo

The [results table](demo_data/results.csv) summarizes the 16 demo runs. Each case directory under [`demo_data/`](demo_data/) contains the prepared inputs, the original case index and both reference thresholds in `case.json`, and the saved outputs under `results/`.

To rerun the notebook, use the active `reuse` environment from the repository root. On a fresh checkout, execution runs all 16 cases and writes new results under `runs/notebook/`. The command updates the notebook in place.

```bash
python -m pip install jupyter
jupyter nbconvert --execute --to notebook --inplace --ExecutePreprocessor.timeout=-1 notebooks/demo.ipynb
```

## Citation

If you use REUSE in your research, please cite the AAAI-27 paper. The linked arXiv preprint currently appears under the previous title.

```bibtex
@inproceedings{zeng2027reuse,
  title     = {Evolutionary Search for Dual-Target Molecular Generation with Diffusion Models},
  author    = {Zeng, Qingyuan and Cai, Pengxiang and Guan, Zixin and Chen, Ziyang
               and Liu, Anglin and LAI, Xinyao and Chen, Jintai},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  url       = {https://arxiv.org/abs/2605.25681}
}
```

## License

REUSE is released under the [Apache License 2.0](LICENSE). See [Third-party notices](THIRD_PARTY_NOTICES.md) for bundled components and their licenses.

## Acknowledgments

REUSE uses the [TargetDiff](https://github.com/guanjq/targetdiff) model and parts of the DualDiff software and [dataset](https://huggingface.co/datasets/zhouxiangxin/DualDiff).
