# GIMF-DTA

**Geometry-Aware Interaction Modeling and Multiscale Feature Fusion for Drug-Target Binding Affinity Prediction**

GIMF-DTA predicts a continuous binding affinity from a drug and a target protein. It combines sequence embeddings, molecular and residue graphs, and a drug–target affinity graph with predicted protein structures.

The model first captures global interactions between a drug and a protein. It then scores protein regions using the drug representation and local structural confidence. A reliability gate and a bounded residual update limit the influence of uncertain geometry. The regression head combines these local and global features to predict affinity.

## What you can run

| Dataset | Inputs | Evaluation |
| --- | --- | --- |
| KIBA | A separate `GIMF-DTA-KIBA.zip` contains the fixed split, graphs, embeddings, similarities and protein geometry. | Two training stages and held-out evaluation for three seeds. |
| Davis | The runner accepts local Davis inputs. The KIBA archive contains no Davis files. | See [Davis input requirements](docs/inputs.md#davis) before running. |

The source tree contains no trained checkpoints. The commands below run the standard split. Cold-start and visualization experiments require their own configurations.

## Quick start on KIBA

Run all commands from the repository root. Use Python 3.10 on Linux. A CUDA-capable GPU is recommended for training. The dependency pins in [requirements.txt](requirements.txt) describe the suggested environment.

### 1. Set up Python

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "import torch, torch_geometric; print(torch.__version__, torch_geometric.__version__, torch.cuda.is_available())"
```

Choose a PyTorch 2.0.1 build compatible with your GPU driver if you need a specific CUDA runtime.

### 2. Prepare the data

Obtain `GIMF-DTA-KIBA.zip` from the matching GitHub release if it is attached, or from the maintainers. Place it in the repository root. Use a fresh checkout to avoid overwriting local inputs. Only load serialized data from a trusted source.

```bash
python -m zipfile -e GIMF-DTA-KIBA.zip .
python tools/verify_kiba.py
python check_dataset.py
```

The first check compares the 13 files with the recorded SHA-256 values before deserialization. The second checks the benchmark, graph order, feature dimensions and geometry. The archive already includes the precomputed inputs. Skip preprocessing and staging.

### 3. Check the pipeline

```bash
python -m unittest -v test_masked test_submission
python -u run_three_seeds.py kiba smoke
```

The smoke run uses seed 2 for one epoch per stage and evaluates only on validation data. Its outputs go to `runs/kiba_masked/smoke/`. Check both stage logs before starting a full run.

### 4. Train and evaluate

```bash
python -u run_three_seeds.py kiba all
```

Alternatively, run `train` and then `test` in the same output directory. `summary` rebuilds the table from existing test results.

```bash
python -u run_three_seeds.py kiba train
python -u run_three_seeds.py kiba test
python run_three_seeds.py kiba summary
```

## Experimental protocol

KIBA contains **2,111 drugs, 229 targets and 118,254 measured pairs**. Fold 0 of the five development folds is reserved for validation. The affinity graph uses training observations only.

| Training pairs | Validation pairs | Held-out test pairs | Seeds |
| ---: | ---: | ---: | --- |
| 78,836 | 19,709 | 19,709 | 2, 42, 2024 |

All three runs use the same split. Of the 229 target graphs, 228 have 3D structural features. **P78527** retains its 171 labels. Its graph uses self-loops and bidirectional sequence adjacency. A missing-geometry mask disables its 3D updates and excludes it from the structure contrastive and region entropy terms. See [input details](docs/inputs.md).

| Setting | Initialization | Fine-tuning |
| --- | --- | --- |
| Predictor flag | `--gimf_v21` | `--gimf_v3` |
| Optimizer | Adam | AdamW |
| Initial learning rate | 0.0002 | 0.0001 |
| Batch size | 512 | 512 |
| Maximum epochs | 1,000 | 1,000 |
| KIBA selection criterion | Validation MSE | Validation MSE |

The standard runner uses 16 geometry regions, 8 pocket tokens, 4 attention heads, a selection temperature of 0.10 and a maximum geometric update ratio of 0.12. It validates every 5 epochs with a patience of 20 checks. Each seed starts fine-tuning from its own selected initialization checkpoint. The selected fine-tuned model is evaluated once on the held-out test set.

## Results and resuming

`runs/kiba_masked/summary.tsv` reports the selected epoch and test metrics for each seed, followed by the mean and sample standard deviation. The primary metrics are MSE (lower is better), concordance index and $r_m^2$ (higher is better). The table also includes Pearson correlation and AUPR.

```text
runs/kiba_masked/
├── inputs.json
├── seed2/
│   ├── initialization/
│   └── finetune/
│       ├── best/
│       ├── latest.pt
│       ├── validation.json
│       ├── validation.log
│       ├── test.json
│       └── test.log
├── seed42/
├── seed2024/
└── summary.tsv
```

Rerun the same command to resume from saved state. Completed stages are skipped. Use a new `GIMF_RUN_ROOT` for each changed configuration. Keep concurrent jobs in separate directories.

```bash
GIMF_CUDA_ID=0 GIMF_RUN_ROOT=runs/kiba_run_02 python -u run_three_seeds.py kiba all
```

## Code map

| File | Purpose |
| --- | --- |
| [model.py](model.py) | Encoders, interaction modules, geometric updates and prediction heads |
| [run_three_seeds.py](run_three_seeds.py) | Standard split, seed loop, stage control and summary |
| [train_test.py](train_test.py) | Split construction, optimization, checkpoint selection and evaluation |
| [utils.py](utils.py) | Data loading, training helpers and loss functions |
| [metrics.py](metrics.py) | Regression and ranking metrics |
| [check_dataset.py](check_dataset.py) | KIBA validation |
| [docs/inputs.md](docs/inputs.md) | Input layout, Davis packaging and preprocessing notes |

## Acknowledgements

We thank the maintainers of the [KIBA](https://doi.org/10.1021/ci400709d) and [Davis](https://doi.org/10.1038/nbt.1990) benchmarks and the [AlphaFold Protein Structure Database](https://alphafold.ebi.ac.uk/). The implementation references [HGRL-DTA](https://github.com/Zhaoyang-Chu/HGRL-DTA/) in `utils.py`.

## Citation

If you use this implementation, please cite *GIMF-DTA: Geometry-Aware Interaction Modeling and Multiscale Feature Fusion for Drug-Target Binding Affinity Prediction* and identify the repository version or commit used in your experiments.
