# BUSI-BUS: Breast Ultrasound Lesion Classification with XAI

A research pipeline for classifying breast ultrasound images as benign, malignant or normal using the BUSI and BUS-UCLM datasets. It compares a token-mixing architecture with convolutional models and evaluates lesion localization through Integrated Gradients (IG).

## Models and evaluation

| Architecture | `timm` identifier |
| --- | --- |
| MLP-Mixer B/16 | `mixer_b16_224` |
| ResNet50 | `resnet50` |
| EfficientNet-B0 | `efficientnet_b0` |

The default configuration uses ImageNet initialization, 224 x 224 RGB inputs, AdamW, cross-entropy loss, Optuna hyperparameter optimization and five repeated training runs. All models and seeds use the same grouped partition.

### Data protocol

- Audit image and mask dimensions, exact pixel duplicates and conflicting labels before partitioning.
- Group BUS-UCLM images using the patient prefix in filenames; group BUSI images conservatively using image similarity. Related acquisitions can be linked across sources.
- Quarantine similarity components with high-confidence conflicting BUSI labels.
- Use an approximately 70/15/15 train/validation/test split selected by label and source representation, not model performance. Record a split fingerprint and verify group disjointness.
- Balance the training sampler by class, source and group. Training augmentation includes horizontal flips, rotation, mild brightness/contrast changes and optional lesion-centric cropping. Lesion masks do not form validation or test classification inputs. The optional corner blur is disabled in the default configuration.

BUSI similarity groups are not verified patient identities. The pooled grouped test evaluates internal performance. A separate `leave_one_source_out` mode can examine source shift in either direction; it is not a result of the default pooled experiment. This is a fixed grouped holdout protocol, not nested cross-validation.

### Training configuration

| Setting | Default |
| --- | --- |
| Split seed | 42 |
| Training seeds | 42, 123, 2024, 2025, 777 |
| Optuna | 25 trials per architecture; up to 8 epochs per trial |
| Final training | Up to 30 epochs; early stopping patience 5 |
| Learning rate search | 1e-5 to 7.5e-4 |
| Weight decay search | 1e-5 to 1e-3 |
| Batch size search | 8, 16, 32 |
| Dropout search | 0.0 to 0.3 |
| HPO reference set | Up to 15 masked validation images; 20 IG steps |
| Bootstrap and permutation replicates | 1,000 |

By default, hyperparameters are selected once per architecture and reused across training seeds. The Optuna objective is

```text
classification = 0.7 * validation_macro_F1 + 0.3 * validation_accuracy
XAI = 0.5 * pointing_game_hit + 0.25 * energy_fraction + 0.25 * soft_Dice
objective = 0.85 * classification + 0.15 * XAI
```

Set `XAI_OBJECTIVE_MODE = 'original_pg'` for a separate original-objective ablation. Final model checkpoint selection and early stopping use the classification score alone. The test set is not used for hyperparameter selection or XAI calibration.

### Explainability and statistical analysis

IG uses Gauss-Legendre quadrature with signed-attribution completeness checks. Final adaptive evaluation starts at 64 integration steps and can increase to 512. The baseline, channel reduction and attribution threshold are calibrated on validation images, then reused across seeds. The code also retains the legacy IG method for comparison.

Localization outputs include the pointing game (clipped 11 x 11 neighborhood), strict peak hits, energy fraction, Dice, correct-class-and-hit rate, chance-hit estimates and IG convergence diagnostics. Masked benign and malignant images are used for localization analysis. The deletion diagnostic compares highly attributed and randomly selected pixels.

Classification outputs include accuracy, macro precision, sensitivity, specificity, F1, AUROC, AUPRC, Cohen's kappa and MCC, along with class-level metrics and predictions. Across-seed means and standard deviations are distinct from probability-ensemble estimates. Ensemble probabilities are averaged across seeds separately for each architecture.

Inference uses group bootstrap confidence intervals and paired group permutation tests with Holm-Bonferroni correction. The active paired endpoints are accuracy, classwise AUROC and malignant sensitivity. Legacy image-level statistical functions remain in the source but are not the final paired inference method.

## Repository layout

```text
.
├── busi_bus_pipeline.ipynb
├── busi_bus_pipeline.py
├── requirements.txt
├── README.md
├── CITATION.cff
├── LICENSE
└── .gitignore
```

The notebook and Python script contain the same executable pipeline. The notebook is distributed without saved outputs or checkpoints. Run one entry point, not both.

## Setup

Python 3.12 was used in the supplied Kaggle notebook. A CUDA-capable GPU is recommended; use compatible PyTorch and torchvision builds for your environment. ImageNet weights and missing dependencies may require network access on the first run.

```bash
python -m pip install -r requirements.txt
```

Package versions are not pinned because the original run's full environment lockfile was not supplied. The pipeline writes `reproducibility_info.json` and `environment_summary.csv` for each run. Retain these files with the experimental results.

### Dataset

Place the merged datasets in class directories with their original image filenames and corresponding masks:

```text
Dataset/
├── benign/
├── malignant/
└── normal/
```

The loader expects BUSI image names such as `benign (1).png` and BUS-UCLM stems consisting of a four-letter patient prefix, an underscore and digits. Mask names follow `<image_stem>_mask`, `<image_stem>_mask_1`, etc. Multiple masks are merged. Do not arbitrarily rename the source images, as grouping relies on these conventions.

- BUSI: https://doi.org/10.1016/j.dib.2019.104863
- BUS-UCLM: https://doi.org/10.1038/s41597-025-04562-3

The datasets are not included in this repository. Obtain them from the original sources and comply with their access and licensing terms.

### Kaggle or local execution

The default configuration points to the author's Kaggle dataset and working directory:

```python
DATASET_DIR = "/kaggle/input/datasets/harolmp/busi-bus/Dataset"
RESULTS_BASE = "/kaggle/working/results"
```

Attach the dataset in Kaggle. For local execution, edit `DATASET_DIR` and `RESULTS_BASE` to match your machine. If dependencies are already installed, set `INSTALL_MISSING_PACKAGES = False`. If the default Kaggle mount is missing, the script tries an alternative mount and then the original KaggleHub dataset reference; access may require credentials.

Run the notebook top to bottom or execute the Python entry point:

```bash
python busi_bus_pipeline.py
```

### Experiment modes

Set `RUN_MODE` near the top of either entry point.

| Mode | Purpose |
| --- | --- |
| `audit_only` | Audit inputs, grouping and split without model training or test predictions. |
| `manual_seed` | Train and evaluate one seed (`RUN_SEED`). |
| `all_seeds` | Run the five seeds and generate final statistics (default). |
| `final_statistics_only` | Rebuild final statistics from existing artifacts; still requires the dataset and matching split. |

Start with `audit_only`. Review the audit manifests, source identities and similarity pairs. For the full experiment, use `all_seeds`. Keep each experiment's outputs separate; do not mix predictions, hyperparameters or checkpoints from different configurations.

For a separate source-shift experiment, set `PROTOCOL_MODE = 'leave_one_source_out'` and choose `HELDOUT_SOURCE = 'BUS-UCLM'` or `'BUSI'`. Run both directions independently if needed.

## Results

Outputs are stored under `RESULTS_BASE/EXPERIMENT_ID`.

| File or directory | Contents |
| --- | --- |
| `data_audit/` | Input exclusions, similarity candidates, group and split manifests |
| `hpo/`, `best_params/` | Optuna trials and selected hyperparameters |
| `xai_calibration/` | Validation-only calibration records |
| `seed_*/` | Checkpoints, predictions, individual metrics and figures |
| `metrics_mean_sd.csv` | Across-seed mean and standard deviation |
| `metrics_seed_averaged_bootstrap_ci.csv` | Ensemble estimates and group bootstrap intervals |
| `pointing_game_seed_averaged_bootstrap_ci.csv` | Localization estimates and group bootstrap intervals |
| `ensemble_metrics_by_source.csv` | Source-specific ensemble estimates |
| `paired_tests_cluster_permutation_holm.csv` | Paired group tests and adjusted p-values |
| `model_complexity.csv`, `training_time_summary.csv` | Complexity and timing summaries |
| `paper_results/` | Compact CSV tables and PNG figures |

Some inherited output labels in the original pipeline still refer to the earlier IG or image-level protocol. Interpret the active implementation and grouped manifests as authoritative: the final IG method is Gauss-Legendre, and the active inference unit is the group. In particular, `data_audit/corner_parameters.csv` contains legacy descriptions of IG and the inference unit. These strings are retained to preserve executable equivalence with the submitted notebook.

No numerical result is claimed in this README; use the artifacts of the matching completed run. This is research software, not a clinically validated diagnostic system.

## Citation

See `CITATION.cff` for author and software citation information. The previous archived version (1.0.1) listed DOI `10.5281/zenodo.21576972`. Cite the DOI associated with the version actually used; the revised code should receive its own archived release identifier when published.

## License

The code is licensed under the MIT License. See `LICENSE`. Dataset licenses are separate.
