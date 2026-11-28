# Validation record

The local environment used Python 3.11 and the matching PyTorch 2.7.1+cpu / torchvision
0.22.1+cpu wheels. The [README](../README.md) contains the full training, benchmark and
Quick Start command lines.

| Command or check | Observed result |
| --- | --- |
| `python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu` | CPU wheels installed. |
| `python -m pip install -e '.[cifar,tracking,dev]'` and `python -m pip check` | Project and extras installed. Dependency check passed. |
| `make check` | Ruff lint and format checks passed. |
| `make test` | 16 tests passed, 88% statement coverage. |
| `make smoke` | The CPU end-to-end test passed, including deterministic checkpoint resume, folder inference and report export. |
| `python -m build --no-isolation` and `python -m pip install --force-reinstall --no-deps dist/*.whl` | Source distribution and wheel built and the wheel installed. Hydra composed configs from the installed package using `restore-train --cfg job` and `restore-benchmark --cfg job`. |
| Synthetic CLI Quick Start | Both models trained for two epochs, standalone evaluation and the seven-condition benchmark completed, and single-image inference wrote the before/after PNG. |
| CIFAR-10 download, training and benchmark | The official download succeeded. Both networks trained for six epochs. Seven methods were measured on each of seven corruptions over 400 official test images. Both checkpoints also restored the first test example from the CLI. |
| `mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000` | The local health endpoint returned `OK`. |
| Docker CPU build, smoke and mounted training | The final image built successfully, the non-root smoke test passed, and a one-epoch CIFAR-10 run, checkpoint evaluation and inference succeeded with mounted volumes. |
| Git review | Diff and relative links checked. Dataset, checkpoint, environment and local tracking paths are ignored. The scan found no secret signatures among working-tree deliverables. |

The GitHub-hosted workflow is included for the next push or pull request. Local validation
used CPU only. Full-split, multiple-seed, external-image, real-noise and CUDA experiments
remain outside the measured report.
