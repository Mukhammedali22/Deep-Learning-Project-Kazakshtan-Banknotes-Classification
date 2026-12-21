# Can you trust your model outside the lab?

Classification of Kazakhstani tenge (7 coins, 4 banknotes) trained on public photos and tested on my own phone photos.

| Model | val macro-F1 | phone test macro-F1 |
|---|---|---|
| CNN from scratch | 0.948 ± 0.009 | 0.259 ± 0.014 |
| ResNet-18 (fine-tuned) | 0.994 ± 0.002 | 0.576 ± 0.031 |
| *post-hoc:* ResNet-18, v2 (generated backgrounds) | 0.993 ± 0.002 | 0.732 ± 0.015 |
| *post-hoc:* MobileNetV3-Large | 0.987 ± 0.002 | 0.504 ± 0.033 |

Banknotes are recognised on the phone test; most coins are not. The two post-hoc rows were chosen after analysing the test errors of the first run (no model is trained on the test photos), so they are not an independent check and the first two rows remain the main result. Details: [report.pdf](report.pdf).

## Try the model

```bash
pip install -r requirements.txt
python predict.py data/phone_test/1000_tenge/1000_tenge_001.jpg        # v2 model (default)
python predict.py --v1 data/phone_test/1000_tenge/1000_tenge_001.jpg   # main run
```

Trained weights (ResNet-18, 45 MB each, best seed by validation): [v1, main run](checkpoints/finetune_seed2026.pt) and [v2, generated backgrounds](checkpoints_v2/finetune_seed2026.pt). A visual demo is in [demo.ipynb](demo.ipynb); set `VERSION` in its first cell (default v2).

`requirements.txt` pins the versions used (Python 3.13). For an NVIDIA GPU install the CUDA build of `torch` and `torchvision`.

## Recompute the metrics from the saved predictions

```bash
python run.py metrics
```

This needs neither the public datasets nor the other checkpoints: it reads `results/preds_*.csv` (phone test) and `results/valpreds_*.csv` (validation).

## Retrain from scratch

1. Download the two public datasets and put them in the project root, in folders `Kazakh Banknote Image Dataset (KBID)` and `Kazakhstan_Banknotes_Dataset`. They are not redistributed here. Sources:
   - Kazakh Banknote Image Dataset (KBID): <https://data.mendeley.com/datasets/gyw87k93yb/1>, paper <https://doi.org/10.1016/j.dib.2024.110076>
   - Dataset of Kazakhstan Banknotes with Annotations: <https://data.mendeley.com/datasets/dny3dgvvw8/1>, paper <https://doi.org/10.1016/j.dib.2026.112634>
2. `python build_dataset.py` builds `data/public` (train and validation).
3. `python run.py all` checks for leakage, trains every run without a checkpoint and evaluates. The committed `results/experiment_log.csv` lists the original runs; delete `results/` and `checkpoints/` to start over.

[project.ipynb](project.ipynb) runs the same steps with explanations.

## Contents

| Path | What it is |
|---|---|
| `kzt/config.py` | all settings |
| `kzt/` | data, training and evaluation code |
| `data/phone_test/` | my own test set, 212 photos, committed before training, metadata removed |
| `results/` | experiment log, saved predictions, figures, error causes |
| `report.md`, `report.pdf` | report |
| `results_v2/` | v2 experiment: log, predictions, figures, error causes (`KZT_RUN=v2 python run.py all`; needs the web photos, which are not in the repository) |
| `synth.py`, `mobilenet.py` | v2 data generator; MobileNet run (summary in `results/mobilenet_summary.txt`) |
