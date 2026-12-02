# Federated Learning for Pneumonia Detection from Chest X-rays

M.Tech project (Artificial Intelligence, IIT Jodhpur, 2024) by **Chandni Kulshrestha**.

Hospitals cannot easily pool patient images to train diagnostic models, because of privacy rules. This project trains a pneumonia classifier with **federated learning**: each client (a hospital, or the mobile app on a device) trains the shared model on its own X-rays and sends back only model weights. A central server combines the updates with **Federated Averaging (FedAvg)**, so raw images never leave the client.

The project has two parts:

- **This repository**: model training, the federated server (Flask API), evaluation and measurement scripts.
- **[mtp-fl-frontend](https://github.com/ckz2011/mtp-fl-frontend)**: an Expo / React Native app that sends X-rays to the server for prediction and shows the state of federated training. `tfjs_model/` holds a TensorFlow.js conversion of the model, prepared for on-device inference.

![System overview](images/system_design.png)

## What is in the repository

```
fl_disease/
  config.py      settings from environment variables
  data.py        image preprocessing and tf.data loading with augmentation
  model.py       VGG16 transfer-learning model and a baseline CNN
  federated.py   FedAvg aggregation and IID / label-skewed client partitioning
  api.py         Flask server: prediction + federated rounds
  energy.py      latency and energy measurement (RAPL / CodeCarbon)
scripts/
  train_central.py            centralised training baseline
  simulate_fl.py              multi-client federated simulation on one machine
  fl_client.py                example client talking to the server over HTTP
  evaluate.py                 precision / recall / F1 on several datasets
  measure_inference_energy.py latency and energy per prediction
  plot_metrics.py, plot_model.py
tests/                        unit and API tests (run in GitHub Actions)
tfjs_model/                   TensorFlow.js conversion of the model (for on-device inference)
```

## Model

The main model uses a VGG16 backbone pre-trained on ImageNet, frozen, with a dense classification head (512 units, dropout 0.5, sigmoid output). A smaller CNN trained from scratch is included as a baseline. Inputs are 224×224 RGB images. Grayscale X-rays are converted to three channels. Training uses rotation, shift, zoom and horizontal-flip augmentation.

![Model architecture](images/model_architecture.png)

## Federated learning

Each round:

1. Clients download the current global weights (`GET /federated/weights`).
2. Each client trains locally and uploads its weights and number of training images (`POST /federated/update`).
3. When enough updates have arrived, the server computes the sample-weighted average (FedAvg) and saves the new global model (`POST /federated/aggregate`).

The server checks that every update matches the model's tensor shapes before accepting it. `scripts/simulate_fl.py` runs the same procedure on one machine. It splits the training set across simulated hospitals, either evenly (IID) or with label skew drawn from a Dirichlet distribution, which is closer to how real hospitals differ.

## Results

Results from the M.Tech project (VGG16 transfer model, trained on the Kaggle chest X-ray pneumonia training set):

![Performance metrics by dataset](images/performance_metrics_by_variant.png)

| Dataset | Images | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Variant 1 (training set) | 5216 | 1.00 | 0.85 | 0.92 |
| Variant 2 (validation set) | 16 | 0.88 | 0.88 | 0.88 |
| Variant 3 | 561 | 0.50 | 0.78 | 0.61 |
| Variant 4 | 662 | 0.60 | 0.77 | 0.67 |
| Variant 5 | 164 | 0.86 | 0.75 | 0.80 |
| Variant 6 | 622 | 0.66 | 0.73 | 0.69 |

Variants 3–6 are external datasets that the model did not see during training. The drop in precision on them shows the domain shift between hospitals that motivates federated training on more diverse data.

## Getting started

Requires Python 3.10 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest                                   # runs the test suite
```

Download the [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) dataset and point the scripts at it:

```bash
export FL_TRAIN_DIR=data/chest_xray/train
export FL_VAL_DIR=data/chest_xray/val
export FL_MODEL_PATH=models/pneumonia_model.keras

python scripts/train_central.py --epochs 5                         # central baseline
python scripts/simulate_fl.py --clients 4 --rounds 10 --non-iid    # federated simulation
python scripts/evaluate.py data/chest_xray/test --out results/test.csv
python scripts/measure_inference_energy.py --batch-sizes 1 8 32
```

Run the server (used by the mobile app):

```bash
python app.py        # listens on 0.0.0.0:5002 by default
curl -F file=@xray.png http://localhost:5002/predict
```

### Configuration

| Variable | Default | Meaning |
|---|---|---|
| `FL_TRAIN_DIR`, `FL_VAL_DIR` | — | dataset folders with `NORMAL/` and `PNEUMONIA/` sub-folders |
| `FL_MODEL_PATH` | `models/pneumonia_model.keras` | where the global model is loaded from and saved to |
| `FL_ARCH` | `vgg16` | `vgg16` or `cnn` |
| `FL_MIN_CLIENTS` | `2` | client updates required before a round can be aggregated |
| `FL_BATCH_SIZE`, `FL_LR` | `32`, `1e-4` | training settings |
| `FL_HOST`, `FL_PORT` | `0.0.0.0`, `5002` | API address |

## API

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/health` | — | status, current round, pending updates |
| POST | `/predict` | form field `file` (PNG/JPEG) | `result`, `confidence` (%) |
| GET | `/federated/weights` | — | global weights (`.npz`) |
| POST | `/federated/update` | form fields `weights` (`.npz`), `num_samples`, `client_id` | 202 when queued |
| POST | `/update_weights` | JSON `{"weights": [...], "num_samples": n}` | 202 when queued |
| POST | `/federated/aggregate` | `?force=1` to aggregate below the minimum | new round number |

## Energy measurement

`scripts/measure_inference_energy.py` reports latency and energy per image for both architectures and several batch sizes. On Linux with readable RAPL counters the energy comes from the CPU's hardware energy counters. Otherwise it is a CodeCarbon estimate (if installed), or latency only. The CSV records which source was used.

## Other datasets

See [docs/datasets.md](docs/datasets.md) for public chest X-ray datasets that can be used for further evaluation.

## Changelog

- **Nov 2024**: M.Tech project. VGG16 model, Flask prediction API, mobile app, TensorFlow.js model conversion, evaluation on six datasets.
- **Dec 2026**: refactored into a package; implemented FedAvg and the federated server endpoints (the earlier weight-update endpoint was a placeholder); tf.data pipeline; evaluation, simulation and energy-measurement scripts; tests and CI.

> For research and education only. Not a medical device.
