# FedNeRF-Privacy3D

## Federated Neural Radiance Fields for Privacy-Preserving 3D Scene Reconstruction

---

## Overview

FedNeRF-Privacy3D is a research-oriented implementation of Federated Neural Radiance Fields (FedNeRF) for privacy-preserving 3D scene reconstruction.

Instead of sharing raw images captured by multiple cameras, each client trains a local Tiny-NeRF model and shares only privacy-preserving model parameters.

The server aggregates these parameters using Federated Averaging (FedAvg) to build a global NeRF capable of reconstructing the scene while preserving data privacy.

---

## Features

- Hybrid Tiny-NeRF
- Federated Learning (FedAvg)
- Gradient Clipping
- Gaussian Noise Privacy
- Novel View Synthesis
- PSNR, SSIM, LPIPS Evaluation
- Google Colab Training
- VS Code Development
- Research-quality Modular Code

---

## Project Structure

```
FedNeRF_Privacy3D/

├── notebooks/
├── src/
├── datasets/
├── checkpoints/
├── outputs/
├── logs/
├── docs/
└── tests/
```

---

## Current Progress

- [x] Module 1 – Environment Setup
- [x] Module 2 – Dataset Management
- [x] Module 3 – Dataset Loader
- [x] Module 4 – Camera Mathematics
- [x] Module 5 – Ray Generation
- [x] Module 6 – Positional Encoding
- [x] Module 7 – Hybrid Tiny-NeRF
- [x] Module 8 – Local Training
- [x] Module 9 – Federated Learning
- [x] Module 10 – Privacy Module
- [x] Module 11 – Global Reconstruction
- [x] Module 12 – Evaluation
- [x] Module 13 – Experiments
- [x] Module 14 – Final Demonstration

## Paper / Submission Readiness

- IEEE paper template: [paper/ieee_paper_template.tex](paper/ieee_paper_template.tex)
- GPU-friendly entry point: [src/core/gpu_ready_train.py](src/core/gpu_ready_train.py)
- Lightweight run command:
  - `f:/Major_Project/FedNeRF_Privacy3D/.venv/Scripts/python.exe run_experiment.py`

---

## Author

Engineering Final Year Major Project

Open Source Educational Implementation