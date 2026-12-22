<p align="center">
  <img src="docs/static/images/robot.jpg" height="380" alt="The five-segment cable-driven flexible manipulator with its pulley and servo drive">
  &nbsp;
  <img src="docs/static/images/bending.jpg" height="380" alt="The manipulator bending under cable actuation">
  <br>
  <sub>The five-segment cable-driven flexible manipulator, at rest and bending under cable actuation</sub>
</p>

<h1 align="center">Data-Driven Kinematic Modelling of Cable-Driven Flexible Manipulators</h1>

<p align="center">Indian Control Conference (ICC) 2027</p>

<h3 align="center">Shrikant Salvi<sup>1,2</sup>,&nbsp; Anurag Shetye<sup>1</sup>,&nbsp; Vaibhav Narwane<sup>2</sup>,&nbsp; Arpita Sinha<sup>1</sup></h3>

<p align="center">
  <sup>1</sup>Centre for Systems and Control, Indian Institute of Technology Bombay<br>
  <sup>2</sup>Department of Mechanical Engineering, K. J. Somaiya College of Engineering
</p>

<p align="center">
  <a href="https://orionop.github.io/cable-driven-manipulator-kinematics/">Project page</a>
  &nbsp;·&nbsp;
  <a href="https://orionop.github.io/cable-driven-manipulator-kinematics/static/papers/icc2027-cable-driven-flexible-manipulators.pdf">Paper</a>
  &nbsp;·&nbsp;
  <a href="#results">Results</a>
  &nbsp;·&nbsp;
  <a href="#setup">Setup</a>
  &nbsp;·&nbsp;
  <a href="#reproducing-the-paper">Reproducing the paper</a>
  &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
  &nbsp;·&nbsp;
  <a href="#license">License</a>
</p>

Code, data and trained models for learning the forward and inverse kinematics
of a five-segment cable-driven flexible manipulator from motion capture.
This repository contains only what produces the results in the paper.

## Overview

The manipulator has five 3D-printed segments and four cables (A, B, C, D)
driven in antagonistic pairs by two servo pulleys. Tip pose is recorded with
a 15-camera Qualisys motion-capture system at 100 Hz.

- **Forward kinematics (FK):** a two-layer LSTM maps the last 5 actuation
  frames (0.25 s at 20 Hz) to the tip position and orientation.
- **Inverse kinematics (IK):** a Mixture Density Network with K = 16 Gaussian
  components maps the current and previous pose and the previous actuation
  to the four cable actuations.
- Orientation uses the continuous 6D rotation representation; each model is an
  ensemble of five networks (seeds 42, 7, 13, 99, 2024).
- Testing uses two held-out diagonal trajectories, `A+B(+) & C+D(-)` and
  `A+D(-) & B+C(+)`, that were never seen in training (1,398 test sequences).

## Results

| FK model (tip position error) | Mean | Median | p90 |
|---|---|---|---|
| **LSTM ensemble (Proposed)** | **18.0 mm** | **9.1 mm** | **42.4 mm** |
| Memoryless MLP | 23.0 mm | 12.9 mm | 52.6 mm |
| Constant curvature (PCC) | 26.5 mm | 20.4 mm | 53.4 mm |

| IK model (actuation error, mm) | A | B | C | D | Mean |
|---|---|---|---|---|---|
| **MDN ensemble, K = 16 (Proposed)** | **6.02** | 4.37 | 6.01 | 7.99 | **6.10** |
| Damped least squares | 11.00 | **4.13** | **2.18** | **7.97** | 6.32 |
| Jacobian pseudo-inverse | 77.66 | 85.07 | 87.33 | 82.45 | 83.13 |

Feeding IK outputs back through FK gives 18.02 mm, the same as FK alone
(18.03 mm). Inference takes 0.93 ms (FK) and 0.42 ms (IK) per frame for the
five-model ensembles on an Apple M3 Pro CPU.

## Repository layout

```
paper/        camera-ready LaTeX source, PDF and figures
pipeline/     data processing, training, baselines and evaluation (PyTorch)
  camera_ready/   hyperparameter selection, K = 16 results, history analysis,
                  timing and the workspace figure
data/raw/     raw Qualisys recordings used by the pipeline
hardware/     servo calibration (needs the Qualisys qtm SDK) and the
              Arduino joystick sketch used to record the data
docs/         project page
```

### Data

`data/raw/Qualisys_FullNFinalData/` holds the eight recorded trajectories
(two single-pair motions per cable pair and four diagonal combinations), and
`data/raw/FlexBot_NEW_String_Combo/` the re-recorded single-pair cases. For
each trajectory, `*.csv` holds the marker positions and `*_6D.csv` the
rigid-body (6-DoF) tip pose.

### Trained models

| Files | Model |
|---|---|
| `pipeline/forward_lstm_{seed}.pt` | FK LSTM, window 5 (paper model) |
| `pipeline/camera_ready/inverse_mdn_acthist_K16_{seed}.pt` | IK MDN, K = 16 (paper model) |
| `pipeline/inverse_mdn_acthist_{seed}.pt`, `camera_ready/inverse_mdn_acthist_K4_{seed}.pt` | IK MDN with K = 8 and K = 4, used for selecting K |
| `pipeline/camera_ready/forward_lstm_W{10,20}_{seed}.pt` | FK LSTM with windows 10 and 20, used for selecting the window |

The normalisation files (`norm_pos_lstm.npy`, `norm_X_mdn_acthist.npy`,
`actuation_scaler_new.npy`) and the processed table `robot_data_new.csv` are
included, so every evaluation runs without retraining.

## Setup

Tested with Python 3.9.

```bash
pip install -r requirements.txt
```

## Reproducing the paper

All commands run from `pipeline/`. Steps 1 to 4 retrain; the trained models
are already included, so steps 5 to 10 can be run directly.

| Step | Command | Produces | Paper |
|---|---|---|---|
| 1 | `python DataPipeline_New.py` | `robot_data_new.csv`, `actuation_scaler_new.npy` | training and test data |
| 2 | `python Train_ForwardNN_LSTM.py` | `forward_lstm_{seed}.pt`, `norm_pos_lstm.npy` | FK ensemble |
| 3 | `python Train_InverseNN_MDN_ActHist.py` | `inverse_mdn_acthist_{seed}.pt` (K = 8) | IK candidate |
| 4 | `python camera_ready/select_hparams.py` | `camera_ready/select_hparams.json`, K = 4 / 16 and window 10 / 20 models | K = 16 and window 5, chosen on validation data |
| 5 | `python camera_ready/k16_recompute.py` | `camera_ready/k16_recompute.json` | Table II (MDN row), IK→FK round trip |
| 6 | `python Train_MLP_Baseline.py` | printed results | Table I (MLP row) |
| 7 | `python Baseline_PCC.py` | `pcc_baseline.json` | Table I (PCC row) |
| 8 | `python Baseline_JacobianIK.py` and `python Baseline_JacobianIK_DLS.py` | `jacobian_baseline.json`, `jacobian_dls_baseline.json` | Table II (baseline rows) |
| 9 | `python camera_ready/hysteresis.py` | `camera_ready/hysteresis.json` | Table III, history dependence |
| 10 | `python camera_ready/ensemble_timing.py` | `camera_ready/ensemble_timing.json` | inference times |
| 11 | `python camera_ready/fig_workspace.py` | `paper/figures/fig-workspace-v2.{pdf,png}` | Fig. 5 |

The outputs of every step are included in the repository.

## Citation

```bibtex
@inproceedings{salvi2027flexible,
  author    = {Salvi, Shrikant and Shetye, Anurag and Narwane, Vaibhav and Sinha, Arpita},
  title     = {Data-Driven Kinematic Modelling of Cable-Driven Flexible Manipulators},
  booktitle = {Indian Control Conference (ICC)},
  year      = {2027}
}
```

## Acknowledgments

The authors gratefully acknowledge the late Prof. Anirban Guha (Department of
Mechanical Engineering, IIT Bombay), whose vision and foundational efforts
were instrumental in initiating this research, and the members of the
Autonomous Robots and Multi-robot Systems (ARMS) Laboratory, IIT Bombay, for
their support during data collection and experiments.

## License

MIT, see `LICENSE`. It covers the code and the trained models, not the recordings in `data/raw/`.
