# HMP prediction: simulating and scoring EEG from a fitted HMP model

EPFL CS-433 Course ML project. Generates synthetic EEG from a fitted HMP `EventModel` 
and scores it against real EEG data.

## Project Overview

This project investigates how accurately a fitted Hidden Multivariate Pattern (HMP) model `EventModel` can reconstruct real electroencephalography (EEG) signals. Specifically, we examine whether the temporal and spatial information extracted by HMP can explain trial-to-trial variability in neural activity, and how different assumptions about the shape of neural events influence reconstruction performance.

HMP is a multivariate method for identifying sequences of underlying neural events in electrophysiological recordings. It estimates the number of events, their trial-specific occurrence times, the spatial distribution of their activity across EEG electrodes (scalp topographies), and the intervals between successive events. Unlike conventional event-related potential (ERP) analysis, which averages EEG responses across trials, HMP captures the temporal variability of neural events at the individual-trial level.

The objective of this project is to evaluate how much of the real EEG signal can be reconstructed using these HMP-derived estimates. We use the fitted HMP model to reconstruct EEG signals by combining the estimated event timings and scalp topographies with temporal waveforms representing individual neural events. The initial reconstruction follows HMP's default assumption of 50 ms half-sine event shapes.

We then investigate whether alternative event representations improve reconstruction accuracy. Using cross-validation, we optimize the width of each event's half-sine and explore other event shapes, learned from the data or similar to evidence accumulation (ramps). Particular attention is given to the final event, which may reflect gradual decision-related activity rather than a short, transient neural response. We also investigate learning each event's shape from the residual EEG, after removing the prediction of the other events.

To understand the contribution of HMP's trial-specific information, we compare the reconstructions against alternative approaches, including ERP-based predictions, shuffled event timings, and least-squares estimation of spatial maps. We additionally investigate combining ERP and HMP predictions to capture both stimulus-locked activity and trial-specific neural events.

Reconstruction performance is evaluated on held-out EEG trials using complementary metrics, including pooled R², event-specific R², correlation, explained variance per trial, and grand-average performance.

Furthermore, in addition of applying the reconstruction methods to real EEG recordings, we evaluated the pipeline using simulated EEG data with known ground-truth event waveforms, scalp topographies, and timings (generated with the tutorial 1 of HMP package). The dataset consisted of 100 trials across 59 electrodes, containing four 50 ms half-sine events with trial-specific latencies. To make the simulations more representative of real recordings, we added phase-scrambled real EEG as background noise.
Having access to the ground truth allowed us to systematically evaluate the reconstruction pipeline, investigate whether cross-validation could recover the underlying event shapes, compare HMP-derived and least-squares scalp maps, and assess the importance of accurate single-trial event timing.

Overall, this project evaluates the predictive capabilities of HMP, tests the assumptions underlying its neural event representations, and investigates whether trial-specific event timing provides information about EEG activity beyond conventional trial-averaged approaches.

- Main Research Question: How well can the output of a fitted HMP model predict EEG data?

- Why it matters: It allows us to assess whether modelling events as 50 ms half-sines is realistic and tests HMP's claim that it captures trial-to-trial variability in EEG activity that is lost through conventional ERP averaging, while evaluating how accurately it can reconstruct realistic EEG signals. The results can guide future improvements to the model and support its use in understanding cognitive processes involved in tasks, alongside traditional analyses of brain activity.

## Setup and Installation

This project requires [Python](https://www.python.org/) and the [HMP Python package](https://hmp.readthedocs.io/), along with the other dependencies listed in `requirements.txt`.

### 1. Install Python and PIP

- Install [Python 3.12](https://www.python.org/) (the version used for this project)
- Install [PIP](https://pip.pypa.io/en/stable/installation/)

### 2. Create and activate a virtual environment (recommended)

**Mac/Linux:**
```bash
python -m venv .venv
source .venv/bin/activate
```

**Windows:**
```bash
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install project dependencies

```bash
pip install -r requirements.txt
```

### 4. Install HMP

The results were obtained with a specific version of HMP. It is installed by `requirements.txt` (step 3) with the line

    git+https://github.com/GWeindel/hmp.git@5b0a66476f309b6adca39d5b3391f0d6c1b860a3

so no separate installation is needed. To install it manually:

    pip install "git+https://github.com/GWeindel/hmp.git@5b0a66476f309b6adca39d5b3391f0d6c1b860a3"

Git must be installed for this to work. Newer versions of HMP may give slightly different results. For more information, see the [official HMP documentation](https://hmp.readthedocs.io/en/latest/).

## Data Availability
The data can be found on the associated [OSF repository](https://osf.io/j6xuv) and on [GitHub](https://github.com/GWeindel/decision-times) (Weindel et al., 2025, see [\[2\]](#references)).

Place the unzipped files in `data/` (not tracked by git).

### Dataset

| Authors | Year | Dataset title | Dataset URL | Database and identifier |
|:---|:---:|:---|:---|:---|
| Weindel G, Borst JP, van Maanen L | 2025 | Decision-making components and times revealed by the single-trial electroencephalogram | [OSF Repository](https://osf.io/j6xuv) | Open Science Framework (OSF), j6xuv |

The data consists of 26 participants performing a perceptual decision task, with the recorded EEG band-pass filtered between 0.01 and 40 Hz. Trials with an RT faster than 100 ms or slower than 3000 ms or in which an electrode exceeded a rejection threshold of 100 μV during the stimulus-response interval were rejected (3.1% of trials were rejected) [\[2\]](#references).The HMP model was fitted on this data by the authors. The HMP output gives, for 28 100 trials pooled over all participants, the probability that each of the 4 events peaks at each of the 761 samples after the stimulus (256 Hz). Each trial is also described by its reaction time, participant and trial number. The EEG of each participant was provided as epochs of about 1 100 trials, with 32 scalp electrodes and 5 auxiliary channels, sampled at 512 Hz from −200 to 3 000 ms around the stimulus.

The simulated dataset was generated with the tutorial 1 of the HMP package (tutorial-1.ipynb)


## Project Structure

The project directory is organized as follows:

```text
EEG_prediction/
├── helper_functions.py        # HMP helper functions from G. Weindel (simulate_from_hmpfit, HalfSine, EvidenceAccumulation)
├── Load_simulated_data.py     # Data loading and preparation of simulated EEG data for reconstruction analysis
├── Least_square.py            # Implements the least-squares method to reconstruct EEG signals from HMP event probabilities
├── Scoring.py                 # Train/test split and all metrics (pooled R², EV per trial, grand average, event windows)
├── cross_validation.py        # Cross-validation of event shapes: half-sine widths, learned shapes, ramps, residual learning
├── event_plots.py             # Visualization of HMP events and event-specific results
├── main_merged_all.ipynb      # Full pipeline on real raw EEG data (model selection, predictions, scoring, paired tests)
├── main_simulated_data.ipynb  # Same fll pipeline on the simulated dataset with realistic EEG noise (model selection, predictions, scoring, paired tests)
├── overview.ipynb             # Provides an overview of the real EEG dataset and the HMP output
├── requirements.txt           # Project dependencies
├── tutorial-1.ipynb           # Tutorial 1 from HMP package used to generate the simulated dataset
├── simulations.py             # Helper functions used in the tutorial-1
├── .gitignore                 # Specifies files and directories that Git should ignore and not track in the repository
└── README.md                  # Project documentation
```

`main_merged_all.ipynb` and `main_simulated_data.ipynb` are guided notebooks: each step is explained in a Markdown cell, followed by its results and interpretation. They contain more detailed results than the report and this README.

## How to reproduce

1. Put the 26 files `<participant>_epo.fif` in `data/` and the HMP fit (`estimates.pkl`, `model.pkl`, provided by G. Weindel) in `data/estimation_files/`.
2. Run `main_merged_all.ipynb` from top to bottom. It fits and scores all models on the same test trials and writes the result tables and figures.
3. For the simulated data, put `dataset_raw.fif` and `dataset_raw_generating_events.npy` in `data_new/` and run `main_simulated_data.ipynb`.
4. `overview.ipynb` (optional) reproduces the exploration of the data.

The full run takes several hours. Results and cross-validation choices are saved after each model (`results_checkpoint.pkl`, `checkpoint.pkl`), so after a crash, re-run sections 1 and 2 and continue from the first model not yet saved. Delete these files to start from scratch.

## Preprocessing

The project uses pre-epoched and pre-processed EEG recordings from the original HMP analysis, provided as participant-specific `.fif` files. 

The existing epoched recordings are loaded using the HMP package (`hmp.io.read_mne_epochs`). During data loading, EEG channels are selected and the sampling frequency is set through the preprocessing arguments. The data was decimated to a sampling frequency of 256 Hz.

No new band-pass filtering, notch filtering, or PCA-based dimensionality reduction is explicitly performed in the main reconstruction notebook. Instead, the analysis builds on the previously prepared EEG recordings and applies additional transformations required for HMP-based reconstruction and model evaluation. 

For the reconstruction analysis, all 32 scalp electrodes are retained. Pre-stimulus activity and samples from trials rejected by HMP are excluded, leaving only valid post-stimulus EEG activity. The analysis focuses on the interval between stimulus onset and the participant's response, excluding samples outside the usable trial duration. For each trial, the latency of each HMP event is defined as the sample with the highest event probability. The epochs are already baseline-corrected, applying an additional baseline correction changed the reconstruction scores by at most 0.004.


Please refer to the [official HMP documentaion on reading your own data](https://hmp.readthedocs.io/en/latest/notebooks/Data_loading.html?utm_source=chatgpt.com)

## Models

We compare several approaches to reconstructing EEG signals from HMP estimates. Each model tests a different assumption about how the EEG signal can be represented, allowing us to assess the contribution of event timing, event shape, spatial maps, and stimulus-locked activity.

### 1. HMP 50 ms (Default)

The baseline HMP reconstruction. Each of the four events is represented by a 50 ms half-sine waveform, scaled by its corresponding scalp map and placed at the event latency estimated by HMP. This provides the reference model for evaluating alternative event shapes.

### 2. HMP Tuned Widths

It uses cross-validation to select the optimal half-sine width separately for each event. The event shapes remain half-sines, but their durations can differ rather than being fixed at 50 ms.

### 3. HMP Learned Shapes

Instead of assuming a half-sine, the time course of each event is estimated from the training EEG. In each training trial, the EEG is projected onto the event's scalp map, which gives the event's amplitude at each sample. These amplitudes are then aligned on the event time and averaged across trials, within a window of ±N samples around the event (N = 10, 25, 50 or 100). Cross-validation then chooses, for each event, between these learned shapes and half-sines of different widths.

### 4. HMP Shapes + Ramps

Extends the candidate shapes considered during cross-validation by including ramp-shaped patterns. These represent gradual increases in activity leading up to an event, allowing us to test whether ramp components improve the reconstruction.

### 5. HMP Residual Learning

Learns each event's shape as in the learned-shapes model, but from the residual EEG, after subtracting the predicted contributions of the other events. The shape is learned either within ±N samples of the event or over the whole interval from the stimulus to the next event. The events are chosen one after the other, so that each event can capture the activity that the other events leave unexplained. Later passes revisit each event, and an event keeps its previous shape unless a new candidate scores higher.

### 6. Least-Squares Maps

Fits the spatial maps associated with each HMP event directly to the training EEG using least squares, rather than using the original HMP-derived maps. The fitted maps are shared across trials for each participant. We evaluate both versions with and without an additional intercept to account for constant signal offsets.

### 7. HMP Learned Shapes + Least-Squares Maps

Combines cross-validated event shapes with spatial maps fitted using least squares. We test this approach with all candidate half-sine widths and with widths restricted to below 300 ms, to examine whether more flexible spatial maps improve reconstruction without capturing overly slow background activity.

### 8. ERP Baseline

Predicts each test trial using the participant's average stimulus-locked EEG response, calculated from the training trials. Unlike HMP, this model does not use trial-specific event timings. It provides a baseline for evaluating whether HMP captures information beyond the average EEG response.

### 9. ERP + HMP

Combines a stimulus-locked Event-Related Potential (ERP) baseline with HMP's trial-specific event predictions. The ERP of the training trials is first subtracted from the EEG, the HMP 
maps and event shapes are then re-estimated on this ERP-free EEG,  and the prediction is the ERP plus the HMP events. 
The ERP captures activity shared across trials, while HMP models additional activity associated with the timing of individual events.

### 10. HMP Shuffled Times (Control)

Uses the same HMP model and event shapes, but assigns each trial the event timings of another trial of the same participant, rescaled to the trial's own response time so that the event order and the response time are preserved.
This control tests whether the original trial-specific HMP timings contribute meaningful information to EEG reconstruction.


## Training and Evaluation

- **Train/test split:** 20 % of the trials are held out as a test set (random split, seed 0) and used once. The same test trials are used for every model.
- **Scalp maps:** averaged per participant over the training trials only, so test trials never enter the maps used to predict them.
- **Cross-validation:** 5 folds on the training trials. The shape of each event is chosen one event at a time, with the other events fixed, and passes over the four events are repeated until no shape changes, with at most 5 passes (3 for the ramps and for residual learning). Selection criterion: pooled R² over all validation samples.
- **Candidate shapes:** half-sines from 20 to 600 ms, learned shapes over ±10, 25, 50 or 100 samples (lags covered by fewer than 20 % of the trials are discarded), ramps of 100–600 ms or starting at the previous event, and shapes learned on residuals.
- **Metrics:** pooled R², pooled correlation, explained variance (EV) per trial, the same scores on the grand average (samples where at least 50 % of the trials are still running), and R² in a window of about the half-width of a 50 ms half-sine (6 samples, i.e. ±23 ms, at  256 Hz for the real data and 12 samples, i.e. ±24 ms, at 500 Hz  for the simulated data).
- **Statistics:** paired t-tests across the 26 participants on the EV per trial and on the pooled R², with a Holm correction (Wilcoxon tests as a check).

## Results
The results were obtained using the following pipeline: **data preparation → model fitting and parameter estimation → EEG signal reconstruction → scoring.**

This section summarises the main results. More detailed results, with the interpretation of each step, are given in the guided notebooks `main_merged_all.ipynb` (real data) and `main_simulated_data.ipynb` (simulated data).

| Model | R² pooled | corr pooled | EV per trial | R² grand avg | EV grand avg | corr grand avg | R² window ev0 | R² window ev1 | R² window ev2 | R² window ev3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HMP 50 ms | 0.0137 | 0.1400 | 0.0384 | -0.2397 | 0.5823 | 0.7686 | 0.0201 | 0.0428 | 0.0479 | 0.0396 |
| HMP tuned widths | 0.0186 | 0.1521 | 0.0095 | 0.6109 | 0.7338 | 0.8742 | 0.0237 | 0.0399 | 0.0421 | 0.0321 |
| HMP learned shapes | 0.0279 | 0.1654 | 0.0454 | 0.5715 | 0.6690 | 0.8294 | 0.0100 | 0.0318 | 0.0350 | 0.0448 |
| HMP shapes + ramps (CV) | 0.0314 | 0.1805 | 0.0293 | 0.5584 | 0.6468 | 0.8541 | **0.0295** | 0.0521 | 0.0572 | 0.0088 |
| HMP residual learning | 0.0344 | 0.1824 | 0.0519 | 0.4913 | 0.6638 | 0.8201 | 0.0174 | 0.0357 | 0.0436 | 0.0449 |
| ERP + HMP learned shapes | 0.0494 | **0.2238** | **0.0690** | 0.8353 | 0.8490 | 0.9755 | 0.0255 | 0.0576 | **0.0683** | 0.0385 |
| HMP shuffled times | -0.0032 | 0.0870 | -0.0462 | 0.3436 | 0.4436 | 0.6852 | -0.1006 | -0.1238 | -0.1811 | 0.0247 |
| ERP (train mean) | 0.0381 | 0.1982 | 0.0447 | **0.9657** | **0.9796** | **0.9908** | -0.0235 | 0.0029 | -0.0453 | 0.0193 |
| HMP 50 ms + intercept | 0.0391 | 0.1936 | 0.0384 | 0.5368 | 0.5823 | 0.7686 | -0.0196 | -0.0041 | 0.0370 | 0.0350 |
| LS maps only (test) | 0.0151 | 0.1413 | 0.0392 | -0.1656 | 0.5654 | 0.7624 | 0.0292 | 0.0533 | 0.0578 | 0.0428 |
| LS maps only (train) | 0.0152 | 0.1448 | 0.0398 | -0.2555 | 0.5676 | 0.7630 | 0.0259 | 0.0551 | 0.0633 | 0.0424 |
| LS maps + intercept (test) | 0.0453 | 0.2065 | 0.0508 | 0.6131 | 0.6596 | 0.8161 | 0.0256 | 0.0480 | 0.0601 | 0.0496 |
| LS maps + intercept (train) | 0.0497 | 0.2173 | 0.0513 | 0.6202 | 0.6632 | 0.8190 | 0.0232 | 0.0506 | 0.0649 | 0.0488 |
| HMP 50 ms (train) | 0.0136 | 0.1430 | 0.0388 | -0.3399 | 0.5798 | 0.7692 | 0.0159 | 0.0444 | 0.0521 | 0.0387 |
| HMP learned + LS | **0.0495** | 0.2160 | 0.0556 | 0.7210 | 0.7597 | 0.8828 | -0.0335 | **0.0577** | 0.0682 | **0.0504** |
| HMP learned + LS (< 300 ms) | 0.0471 | 0.2108 | 0.0525 | 0.7171 | 0.7563 | 0.8901 | -0.0127 | 0.0519 | 0.0642 | 0.0455 |

*Bold: best test score in each column (rows marked "train" excluded).

The pooled R² and the EV per trial are our two main metrics. The EV per trial ignores each trial's offset, so it measures the within-trial variability that HMP claims to explain, whereas the pooled R² also rewards the level of the signal. 
Differences between models are tested across the 26 participants (sections 13.1–13.2 of `main_merged_all.ipynb`).

1. HMP's event times carry information. With shuffled times, the prediction collapses (R² pooled −0.003, EV per trial −0.046), and the real times are better in all 26 participants.
2. Learned shapes beat HMP's default 50 ms half-sine on both metrics (EV +0.007, R² pooled +0.014; better in 23 of 26 participants for both). Wide half-sines or ramps raise the R² pooled but lower the EV per trial (tuned widths: 0.0095; ramps: 0.029): they reproduce slow activity common to all trials, not the trial-by-trial structure.
3. The best model using HMP alone is residual learning (EV 0.052, R² pooled 0.034), significantly better than learned shapes on both metrics.
4. HMP alone does not beat the ERP. Within trials, HMP with learned shapes and the ERP explain about the same variance (EV 0.045 vs 0.045, no significant difference). On the R² pooled, the ERP is better (0.038 vs 0.028, better in 19 of 26 participants).
5. HMP and the ERP are complementary. ERP + HMP is the best model (EV 0.069, R² pooled 0.049): it beats the ERP in all 26 participants and HMP alone in 25 of 26, on both metrics. HMP's trial-specific timing explains variance beyond the average signal.
6. Least-squares maps improve HMP's maps (EV +0.010, 21 of 26 participants), but most of their R² pooled gain comes from the intercept (HMP + intercept alone: 0.014 → 0.039, EV unchanged). ERP + HMP remains better on the EV per trial (24 of 26); on the R² pooled, the two are not significantly different.
7. No overfitting. Train and test scores are almost identical (e.g. LS maps + intercept: EV 0.051 vs 0.051; HMP 50 ms: 0.039 vs 0.038).
8. All absolute scores remain low (EV per trial ≤ 0.07, R² pooled ≤ 0.05): even the best model explains only a small part of the single-trial EEG.

## Key Findings

### 1. Best Prediction

- **Grand-average EEG:** The ERP provides the best prediction (R² = 0.97), as it is itself an average across trials.
- **Single-trial EEG:** ERP + HMP achieves the best prediction, combining the slow activity common to all trials (ERP) with the trial-specific event timing captured by HMP.
- **HMP-only approaches:** Residual learning achieves the best single-trial prediction among HMP-based approaches, reaching performance comparable to the ERP.

### 2. Shape of the Events

Most events are well described by HMP's standard **50 ms half-sine shape**, supporting this assumption. The main exception is the last event before the response, which has a longer learned shape with a sustained level preceding the event.

Explicit ramps did not improve single-trial prediction. Furthermore, the sustained level disappears after removing the ERP, suggesting that it reflects slow stimulus-locked activity rather than an intrinsic property of the event.

**Key takeaway:** The main limitation is not the shape of the events, but the EEG activity that HMP does not model.
### 3. What HMP Captures and What It Misses

| HMP captures | HMP misses |
|:---|:---|
| Trial-by-trial event timing | Slow activity common to all trials |
| Temporal variability across trials | Mean level of each trial |

Stimulus-locked models such as the ERP average out trial-specific event timing. Conversely, HMP does not reproduce the slow activity occurring between events, which the ERP captures. An additional constant is needed to represent the mean level of each trial.

### 4. Real vs. Simulated Data

On simulated data, the pipeline successfully recovers the true event shapes and achieves approximately **90% of the performance ceiling**.

The lower scores on real EEG data therefore suggest that noise and unmodeled activity, rather than a failure of the reconstruction method itself, limit prediction performance.

### 5. Why HMP Alone Does Not Beat the ERP

Although HMP and the ERP explain about as much within-trial variance, they capture different components of the EEG signal:

- **ERP:** Reproduces slow stimulus-locked activity, particularly between events, but fails to capture trial-specific activity around the events.
- **HMP:** Captures trial-specific event-related activity, but predicts little between events.

Their combination consistently improves prediction over either approach alone in almost every participant, demonstrating that these two sources of information are largely complementary.

## Main Takeaway

HMP's single-trial event times carry real information about the EEG, and its default 50\,ms half-sine is a good description of most events. On its own, HMP explains as much within-trial variance as the ERP, and the two combined give the best prediction. The main gap between HMP's predictions and the EEG is slow stimulus-locked activity, which HMP does not model.

## Runtime and Computational Requirements
All experiments were conducted on an Apple Mac equipped with an M5 chip and 24 GB of unified memory.

- Processor: Apple M5
- Memory: 24 GB unified memory
- GPU: Integrated Apple GPU

Execution time: Approximately 5 hours for the complete notebook.

Runtime may vary depending on system workload and available computational resources. For systems with limited computational power, we recommend executing the analysis on a computing cluster.

## Authors and Contributions
- Valeria Gonzalez Perez (valeria.gonzalezperez@epfl.ch): Pre-processing, Synthetic ground-truth EEG simulation, Scoring visualizations, README file, Report (Ethical Risks, References)
- Ella Aeby (ella.aeby@epfl.ch): Pre-processing, Models (HMP learned shapes, HMP residual learning, ERP baseline, ERP + HMP, HMP shuffled times), Models performances visualizations, Statistical analysis, Report (Abstract, Methods, Results, Discussion, Conclusion)
- Clélia Messin-Roizard (clelia.messin-roizard@epfl.ch):  Pre-processing, Models (default, HMP tuned widths,  HMP shapes + ramps, Least-squares maps, HMP learned shapes + least square maps), Model assessment on simulated data set, Report (Introduction, Methods, Results, Discussion, Conclusion)

## References
1. Weindel, G., van Maanen, L., & Borst, J. P. (2024). Trial-by-trial detection of cognitive events in neural time-series. Imaging Neuroscience. <https://doi.org/10.1162/imag_a_00400>
2. Weindel, G., Borst, J. P., & van Maanen, L. (2025). Decision-making components and times revealed by the single-trial electroencephalogram. eLife. <https://doi.org/10.7554/eLife.108049>
3. HMP package: [GitHub Repository](https://github.com/GWeindel/hmp)  & [latest API version](https://hmp.readthedocs.io/en/latest/)
4. Libraries: MNE-Python, xarray, NumPy, SciPy, scikit-learn, pandas, matplotlib, seaborn (versions in `requirements.txt`).
