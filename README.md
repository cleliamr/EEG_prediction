# HMP prediction: simulating and scoring EEG from a fitted HMP model

EPFL CS-433 Course ML project. Generates synthetic EEG from a fitted HMP `EventModel`
(HalfSine case) and scores it against real EEG data.

## Project Overview

This project investigates how accurately a fitted Hidden Multivariate Pattern (HMP) model `EventModel` can reconstruct real electroencephalography (EEG) signals. Specifically, we examine whether the temporal and spatial information extracted by HMP can explain trial-to-trial variability in neural activity, and how different assumptions about the shape of neural events influence reconstruction performance.

HMP is a multivariate method for identifying sequences of underlying neural events in electrophysiological recordings. It estimates the number of events, their trial-specific occurrence times, the spatial distribution of their activity across EEG electrodes (scalp topographies), and the intervals between successive events. Unlike conventional event-related potential (ERP) analysis, which averages EEG responses across trials, HMP captures the temporal variability of neural events at the individual-trial level.

The objective of this project is to evaluate how much of the real EEG signal can be reconstructed using these HMP-derived estimates. We use the fitted HMP model to generate synthetic EEG by combining the estimated event timings and scalp topographies with temporal waveforms representing individual neural events. The initial reconstruction follows HMP's default assumption of 50 ms half-sine event shapes.

We then investigate whether alternative event representations improve reconstruction accuracy. Using cross-validation, we optimize the duration of individual events and explore data-driven event shapes, including half-sines and accumulation ramps. Particular attention is given to the final event, which may reflect gradual decision-related activity rather than a short, transient neural response. We also investigate learning event shapes from residual EEG activity after accounting for other events.

To understand the contribution of HMP's trial-specific information, we compare the reconstructions against alternative approaches, including ERP-based predictions, shuffled event timings, and least-squares estimation of spatial maps. We additionally investigate combining ERP and HMP predictions to capture both stimulus-locked activity and trial-specific neural events.

Reconstruction performance is evaluated on held-out EEG trials using complementary metrics, including pooled (R^2\), event-specific \(R^2\), correlation, explained variance per trial, and grand-average performance.

Overall, this project evaluates the predictive capabilities of HMP, tests the assumptions underlying its neural event representations, and investigates whether trial-specific event timing provides information about EEG activity beyond conventional trial-averaged approaches.

- Main Research Question: How well can data from a fitted HMP model predict EEG data?
- Why it matters: It tests HMP's claim that it captures trial-to-trial variability in EEG activity that is lost through conventional ERP averaging, while evaluating how accurately it can reconstruct realistic EEG signals. By evaluating how accurately HMP reconstructs EEG signals, our findings can guide future improvements to the model and support its use in understanding cognitive processes involved in tasks, alongside traditional analyses of brain activity.


## Setup and Installation
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt


## Setup and Requirements

### 1. Clone the repository
```bash
git clone <repository-url>
cd <repository-name>
```

### 2. Create and activate a virtual environment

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

### 3. Install dependencies
```bash
pip install -r requirements.txt
```


This project requires Python and the HMP Python package.

- Step 1. **Install [Python](https://www.python.org/).**
- Step 2. **Install [PIP](https://pip.pypa.io/en/stable/installation/)**, as it is used to install Python packages.
- Step 3. **Create and activate a virtual environment** (recommended).
- Step 4. **Install HMP** by following the [official HMP installation guide](https://hmp.readthedocs.io/en/latest/installation.html).

Commands to run:
```bash
# Clone the HMP repository
git clone https://github.com/gweindel/hmp.git

# Switch to the development branch (optional)
cd hmp
git switch devel

# Install HMP
pip install -e .
```

For additional information about the HMP package, refer to the [official HMP website](https://hmp.readthedocs.io/en/latest/) and [official HMP GitHub repository](https://github.com/GWeindel/hmp).



## Setup and Requirements

This project requires Python and the [HMP Python package](https://hmp.readthedocs.io/), along with the other dependencies listed in `requirements.txt`.

### 1. Install Python and PIP

- Install [Python](https://www.python.org/)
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

Follow the [official HMP installation guide](https://hmp.readthedocs.io/en/latest/installation.html).

Alternatively, install HMP directly from the [official HMP GitHub repository](https://github.com/GWeindel/hmp):

```bash
git clone https://github.com/gweindel/hmp.git
cd hmp

# Switch to the development branch (optional)
git switch devel

# Install HMP
pip install -e .
```

For additional information about the HMP package, refer to the [official HMP website](https://hmp.readthedocs.io/en/latest/) 

## Data Availability

The data can be found on the associated [OSF](https://osf.io/j6xuv) and [Github](https://github.com/GWeindel/decision-times), copy archived at (Weindel, 2025)[\[2\]](#references)

Place the unzipped files in `data/` (not tracked by git).

### Dataset

| Authors | Year | Dataset title | Dataset URL | Database and identifier |
|:---|:---:|:---|:---|:---|
| Weindel G, Borst JP, van Maanen L | 2025 | Decision-making components and times revealed by the single-trial electroencephalogram | [OSF Repository](https://osf.io/j6xuv) | Open Science Framework (OSF), j6xuv |

The data consists of 26 participants performing a perceptural decision task, with the recorded EEG band-passed filtered between 0.01 and 40 Hz. Trials with an RT faster than 100 ms or slower than 3000 ms or in which an electrode exceeded a rejection threshold of 100 μV during the stimulus-response interval were rejected (3.1% of trials were rejected [\[2\]](#references).The HMP model was fitted on this data by the authors. The HMP output gives, for 28 100 trials pooled over all participants, the probability that each of the 4 events peaks at each of the 761 samples after the stimulus (256 Hz). Each trial is also described by its reaction time, participant and trial number. The EEG of each participant was provided as epochs of about 1 100 trials, with 32 scalp electrodes and 5 auxiliary channels, sampled at 512 Hz from −200 to 3 000 ms around the stimulus.


## Project Structure

The project directory is organized as follows:

```text
EEG_prediction/
├── helper_functions.py        # Data loading function and submission file creation
├── Scoring.py                 # Evaluation metrics for comparing reconstructed and real EEG signals
├── accumulation_simulation.py # Simulation of evidence accumulation processes
├── cross_validation.py        # Cross-validation for optimizing event-specific pattern widths
├── cross_validation_shapes.py # Cross-validation to evaluate alternative event shapes
├── eeg_utils.py               # Utility functions for EEG data processing and handling
├── event_plots.py             # Visualization of HMP events and event-specific results
├── ramp_shapes.py             # Alternative ramp-shaped event templates for HMP
├── main_merged_all.ipynb      # Full pipeline on real raw EEG data (model selection, predictions, scoring)
├── main_simulated_data.ipynb  # Full pipeline on simulated data with realistic EEG noise (model selection, predictions, scoring)
├── main_simulated_noiseless_data.ipynb  # Full pipeline on simulated clean noiseless data (model selection, predictions, scoring)
├── requirements.txt          # Project dependencies
└── README.md                 # Project documentation

```
## Preprocessing

The project uses pre-epoched and pre-processed EEG recordings from the original HMP analysis, provided as participant-specific `.fif` files. 

The existing epoched recordings are loaded using the HMP package (`hmp.io.read_mne_epochs`). During data loading, EEG channels are selected and the sampling frequency is set through the preprocessing arguments. The returned sampling frequency is 256 Hz.

For the reconstruction analysis, pre-stimulus samples are removed, retaining only post-stimulus EEG activity. The analysis focuses on the interval between stimulus onset and the participant's response, excluding invalid samples outside the usable trial duration.

No new band-pass filtering, notch filtering, or PCA-based dimensionality reduction is explicitly performed in the main reconstruction notebook. Instead, the analysis builds on the previously prepared EEG recordings and applies additional transformations required for HMP-based reconstruction and model evaluation.

Please refer to the [official HMP documentaion on reading your own data](https://hmp.readthedocs.io/en/latest/notebooks/Data_loading.html?utm_source=chatgpt.com)

## Models

We compare several approaches to reconstructing EEG signals from HMP estimates. Each model tests a different assumption about how the EEG signal can be represented, allowing us to assess the contribution of event timing, event shape, spatial maps, and stimulus-locked activity.

### 1. HMP 50 ms (Default)

The baseline HMP reconstruction. Each of the four events is represented by a 50 ms half-sine waveform, scaled by its corresponding scalp map and placed at the event latency estimated by HMP. This provides the reference model for evaluating alternative event shapes.

### 2. HMP Tuned Widths

Uses cross-validation to select the optimal half-sine width separately for each event. The event shapes remain half-sines, but their durations can differ rather than being fixed at 50 ms.

### 3. HMP Learned Shapes

Uses cross-validation to select event-specific shapes from a set of candidate half-sines and data-driven shapes learned from the training EEG. This tests whether more flexible event shapes improve reconstruction compared with the default half-sine assumption.

### 4. HMP Shapes + Ramps

Extends the candidate shapes considered during cross-validation by including ramp-shaped patterns. These represent gradual increases in activity leading up to an event, allowing us to test whether ramp components improve the reconstruction.

### 5. HMP Residual Learning

Learns each event's shape from the residual EEG after subtracting the predicted contributions of the other events. This aims to isolate the contribution of individual events when estimating their temporal patterns.

### 6. ERP + HMP

Combines a stimulus-locked Event-Related Potential (ERP) baseline with HMP's trial-specific event predictions. The ERP captures activity shared across trials, while HMP models additional activity associated with the timing of individual events.

### 7. HMP Shuffled Times (Control)

Uses the same HMP model and event shapes, but assigns each trial event timings from another trial of the same participant. This control tests whether the original trial-specific HMP timings contribute meaningful information to EEG reconstruction.

### 8. ERP Baseline

Predicts each test trial using the participant's average stimulus-locked EEG response, calculated from the training trials. Unlike HMP, this model does not use trial-specific event timings. It provides a baseline for evaluating whether HMP captures information beyond the average EEG response.

### 9. Least-Squares Maps

Fits the spatial maps associated with each HMP event directly to the training EEG using least squares, rather than using the original HMP-derived maps. The fitted maps are shared across trials for each participant. We evaluate both versions with and without an additional intercept to account for constant signal offsets.

### 10. HMP Learned Shapes + Least-Squares Maps

Combines cross-validated event shapes with spatial maps fitted using least squares. We test this approach with all candidate half-sine widths and with widths restricted to below 300 ms, to examine whether more flexible spatial maps improve reconstruction without capturing overly slow background activity.


## Results
(steps: data prep -> fit -> simulate -> score)

## Findings

## Runtime and Computational Requirements
All experiments were conducted on an Apple Mac equipped with an M5 chip and 24 GB of unified memory.

- Processor: Apple M5
- Memory: 24 GB unified memory
- GPU: Integrated Apple GPU

Execution time: Approximately 2 hours for the complete notebook.

Runtime may vary depending on system workload and available computational resources.

## Authors and Contributions
- Valeria Gonzalez Perez: clean noiseless data simulation, visualizations, README file, Report ()
- Ella Aeby: Residual Learning YAY, Report (Methods)
- Clelia Messin-Roizard: simulated data simulation, Report (Introduction)

## References
1. Weindel, G., van Maanen, L., & Borst, J. P. (2024). Trial-by-trial detection of cognitive events in neural time-series. Imaging Neuroscience. <https://doi.org/10.1162/imag_a_00400>
2. Weindel, G., Borst, J. P., & van Maanen, L. (2025). Decision-making components and times revealed by the single-trial electroencephalogram. eLife. <https://doi.org/10.7554/eLife.108049>
3. HMP package: [GitHub Repository](https://github.com/GWeindel/hmp)  & [latest API version](https://hmp.readthedocs.io/en/latest/) 
