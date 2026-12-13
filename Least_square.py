"""Least_square.py
================

Least-squares fit of the event scalp maps for HMP-based EEG prediction.

HMP says that the EEG of one trial is a sum of short "bumps" (half-sines), one
per event, each placed at the event's estimated time. Each bump is spread over
the electrodes with a scalp map (the "weights" of the event):

    EEG[channel c, time t]  ~  sum over events e of  W[e, c] * T_e(t)  (+ b[c])

    T_e(t) : the bump of event e, placed at that trial's event time
             (0 everywhere else). It is the same for all electrodes.
    W[e, c]: how strongly event e shows up on electrode c.
    b[c]   : optional intercept (constant level of electrode c).

The HMP maps (`weights`) are averages of the participants' own data. Here we
instead LEARN the maps by least squares, one map per (participant, event,
electrode), shared by all trials of that participant:

    1. Split the trials into a training set and a test set.
    2. Build T_e(t) for every trial (reusing the simulation code).
    3. Find W (and optionally b) that minimise the squared error on the
       training trials. The model is linear, so this is ordinary least squares.
    4. Predict the EEG of all trials.
    5. Score the prediction on the held-out test trials.

This file is used for the least-squares models with FIXED templates (e.g. the
50 ms half-sine, with or without intercept). Least squares combined with learned
shapes is done in cross_validation_shapes.py (EventShapeCV(..., maps="lstsq")).

CONTENTS
--------
1. Event bumps           event_traces
2. Least-squares fit     fit_weights, fit_weights_per_participant
3. Prediction            predict_least_square, only (keep the test trials only)
4. Main entry point      run_least_squares_participants
5. Notebook helpers      add_train_intercept, level_check

Function called to run model:  run_least_squares_participants(..., fit_intercept=True/False)

EXPECTED INPUT FORMAT
---------------------
epoch_data : xarray Dataset, variable 'data', dims
             (recording, epoch, channel, sample). Trials that HMP did not use,
             and samples after each trial's RT, must already be NaN.
weights    : DataArray (channel, trial, event), from hmp.utils.event_channels.
             Only its shape is used here; the values are overwritten.
times      : DataArray (trial, event+1), from hmp.utils.event_times(add_rt=True).
template_dict : {event index: HalfSine(...)} as used in simulate_from_hmpfit.

Units: EEG is stored in volts (values ~1e-6). We convert to microvolts so the
weights are readable. R2 does not change when the data is rescaled.
"""

import numpy as np
import xarray as xr

from helper_functions import simulate_from_hmpfit
from Scoring import split_trials


UV = 1e6  # volts -> microvolts


# =============================================================================
# 1. Event bumps: T_e(t) for every event and every trial
# =============================================================================
def event_traces(epoch_data, weights, times, template_dict):
    """Return T_e(t) for every event and every trial.

    How: `simulate_from_hmpfit` already knows how to place a half-sine at an
    event time, including the clipping at sample 0 and at the RT. We call it
    once per event with weights equal to 1 on electrode 0 and 0 everywhere
    else, so that the simulated signal on electrode 0 IS the bump T_e(t).
    All electrodes share the same bump, so one electrode is enough.

    Returns
    -------
    DataArray with dims (event, recording, epoch, sample). NaN wherever
    epoch_data is NaN (unused trials, samples after the RT).
    """
    weights = weights.transpose("channel", "trial", "event")
    traces = []
    for e in range(weights.sizes["event"]):
        w = xr.zeros_like(weights)
        w.values[0, :, e] = 1.0          # electrode 0, all trials, event e only
        sim = simulate_from_hmpfit(epoch_data, w, times, template_dict)
        traces.append(
            sim["data"].isel(channel=0).transpose("recording", "epoch", "sample")
        )
    out = xr.concat(traces, dim="event")
    return out.assign_coords(event=np.arange(len(traces)))


# =============================================================================
# 2. Least-squares fit of the maps (training trials only)
# =============================================================================
def fit_weights(real_uv, traces, train_mask, fit_intercept=True):
    """Find the weights W[event, channel] (and optionally an intercept b[channel])
    that best explain the training EEG.

    All valid (trial, sample) points of the training trials are stacked into rows:

        X : (n_points, n_events [+1])  bump values T_e(t) (+ a column of ones)
        Y : (n_points, n_channels)     real EEG at those points, in microvolts

    and Y ~ X @ coef is solved with `np.linalg.lstsq`. All electrodes share X,
    so one call solves all of them.

    A point is used only if it belongs to a training trial and neither the EEG
    nor the bumps are NaN. The test trials are never touched.

    Returns
    -------
    W : DataArray (event, channel)
    b : DataArray (channel) if fit_intercept else None
    """
    Y = real_uv["data"].transpose("recording", "epoch", "sample", "channel").values
    X = traces.transpose("recording", "epoch", "sample", "event").values
    n_ev = X.shape[-1]
    train = train_mask.transpose("recording", "epoch").values   # explicit dim order
    valid = (
        ~np.isnan(Y).any(axis=-1)
        & ~np.isnan(X).any(axis=-1)
        & train[:, :, None]                  # (recording, epoch) -> add sample axis
    )
    Xv, Yv = X[valid], Y[valid]
    if fit_intercept:
        Xv = np.column_stack([Xv, np.ones(len(Xv))])

    coef, *_ = np.linalg.lstsq(Xv, Yv, rcond=None)   # (n_ev [+1], channel)

    W = xr.DataArray(coef[:n_ev], dims=("event", "channel"),
                     coords={"event": traces.event, "channel": real_uv.channel})
    b = (xr.DataArray(coef[n_ev], dims="channel",
                      coords={"channel": real_uv.channel}) if fit_intercept else None)
    return W, b


def fit_weights_per_participant(real_uv, traces, train_mask, fit_intercept=True):
    """Same as `fit_weights`, but one least-squares fit PER PARTICIPANT
    (each participant gets its own scalp map per event, shared by its trials).

    Returns W (recording, event, channel) and b (recording, channel) or None.
    """
    W_list, b_list = [], []
    for r in real_uv.recording.values:
        W_r, b_r = fit_weights(real_uv.sel(recording=[r]),
                               traces.sel(recording=[r]),
                               train_mask.sel(recording=[r]),
                               fit_intercept)
        W_list.append(W_r)
        b_list.append(b_r)
    rec = real_uv.recording.values
    W = xr.concat(W_list, dim="recording").assign_coords(recording=rec)
    b = (xr.concat(b_list, dim="recording").assign_coords(recording=rec)
         if fit_intercept else None)
    return W, b


# =============================================================================
# 3. Prediction and trial selection
# =============================================================================
def predict_least_square(traces, W, b=None):
    """Predicted EEG = sum over events of W[e, c] * T_e(t) (+ b[c]), for ALL trials.

    Returns a Dataset with a 'data' variable and dims
    (recording, epoch, channel, sample), the same layout as epoch_data, so it
    can be passed directly to `score(...)`. NaN stays NaN.
    """
    pred = xr.dot(traces, W, dim="event")      # (recording, epoch, sample, channel)
    if b is not None:
        pred = pred + b
    return xr.Dataset(
        {"data": pred.transpose("recording", "epoch", "channel", "sample")}
    )


def only(ds, mask):
    """Keep only the trials where `mask` (recording, epoch) is True; others -> NaN.
    `score(...)` ignores NaN, so `only(ds, test_mask)` scores the test trials only."""
    out = ds.copy()
    out["data"] = ds["data"].where(mask)
    return out


# =============================================================================
# 4. Main entry point: one map per participant and event
# =============================================================================
def run_least_squares_participants(epoch_data, weights, times, template_dict,
                                   test_frac=0.2, seed=0, by="trial",
                                   fit_intercept=True):
    """Split, fit one map per participant and event on the training trials,
    and predict all trials.

    Parameters
    ----------
    fit_intercept : True  -> maps + a constant per participant and electrode
                    False -> maps only (the prediction is 0 outside the bumps,
                             like the HMP simulation)

    Returns
    -------
    dict with
      'W'         : fitted maps (recording, event, channel), in microvolts
      'b'         : intercepts (recording, channel) in microvolts, or None
      'pred_uv'   : predicted EEG in microvolts (Dataset)
      'real_uv'   : real EEG in microvolts (Dataset)
      'test_mask' : True for the held-out trials (recording, epoch)

    Example
    -------
    out = run_least_squares_participants(epoch_data, weights, times, pattern)
    test = out['test_mask']
    r2_test = score(only(out['real_uv'], test), only(out['pred_uv'], test), "r2")
    """
    real_uv = epoch_data.copy()
    real_uv["data"] = epoch_data["data"] * UV

    traces = event_traces(epoch_data, weights, times, template_dict)
    test_mask = split_trials(epoch_data, test_frac=test_frac, seed=seed, by=by)

    W, b = fit_weights_per_participant(real_uv, traces, ~test_mask, fit_intercept)
    pred_uv = predict_least_square(traces, W, b)

    return {"W": W, "b": b, "pred_uv": pred_uv, "real_uv": real_uv, "test_mask": test_mask}



# =============================================================================
# 5. Notebook helpers: level left over, and the same intercept for any model
# =============================================================================
def add_train_intercept(real_ds, sim_ds, test_mask):
    """Add the per-participant, per-electrode constant that minimises the squared
    error on the TRAINING trials (what the LS intercept does)."""
    resid = (real_ds["data"] - sim_ds["data"]).where(~test_mask)
    b = resid.mean(["epoch", "sample"], skipna=True)        # (recording, channel)
    out = sim_ds.copy()
    out["data"] = sim_ds["data"] + b
    return out


def level_check(o, title):
    """Mean residual (real - prediction) per participant and electrode on the TRAINING trials, in µV.
    `o` is the dict returned by run_least_squares_participants. Prints it next to the level of the signal."""
    resid = (o["real_uv"]["data"] - o["pred_uv"]["data"]).where(~o["test_mask"])
    level = resid.mean(["epoch", "sample"], skipna=True)                       # (recording, channel), µV
    real_level = o["real_uv"]["data"].where(~o["test_mask"]).mean(["epoch", "sample"], skipna=True)
    print(f"{title}: median |mean residual| = {float(abs(level).median()):.2f} µV"
          f" | median |mean signal| = {float(abs(real_level).median()):.2f} µV")
    return level
