"""Least-squares fit of event maps for HMP-based EEG prediction.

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

MAIN ENTRY POINT:  run_least_squares_participants(..., fit_intercept=True/False)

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


# ----------------------------------------------------------------------
# Build the bump of each event, for every trial
# ----------------------------------------------------------------------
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


# ----------------------------------------------------------------------
# Fit: ordinary least squares
# ----------------------------------------------------------------------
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


# ----------------------------------------------------------------------
# Predict
# ----------------------------------------------------------------------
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


# ----------------------------------------------------------------------
# Main entry point: one map per participant and event
# ----------------------------------------------------------------------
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


# ----------------------------------------------------------------------
# UPPER BOUND: separate weights for every trial (in-sample, Appendix A)
# ----------------------------------------------------------------------
def fit_per_trial(real_uv, traces, min_points=None, fit_intercept=True):
    """Fit separate weights W[event, channel] for EACH trial, on that trial only.

    Same model as above, but solved independently for every trial with that
    trial's own EEG. The weights therefore see the data they are supposed to
    predict: this is NOT a prediction but an IN-SAMPLE UPPER BOUND on what the
    chosen templates and event times can explain if the topographies were
    perfectly tuned to each trial.

    Caveat: each trial has n_events * n_channels free weights (e.g. 4 * 32 = 128)
    fitted to one noisy trial, so part of the score is noise being fitted
    (see `noise_floor`).

    Parameters
    ----------
    min_points : minimum number of valid samples to fit a trial (default: number
                 of free parameters per electrode).
    fit_intercept : fit a constant per trial and electrode too. Included in the
                 returned prediction but not in W.

    Returns
    -------
    W       : DataArray (recording, epoch, event, channel), NaN for skipped trials.
    pred_ds : Dataset 'data' (recording, epoch, channel, sample), NaN where the
              real data is NaN or the trial was skipped.
    """
    Y = real_uv["data"].transpose("recording", "epoch", "sample", "channel").values
    X = traces.transpose("recording", "epoch", "sample", "event").values
    n_rec, n_ep, n_s, n_ch = Y.shape
    n_ev = X.shape[-1]
    if min_points is None:
        min_points = n_ev + int(fit_intercept)

    W = np.full((n_rec, n_ep, n_ev, n_ch), np.nan)
    pred = np.full_like(Y, np.nan)

    for r in range(n_rec):                       # each participant
        for e in range(n_ep):                    # each trial
            valid = ~np.isnan(Y[r, e]).any(axis=-1) & ~np.isnan(X[r, e]).any(axis=-1)
            if valid.sum() < min_points:
                continue                         # unused trial, or too short to fit
            Xi, Yi = X[r, e][valid], Y[r, e][valid]
            if fit_intercept:
                Xi = np.column_stack([Xi, np.ones(len(Xi))])
            Wi, *_ = np.linalg.lstsq(Xi, Yi, rcond=None)
            W[r, e] = Wi[:n_ev]
            pred[r, e][valid] = Xi @ Wi

    W = xr.DataArray(
        W, dims=("recording", "epoch", "event", "channel"),
        coords={"recording": real_uv.recording, "epoch": real_uv.epoch,
                "event": traces.event, "channel": real_uv.channel},
    )
    pred_ds = xr.Dataset({"data": xr.DataArray(
        pred, dims=("recording", "epoch", "sample", "channel"),
        coords={"recording": real_uv.recording, "epoch": real_uv.epoch,
                "sample": real_uv.sample, "channel": real_uv.channel},
    ).transpose("recording", "epoch", "channel", "sample")})
    return W, pred_ds


def noise_floor(real_uv, n_events):
    """Rough R2 that fitting n_events regressors to pure noise would give.

    For k free regressors on n samples of noise the expected in-sample R2 is
    about k / (n - 1) (centering removes one dimension). Returned per trial
    (recording, epoch). If the per-trial upper bound is close to this value,
    the fit is mostly overfitting noise.
    """
    n_valid = real_uv["data"].notnull().any("channel").sum("sample")
    return n_events / (n_valid - 1).where(n_valid > 1)