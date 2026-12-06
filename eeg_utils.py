"""Helper functions of the notebook (scoring bookkeeping, small analyses and plots).

Everything here is a plain function: whatever it needs from the notebook
(epoch_data, test_mask, times, ...) is passed in as an argument, so nothing
depends on notebook variables.

The notebook calls
    add_result = make_add_result(epoch_data, times, HW, test_mask, RESULTS)
once, after which `add_result(name, sim)` works exactly as before.
"""

import importlib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from Least_square import only, UV


def _find(name, modules=("Scoring", "helper_functions", "cross_validation",
                         "cross_validation_shapes", "Least_square")):
    """Fetch `name` from the first of your modules that defines it.
    (Used for score / report_result / trial_cutoff, whose home module is not fixed here.
    Once you know where each lives you can replace this by a normal import.)"""
    for m in modules:
        try:
            mod = importlib.import_module(m)
        except ImportError:
            continue
        if hasattr(mod, name):
            return getattr(mod, name)
    raise ImportError(f"'{name}' not found in any of {modules}")


score = _find("score")
report_result = _find("report_result")
trial_cutoff = _find("trial_cutoff")


# ----------------------------------------------------------------------
# Scoring bookkeeping
# ----------------------------------------------------------------------
def make_add_result(epoch_data, times, hw, test_mask, results):
    """Return `add_result(name, sim, mask=None, real=None)`, bound to this notebook's objects.

    add_result scores `sim` against the real EEG with `report_result`, stores the output in
    `results[name]` and returns it as a Series. Defaults: real = epoch_data, mask = test_mask,
    so every model is scored with the same half-width `hw` and the same event times.
    """
    def add_result(name, sim, mask=None, real=None):
        real_ = epoch_data if real is None else real
        mask_ = test_mask if mask is None else mask
        card = report_result(real_, sim, mask_, times=times, half_width=hw)
        results[name] = card
        return pd.Series(card).round(4)
    return add_result


def add_train_intercept(real_ds, sim_ds, test_mask):
    """Add the per-participant, per-electrode constant that minimises the squared
    error on the TRAINING trials (what the LS intercept does)."""
    resid = (real_ds["data"] - sim_ds["data"]).where(~test_mask)
    b = resid.mean(["epoch", "sample"], skipna=True)        # (recording, channel)
    out = sim_ds.copy()
    out["data"] = sim_ds["data"] + b
    return out


# ----------------------------------------------------------------------
# Single-trial / per-trial scores
# ----------------------------------------------------------------------
def explained_variance_per_channel(Y, P):
    """1 - Var(Y - P) / Var(Y), per electrode: like R2 but ignores a constant offset."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return 1 - (Y - P).var(axis=0) / Y.var(axis=0)


def ev_per_trial(Y, P, ri, ei):
    """Explained variance of each test trial (mean over electrodes), as a Series indexed by (recording, epoch)."""
    out = {}
    for r, e in set(zip(ri, ei)):
        m = (ri == r) & (ei == e)
        out[(r, e)] = np.nanmean(explained_variance_per_channel(Y[m], P[m]))
    return pd.Series(out)


# ----------------------------------------------------------------------
# ERP helpers and plots
# ----------------------------------------------------------------------
def one_trial(ds, ri, ei, rt):
    """Data of one trial (recording index ri, epoch index ei), up to its response time rt (samples)."""
    return ds.isel(recording=ri, epoch=ei).isel(sample=slice(0, rt))["data"]


def erp_curve(ds, mask, n=200, scale=1.0):
    """Grand-average ERP of the trials in `mask` over the first `n` samples, as (sample, channel).
    `scale` multiplies the values (pass UV to get microvolts from data stored in volts)."""
    return (ds["data"].where(mask).sel(sample=range(n))
            .stack(trial=["epoch", "recording"]).mean("trial", skipna=True)
            .transpose("sample", "channel").values * scale)


def plot_erp(real_ds, pred_ds, mask=None, title_prefix="", pred_name="Shared-weights least squares",
             min_frac=0.5, n=None, sfreq=None):
    # Samples shown and scored: where at least `min_frac` of the trials are still running
    if mask is None:                                   # no split: use every trial that has data
        mask = real_ds["data"].notnull().any(["channel", "sample"])

    if n is None:
        n = trial_cutoff(real_ds, min_frac=min_frac, trial_mask=mask) + 1   # +1 includes the last kept sample
    real_m, pred_m = only(real_ds, mask), only(pred_ds, mask)

    # R2 computed here, with the same cutoff rule as the plot
    r2 = float(score(real_m, pred_m, "r2", average_trial=True, average_participant=True,
                     average_channel=True, min_trial_frac=min_frac))

    fig, ax = plt.subplots(1, 2, figsize=(10, 2.5), sharey=True)
    for a, ds, name in zip(ax, [real_m, pred_m], ["Real data", pred_name]):
        erp = (ds["data"].sel(sample=range(n))
                 .stack(trial=["epoch", "recording"])
                 .mean("trial", skipna=True))
        a.plot(erp.transpose("sample", "channel").values)
        a.set_title(name)
        a.set_xlabel("Sample")
    ax[0].set_ylabel("µV")
    dur = f" ({n * 1000 / sfreq:.0f} ms)" if sfreq else ""
    fig.suptitle(f"{title_prefix}: ERP R² = {r2:.3f} | samples 0-{n - 1}{dur}")
    plt.tight_layout()
    return r2, n


def plot_ls(sim, title, epoch_data, test_mask):
    """Test-trial ERP in µV: real data (left) vs the simulation `sim` (right)."""
    fig, ax = plt.subplots(1, 2, figsize=(10, 2), sharey=True)
    ax[0].plot(erp_curve(epoch_data, test_mask, scale=UV)); ax[0].set_title("Real data (test trials)"); ax[0].set_ylabel("µV")
    ax[1].plot(erp_curve(sim, test_mask, scale=UV)); ax[1].set_title(title, fontsize=9)
    for a in ax: a.set_xlabel("Sample")
    plt.tight_layout()


# ----------------------------------------------------------------------
# Least-squares related
# ----------------------------------------------------------------------
def level_check(o, title):
    """Mean residual (real - prediction) per participant and electrode on the TRAINING trials, in µV.
    `o` is the dict returned by run_least_squares_participants. Prints it next to the level of the signal."""
    resid = (o["real_uv"]["data"] - o["pred_uv"]["data"]).where(~o["test_mask"])
    level = resid.mean(["epoch", "sample"], skipna=True)                       # (recording, channel), µV
    real_level = o["real_uv"]["data"].where(~o["test_mask"]).mean(["epoch", "sample"], skipna=True)
    print(f"{title}: median |mean residual| = {float(abs(level).median()):.2f} µV"
          f" | median |mean signal| = {float(abs(real_level).median()):.2f} µV")
    return level


def prediction_to_dataset(tuner, res, epoch_data, test_mask):
    """Put the test predictions of a CV tuner (res["prediction"], in µV) back into a Dataset
    shaped like epoch_data (in volts), NaN outside the test points."""
    dims = ("recording", "epoch", "channel", "sample")
    shape = epoch_data["data"].transpose(*dims).shape
    te_ = tuner.pts(test_mask)                                   # test points, same order as res["prediction"]
    arr = np.full(shape, np.nan)
    arr[tuner.ri[te_], tuner.ei[te_], :, tuner.si[te_]] = res["prediction"] / UV   # µV -> V
    sim = epoch_data.copy()
    sim["data"] = (dims, arr)
    return sim


def mean_map(ds, test_mask, win):
    """Grand average over the test trials, then mean over the sample window `win` -> one value per electrode (µV)."""
    return (ds["data"].where(test_mask).sel(sample=win)
            .stack(trial=["epoch", "recording"]).mean("trial", skipna=True)
            .mean("sample") * 1e6)