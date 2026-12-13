"""event_plots.py
==============

Figures and per-participant scores used in the results section (event topographies,
R2 around each event per participant), plus small helpers to save figures and tables.
Unlike the CV diagnostic plots (in cross_validation_shapes.py), these are used to
show results of the final models.

Import from any notebook / script (the file only has to be in the same folder
or on the Python path):

    from event_plots import (
        plot_event_topographies,
        score_event_windows_by_participant,
        plot_event_r2,
        erp_curve,
        plot_erp,
        plot_ls,
        save_fig,
        save_table,
    )

CONTENTS
--------
0. Helpers                    _event_label, _info_for_channels
1. plot_event_topographies(weights, info)
       One scalp map per event, averaged over all participants and all trials.
2. score_event_windows_by_participant(real_ds, pred_ds, times, half_width, ...)
       R2 around each event, per participant (trials pooled, electrodes averaged).
       Returns a DataArray (recording, event).
3. plot_event_r2(scores)
       Heatmap of that DataArray: participants on y, events on x.
4. erp_curve, plot_erp, plot_ls
       Grand-average ERP of the real EEG vs a model's prediction (plot_erp also
       gives the grand-average R2).
5. save_fig(name, results_dir=...), save_table(df, name, results_dir=...)
       Save a figure (.png/.pdf) or a DataFrame (.csv/.tex) in results_dir/figures/
       or results_dir/tables/ (default results_dir: "results_simulated").
"""

import os

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import mne

from Scoring import score_event_windows, score, trial_cutoff
from Least_square import only, UV


# =============================================================================
# 0. Helpers
# =============================================================================
def _event_label(k):
    return f"Event {int(k)}"


def _info_for_channels(info, channels):
    """Restrict an mne Info to `channels`, in exactly that order (needed by plot_topomap)."""
    picks = [info.ch_names.index(ch) for ch in channels]
    return mne.pick_info(info, picks)


# =============================================================================
# 1. Topography of each event, averaged over participants and trials
# =============================================================================
def plot_event_topographies(weights, info, average="participants", scale=1e6,
                            unit="µV", shared_scale=True, cmap="RdBu_r",
                            contours=6, figsize_per_map=3.2, title=None, show=True):
    """Plot the scalp map of every event, averaged over all participants and trials.

    Parameters
    ----------
    weights : DataArray with dims (channel, trial, event); the `trial` axis carries
        a `recording` coordinate (as returned by hmp.utils.event_channels(...,
        mean=False).squeeze().transpose("channel", "trial", "event")).
    info : mne.Info with the electrode positions.
    average : "participants" -> average the trials of each participant first, then
                  average the participant maps (every participant counts equally).
              "trials"       -> average all trials directly (a participant with more
                  trials counts more).
    scale, unit : weights are in V; scale=1e6 shows them in µV.
    shared_scale : True -> same colour limits for all events (maps are comparable);
                   False -> each map uses its own limits.

    Returns
    -------
    fig, maps : the matplotlib figure and a DataArray (event, channel) with the
                plotted values (already multiplied by `scale`).
    """
    if average not in ("participants", "trials"):
        raise ValueError("average must be 'participants' or 'trials'")

    w = weights.transpose("channel", "trial", "event")
    arr = w.values.astype(float)                       # (channel, trial, event)

    if average == "trials":
        mean_map = np.nanmean(arr, axis=1)             # (channel, event)
    else:
        recs = w.recording.values.astype(str)
        per_part = [np.nanmean(arr[:, recs == r, :], axis=1) for r in np.unique(recs)]
        mean_map = np.mean(per_part, axis=0)           # (channel, event)

    mean_map = mean_map * scale
    channels = list(w.channel.values)
    events = w.event.values
    n_ev = len(events)
    info_eeg = _info_for_channels(info, channels)

    vmax = float(np.nanmax(np.abs(mean_map)))
    fig, axes = plt.subplots(1, n_ev, figsize=(figsize_per_map * n_ev + 1, 3.6),
                             layout="constrained", squeeze=False)
    axes = axes[0]
    im = None
    for i, ax in enumerate(axes):
        lim = vmax if shared_scale else float(np.nanmax(np.abs(mean_map[:, i])))
        im, _ = mne.viz.plot_topomap(mean_map[:, i], info_eeg, axes=ax, show=False,
                                     cmap=cmap, vlim=(-lim, lim), contours=contours)
        ax.set_title(_event_label(events[i]), fontsize=11)
        if not shared_scale:
            fig.colorbar(im, ax=ax, shrink=0.6, label=unit)
    if shared_scale:
        fig.colorbar(im, ax=list(axes), shrink=0.7, label=unit)

    n_part = len(np.unique(w.recording.values.astype(str)))
    fig.suptitle(title or f"Event topographies (mean over {n_part} participants, "
                          f"{w.sizes['trial']} trials)", fontsize=12)
    if show:
        plt.show()

    maps = xr.DataArray(mean_map.T, dims=("event", "channel"),
                        coords={"event": events, "channel": channels})
    return fig, maps


# =============================================================================
# 2. R2 around each event, per participant
# =============================================================================
def score_event_windows_by_participant(real_ds, pred_ds, times, half_width,
                                       trial_mask=None, metric="r2",
                                       score_function=score_event_windows):
    """Score the prediction around each event, separately for every participant.

    For each participant, `score_function` (default: Scoring.score_event_windows)
    pools that participant's trials (restricted to `trial_mask`) in a window of
    +-half_width samples around each event and returns one score per event and
    electrode; the electrodes are then averaged.

    Parameters
    ----------
    real_ds, pred_ds : Datasets (recording, epoch, channel, sample).
    times      : event times, last column = RT (hmp.utils.event_times(..., add_rt=True)).
    half_width : half window in samples (HW in the notebook).
    trial_mask : optional boolean DataArray (recording, epoch), e.g. `test_mask`.
    metric     : "r2" (default), "explained_variance", "mse", "mae" or "corr".

    Returns
    -------
    DataArray (recording, event): one value per participant and event.
    """
    last_dim = [d for d in times.dims if d != "trial"][0]
    t_recs = times.recording.values.astype(str)

    per_participant = []
    recordings = real_ds.recording.values
    for r in recordings:
        # this participant only, in the data, the prediction, the mask and the times
        real_r = real_ds.sel(recording=[r])
        pred_r = pred_ds.sel(recording=[r])
        mask_r = None if trial_mask is None else trial_mask.sel(recording=[r])
        times_r = times.isel(trial=np.where(t_recs == str(r))[0])

        s = score_function(real_r, pred_r, times_r, half_width,
                           metric=metric, trial_mask=mask_r)      # (event, channel)
        per_participant.append(s.mean("channel", skipna=True))    # (event,)

    out = xr.concat(per_participant, dim="recording")
    return out.assign_coords(recording=recordings).transpose("recording", "event")


# =============================================================================
# 3. Heatmap: participants (y) x events (x)
# =============================================================================
def plot_event_r2(scores, title=None, cmap="RdBu_r", vmin=None, vmax=None,
                  annotate=True, fmt=".3f", cbar_label="R²", ax=None, show=True):
    """Heatmap of the score per participant (y axis) and per event (x axis).

    Parameters
    ----------
    scores : DataArray (recording, event), from score_event_windows_by_participant.
    vmin, vmax : colour limits. Default: symmetric around 0 (-m, +m) with
        m = largest absolute value, so that 0 is white and negative R² is visible.
        Pass e.g. vmin=-1, vmax=1 to compare several models on the same scale.
    annotate : write the value in each cell.
    ax : draw on an existing axis (e.g. for subplots); a new figure otherwise.

    Returns
    -------
    fig, ax
    """
    s = scores.transpose("recording", "event")
    data = s.values.astype(float)
    if vmin is None and vmax is None:
        m = float(np.nanmax(np.abs(data))) if np.isfinite(data).any() else 1.0
        vmin, vmax = -m, m

    if ax is None:
        fig, ax = plt.subplots(figsize=(1.4 * s.sizes["event"] + 2,
                                        0.45 * s.sizes["recording"] + 2),
                               layout="constrained")
    else:
        fig = ax.figure

    im = ax.imshow(data, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax,
                   interpolation="nearest")
    ax.set_xticks(range(s.sizes["event"]))
    ax.set_xticklabels([_event_label(k) for k in s.event.values])
    ax.set_yticks(range(s.sizes["recording"]))
    ax.set_yticklabels([f"Participant {r}" for r in s.recording.values])
    ax.set_xlabel("Event")
    ax.set_ylabel("Participant")
    ax.set_title(title or "Score around each event")
    fig.colorbar(im, ax=ax, label=cbar_label)

    if annotate:
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                v = data[i, j]
                if np.isnan(v):
                    continue
                # white text on dark cells, black on light cells
                dark = abs(v - (vmin + vmax) / 2) > 0.6 * (vmax - vmin) / 2
                ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=9,
                        color="white" if dark else "black")
    if show:
        plt.show()
    return fig, ax


# =============================================================================
# 4. ERP plots: real vs predicted grand average
# =============================================================================
def erp_curve(ds, mask, n=200, scale=1.0):
    """Grand-average ERP of the trials in `mask` over the first `n` samples, as (sample, channel).
    `scale` multiplies the values (pass UV to get microvolts from data stored in volts)."""
    return (ds["data"].where(mask).sel(sample=range(n))
            .stack(trial=["epoch", "recording"]).mean("trial", skipna=True)
            .transpose("sample", "channel").values * scale)


def plot_erp(real_ds, pred_ds, mask=None, title_prefix="", pred_name="Shared-weights least squares",
             min_frac=0.5, n=None, sfreq=None):
    """Grand-average ERP of the trials in `mask`: real data (left) vs prediction (right),
    with the grand-average R2 in the title.

    Only the samples where at least `min_frac` of the trials are still running are shown
    and scored (same rule as the 'R2 grand avg' score). mask=None: every trial with data.

    Returns
    -------
    r2 : grand-average R2 on the shown samples.
    n  : number of samples shown.
    """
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


# =============================================================================
# 5. Saving figures and tables
# =============================================================================
def save_fig(name, fig=None, formats=("png", "pdf"), results_dir="results_simulated"):
    """Save a figure (default: the current one) in results_dir/figures/ as .png and .pdf.
    The folder is created if it does not exist."""
    fig = fig or plt.gcf()
    folder = os.path.join(results_dir, "figures")
    os.makedirs(folder, exist_ok=True)
    for ext in formats:
        fig.savefig(os.path.join(folder, f"{name}.{ext}"), dpi=300, bbox_inches="tight")


def save_table(df, name, index=True, results_dir="results_simulated"):
    """Save a DataFrame in results_dir/tables/ as .csv and .tex.
    The folder is created if it does not exist."""
    folder = os.path.join(results_dir, "tables")
    os.makedirs(folder, exist_ok=True)
    df.to_csv(os.path.join(folder, f"{name}.csv"), index=index, float_format="%.4f")
    df.to_latex(os.path.join(folder, f"{name}.tex"), index=index, float_format="%.3f")
