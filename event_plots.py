"""Plotting functions for HMP event analyses.

Import from any notebook / script (the file only has to be in the same folder
or on the Python path):

    from event_plots import (
        plot_event_topographies,
        score_event_windows_by_participant,
        plot_event_r2,
    )

Contents
--------
1. plot_event_topographies(weights, info)
       One scalp map per event, averaged over all participants and all trials.

2. score_event_windows_by_participant(real_ds, pred_ds, times, half_width, ...)
       R2 around each event, per participant (trials pooled, electrodes averaged).
       Returns a DataArray (recording, event).

3. plot_event_r2(scores)
       Heatmap of that DataArray: participants on y, events on x.
"""

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import mne

from Scoring import score_event_windows


# =============================================================================
# Helpers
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
