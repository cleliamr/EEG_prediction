"""ramp_shapes.py
================

Adds RAMP candidates to the shape cross-validation of `cross_validation_shapes.py`.
Nothing in the existing files has to change: `EventRampCV` is a subclass of `EventShapeCV`.

SHAPE SPECS (the entries of the CV grid)
----------------------------------------
Already there:
    50                 half-sine of 50 ms
    "learned:25"       shape learned from the training trials, +-25 samples

New:
    "ramp:300"         FIXED ramp: rises from 0 to 1 over the 300 ms BEFORE the event and
                       is 0 after it. It starts at (event time - 300 ms) in every trial.
                       "ramp:300:2" = same with a curved rise (value ** 2; 1 = linear).
    "ramp_prev"        VARIABLE ramp: rises from 0 (at the PREVIOUS event, e-1, of the same
                       trial) to 1 (at this event). Its duration follows the interval between the
                       two events in each trial. Only for events >= 1.
                       "ramp_prev:50" = starts 50 ms after the previous event,
                       "ramp_prev:50:2" = same, curved.
    "ramp_prev2"       same, but starting TWO events back (e-2): for event 3 it starts at event 1.
                       Only for events >= 2. Same options: "ramp_prev2:50", "ramp_prev2:50:2".
                       (the digit after "prev" = how many events back; "ramp_prev" = "ramp_prev1")
    "ramp:300+hs:50"   COMBINATION of fixed shapes: the shapes are added and rescaled to a
                       maximum of 1. Here: a 300 ms ramp with a 50 ms half-sine bump at the event.
                       "hs:50" is a half-sine written the same way, for use inside a combination.

Each event has ONE shape. The CV picks it event by event from the grid (as before), so
different events can end up with different TYPES (e.g. half-sines for events 0-2 and a
ramp for event 3). A combination like "ramp:300+hs:50" is how one event gets both a ramp
and a bump.

A ramp that would need an event before event 0 (e.g. "ramp_prev" for event 0, "ramp_prev2" for
events 0 and 1) is not available: its CV score is NaN and it is never chosen. `prev_ramp_events`
lists the events that may use "ramp_prev..." candidates at all.

SIMULATION: `simulate_from_hmpfit` starts an EvidenceAccumulation template at event (e - 2), hard-coded.
`PrevRamp` carries `start_back` (1 or 2). "ramp_prev2" works with the helper as it is. For "ramp_prev"
(start_back = 1) change ONE line in simulate_from_hmpfit:
    prev_ev = trial_times[event-2].astype(int)
->  prev_ev = trial_times[event - getattr(trial_template, "start_back", 2)].astype(int)
(EvidenceAccumulation has no `start_back`, so it keeps starting at event-2.)

USAGE
-----
    tuner = EventRampCV(epoch_data, times, weights, epoch_data.sfreq, prev_ramp_events=(1, 2, 3))
    cv, best = tuner.cross_validate(grid, folds, half_width="all", n_passes=3)
    plot_ramp_cv(cv)
    res = tuner.evaluate(best, test_mask, half_width=HW)
    templates = tuner.templates_for(best, ~test_mask)        # -> simulate_from_hmpfit
"""
import warnings

import numpy as np
import matplotlib.pyplot as plt

from cross_validation_shapes import (EventShapeCV, ShapeTemplate, as_shapes,
                                     summarize_shape_cv, best_shapes)
from helper_functions import EvidenceAccumulation


# =============================================================================
# 1. Reading the shape specs
# =============================================================================
def _is_number(spec):
    try:
        float(spec)
        return True
    except (TypeError, ValueError):
        return False


def _helper_source():
    """(file, source text) of helper_functions.simulate_from_hmpfit, as the kernel sees it."""
    import inspect
    import helper_functions
    return helper_functions.__file__, inspect.getsource(helper_functions.simulate_from_hmpfit)


def _helper_supports_start_back():
    """True if helper_functions.simulate_from_hmpfit reads `start_back` from the template."""
    return "start_back" in _helper_source()[1]


def _helper_prev_ev_line():
    """(file, the `prev_ev = ...` line) found in the helper, to show in error messages."""
    file, src = _helper_source()
    lines = [l.strip() for l in src.split("\n") if l.strip().startswith("prev_ev")]
    return file, (lines[0] if lines else "<no 'prev_ev = ...' line found>")


def is_custom_shape(spec):
    """True for the specs handled in this file (ramps, 'hs:..', combinations)."""
    return (isinstance(spec, str) and not spec.startswith("learned:")
            and not _is_number(spec))


def parse_shape(spec):
    """'ramp_prev[N][:delay_ms[:power]]' -> ('prev', delay_ms, power, N)   (N = events back, default 1)
       'ramp:D[:power]+hs:W+...'      -> ('fixed', [('ramp', D, power), ('hs', W), ...])"""
    if spec.startswith("ramp_prev"):
        f = spec.split(":")
        digits = f[0][len("ramp_prev"):]
        if digits and not digits.isdigit():
            raise ValueError(f"cannot read shape '{spec}'; expected 'ramp_prev', 'ramp_prev2', ...")
        back = int(digits) if digits else 1
        if back < 1:
            raise ValueError("ramp_prev<N>: N must be >= 1")
        return ("prev", float(f[1]) if len(f) > 1 else 0.0,
                float(f[2]) if len(f) > 2 else 1.0, back)
    parts = []
    for p in spec.split("+"):
        f = p.split(":")
        if f[0] == "ramp" and len(f) >= 2:
            parts.append(("ramp", float(f[1]), float(f[2]) if len(f) > 2 else 1.0))
        elif f[0] == "hs" and len(f) == 2:
            parts.append(("hs", float(f[1])))
        else:
            raise ValueError(f"cannot read shape '{spec}' (part '{p}'); "
                             "expected e.g. 'ramp:300', 'ramp_prev:50', 'ramp:300+hs:50'")
    return "fixed", parts


def ramp_template(duration_ms, power, sfreq):
    """Centred template (odd length): 0 -> 1 over `duration_ms` ending at the centre, 0 after."""
    n = max(1, int(round(duration_ms * sfreq / 1000)))
    t = np.zeros(2 * n + 1)
    t[: n + 1] = np.linspace(0.0, 1.0, n + 1) ** power
    return t


# =============================================================================
# 2. Template for simulate_from_hmpfit (variable-length ramp)
# =============================================================================
class PrevRamp(EvidenceAccumulation):
    """Ramp from an earlier event (`start_back` events before this one) to this event,
    for `simulate_from_hmpfit`.

    `simulate_from_hmpfit` already places EvidenceAccumulation templates from an earlier event
    (it calls `find_closest(distance)`, distance = event time - start time). This class plugs into that
    branch but is deterministic and instant: no random walks are simulated.
    `start_back` is read by the helper (see the SIMULATION note at the top of this file).
    """
    def __init__(self, delay_ms=0.0, power=1.0, sfreq=256.0, start_back=1):
        self.delay_ms, self.power, self.sfreq = float(delay_ms), float(power), float(sfreq)
        self.start_back = int(start_back)
        # no super().__init__(): that one runs thousands of random simulations

    def find_closest(self, time):
        """`time` = samples from the start event to this event. Returns `int(time) + 1` values, covering
        the start sample up to and including the event sample: 0 for the delay, then a ramp from 0 to 1
        that is exactly 1 at the event."""
        n = int(time) + 1
        d = int(round(self.delay_ms * self.sfreq / 1000))
        out = np.zeros(max(n, 0))
        m = n - d
        if m >= 1:
            out[d:] = np.ones(1) if m == 1 else np.linspace(0.0, 1.0, m) ** self.power
        return out


# =============================================================================
# 3. The cross-validation engine with ramps
# =============================================================================
class EventRampCV(EventShapeCV):
    """EventShapeCV that also accepts the ramp specs described at the top of this file.

    prev_ramp_events : events that may use "ramp_prev..." (default 1, 2, 3). For the other
                       events such a candidate gets a NaN score and is never chosen.
    """

    def __init__(self, *args, prev_ramp_events=(1, 2, 3), **kwargs):
        super().__init__(*args, **kwargs)
        if 0 in prev_ramp_events:
            raise ValueError("'ramp_prev' is not available for event 0 (it has no previous event)")
        self.prev_ramp_events = tuple(prev_ramp_events)

    # ---- building the bump of one event --------------------------------------
    def fixed_template(self, parts):
        """Centred template (odd length) of a fixed shape or a combination of fixed shapes."""
        comps = [self._halfsine(p[1]) if p[0] == "hs" else ramp_template(p[1], p[2], self.sfreq)
                 for p in parts]
        L = max(len(c) for c in comps)
        L += (L % 2 == 0)                                     # odd length
        out = np.zeros(L)
        for c in comps:
            start = L // 2 - len(c) // 2                      # align the centres (= event time)
            out[start:start + len(c)] += c
        return out / np.abs(out).max() if len(comps) > 1 else out

    def _prev_column(self, e, delay_ms, power, back=1):
        """Ramp from event e-back (+ delay) to event e, in every trial, at every valid point."""
        key = ("rampprev", e, back, float(delay_ms), float(power))
        if key in self._col:
            return self._col[key]
        d = int(round(delay_ms * self.sfreq / 1000))
        trace = np.zeros(self.shape)
        for ri, ei in self._trials:
            t_e, t_p = int(self.ev_time[ri, ei, e]), int(self.ev_time[ri, ei, e - back])
            rt = int(self.rt[ri, ei])
            onset = t_p + d
            length = t_e - onset + 1
            if length < 1:
                continue                                      # delay longer than the interval
            ramp = np.ones(1) if length == 1 else np.linspace(0.0, 1.0, length) ** power
            on, off = max(onset, 0), min(t_e + 1, rt, self.shape[2])
            if off > on:
                trace[ri, ei, on:off] = ramp[on - onset: off - onset]
        col = trace[self.ri, self.ei, self.si]
        self._col[key] = col
        return col

    def _custom_column(self, e, spec):
        kind = parse_shape(spec)
        if kind[0] == "fixed":
            return self.column(e, self.fixed_template(kind[1]), ("ramp", e, spec))
        _, delay, power, back = kind
        if e not in self.prev_ramp_events or e - back < 0:
            return np.full(len(self.si), np.nan)              # not allowed for this event
        return self._prev_column(e, delay, power, back)

    # ---- hooks used by cross_validate / evaluate -------------------------------
    def design(self, shapes, W, train_mask, fold_id):
        shapes = as_shapes(shapes, self.n_events)
        base = {e: (50 if is_custom_shape(s) else s) for e, s in shapes.items()}   # placeholder
        X = super().design(base, W, train_mask, fold_id)       # half-sines and learned shapes
        for e, s in shapes.items():
            if is_custom_shape(s):
                X[:, e] = self._custom_column(e, s)
        return X

    def _prediction_maps(self, X, W_mean, train_mask):
        if np.isnan(X).any():                  # not-allowed candidate: its score is NaN anyway
            return W_mean, None
        return super()._prediction_maps(X, W_mean, train_mask)

    def cross_validate(self, widths_grid, folds, base_widths=50, half_width="all",
                       n_passes=1, verbose=True):
        """Same as EventShapeCV.cross_validate, but the scoring window defaults to 'all'
        (the automatic window needs numeric widths only)."""
        if half_width is None:
            raise ValueError("use half_width='all' or an integer with ramp candidates")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)    # mean of all-NaN candidates
            return super().cross_validate(widths_grid, folds, base_widths, half_width,
                                          n_passes, verbose)

    def templates_for(self, widths, train_mask):
        """{event: template} for simulate_from_hmpfit. Fixed ramps are ordinary centred templates;
        'ramp_prev' becomes a `PrevRamp`, which simulate_from_hmpfit places from the previous event."""
        widths = as_shapes(widths, self.n_events)
        out = super().templates_for({e: s for e, s in widths.items() if not is_custom_shape(s)},
                                    train_mask)
        for e, s in widths.items():
            if not is_custom_shape(s):
                continue
            kind = parse_shape(s)
            if kind[0] == "fixed":
                out[e] = ShapeTemplate(self.fixed_template(kind[1]))
            else:
                _, delay, power, back = kind
                if e - back < 0:
                    raise ValueError(f"'{s}' needs {back} earlier event(s); not possible for event {e}")
                if back != 2 and not _helper_supports_start_back():
                    file, line = _helper_prev_ev_line()
                    raise ValueError(
                        f"'{s}' starts {back} event(s) back, but the simulate_from_hmpfit loaded in this kernel "
                        f"starts its ramps at a fixed event.\n"
                        f"  file loaded : {file}\n"
                        f"  line found  : {line}\n"
                        "  expected    : prev_ev = trial_times[event - getattr(trial_template, 'start_back', 2)].astype(int)\n"
                        "If the file on disk already has the expected line, the kernel is running an old copy: "
                        "restart the kernel (or reload helper_functions and re-run 'from helper_functions import *').")
                out[e] = PrevRamp(delay, power, self.sfreq, start_back=back)
        return dict(sorted(out.items()))

    def typical_interval(self, event, back=1):
        """Median number of samples between event `event - back` and `event` (usable trials)."""
        ok = self.rt > 0
        return int(np.median((self.ev_time[..., event] - self.ev_time[..., event - back])[ok]))


# =============================================================================
# 4. Plots
# =============================================================================
def _order_key(label):
    """half-sines, learned, fixed ramps, ramps from the previous event, combinations."""
    if _is_number(label):
        return (0, float(label))
    if label.startswith("learned:"):
        return (1, int(label.split(":")[1]))
    if label.startswith("ramp_prev"):
        k = parse_shape(label)
        return (3, k[3] * 10000 + k[1])
    if "+" in label:
        return (4, parse_shape(label)[1][0][1] if parse_shape(label)[1][0][0] == "ramp" else 0)
    if label.startswith("ramp:"):
        return (2, parse_shape(label)[1][0][1])
    return (5, 0)


def plot_ramp_cv(cv, pass_=None):
    """Like plot_shape_cv, but labels are ordered: half-sines, learned, ramps, ramp_prev, combinations.
    One panel per event: mean CV R2 (+- standard error over folds), best shape in red."""
    s = summarize_shape_cv(cv, pass_)
    best = best_shapes(cv, pass_)
    events = sorted(s["event"].unique())
    fig, axes = plt.subplots(len(events), 1, figsize=(11, 2.6 * len(events)), sharex=True, squeeze=False)
    labels = sorted(s["shape"].unique(), key=_order_key)
    x = np.arange(len(labels))
    for ax, e in zip(axes[:, 0], events):
        d = s[s["event"] == e].set_index("shape").reindex(labels)
        colors = ["red" if lab == best[e] else "C0" for lab in labels]
        ax.errorbar(x, d["mean"], yerr=d["se"], fmt="none", ecolor="gray", capsize=3)
        ax.scatter(x, d["mean"], c=colors, zorder=3)
        ax.set_title(f"Event {e}: best {best[e]}", fontsize=10)
        ax.set_ylabel("CV R2")
    axes[-1, 0].set_xticks(x)
    axes[-1, 0].set_xticklabels(labels, rotation=90, fontsize=7)
    plt.tight_layout()
    return fig


def plot_ramp_shapes(templates, sfreq, tuner):
    """Shape of each event (time from the event in ms). A 'ramp_prev' is drawn for the
    typical (median) interval between the previous event and this one."""
    fig, ax = plt.subplots(figsize=(7, 3))
    for e, t in templates.items():
        if isinstance(t, PrevRamp):
            tm = t.find_closest(tuner.typical_interval(e, t.start_back))
            lags = (np.arange(len(tm)) - (len(tm) - 1)) * 1000 / sfreq
            lab = f"event {e} (ramp from event {e - t.start_back}, median interval)"
        else:
            tm = np.asarray(t.template)
            lags = (np.arange(len(tm)) - len(tm) // 2) * 1000 / sfreq
            lab = f"event {e}"
        ax.plot(lags, tm, marker="o", ms=2, label=lab)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("time from event (ms)")
    ax.set_ylabel("shape (1 at the event)")
    ax.legend(fontsize=8)
    plt.tight_layout()
    return fig