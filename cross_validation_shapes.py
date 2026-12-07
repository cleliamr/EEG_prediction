"""cross_validation_shapes.py
===========================

New version of cross_validation.py, with DIFFERENT NAMES so both files can be
imported in the same notebook:

    old (cross_validation.py)   new (this file)
    -------------------------   ----------------------
    EventWidthCV                EventShapeCV
    kfold_masks                 shape_kfold_masks
    summarize_cv / best_widths  summarize_shape_cv / best_shapes
    plot_cv / make_templates    plot_shape_cv / EventShapeCV.templates_for

What is new: scalp maps averaged on the TRAINING trials (no leakage), and learned
shapes ("learned:25") next to half-sine widths.

Tune the shape (half-sine width, or a shape learned from the data) of each
event by cross-validation.

THE QUESTION
------------
"Which bump shape best describes each event?"  We let held-out REAL EEG decide:
the shape that predicts unseen trials best wins. Each event gets its own shape.

CANDIDATE SHAPES
----------------
    a number, e.g. 50    -> half-sine of that width in ms (HMP's assumption)
    "learned:25"         -> shape LEARNED from the training trials, +-25 samples
                            around the event (no regression: the EEG of the training
                            trials, aligned on the event and projected on the event's
                            scalp map, is averaged)

SCALP MAPS (weights)
--------------------
    maps="train_mean" (default): one map per participant and event, averaged over
                                 the TRAINING trials only -> no trial copies its own
                                 EEG, and validation/test trials are never used.
    maps="trial"               : old behaviour, one map per trial read from that
                                 trial's own EEG (leakage: scores are inflated).
                                 Kept only for comparison.
    maps="lstsq"               : maps (+ one offset per electrode) fitted by least
                                 squares on the TRAINING trials, per participant, all
                                 events jointly (overlapping events don't contaminate
                                 each other). Side analysis: these are no longer HMP's
                                 maps, but the best maps for the given event times and
                                 shapes.

THE PROCEDURE
-------------
1. A final TEST set of trials is set aside (`split_trials`) and never used for any choice.
2. On the remaining trials, K-fold cross-validation (`shape_kfold_masks`).
3. For event e and a candidate shape s (the other events keep their current shape),
   for every fold: maps (and learned shapes) are computed on the training trials,
   the validation trials are predicted, R2 is computed. Mean R2 over folds.
   The best shape of each event is the one with the highest mean R2.
4. `evaluate` computes maps (and learned shapes) on all non-test trials and scores
   the TEST set once.

THE MODEL
---------
pred[c, t] = sum_e W[e, c] * T_e(t)
    T_e(t)  : the bump of event e (half-sine or learned shape) centred on the HMP
              event time of that trial, clipped to [0, RT)
    W[e, c] : scalp map of event e (see SCALP MAPS)

USAGE (notebook)
----------------
    tuner = EventShapeCV(epoch_data, times, weights, epoch_data.sfreq)
    test_mask = split_trials(epoch_data, test_frac=0.2, seed=0)
    folds = shape_kfold_masks(epoch_data, k=5, seed=0, exclude=test_mask)
    grid = [20, 30, 50, 80, 120, 200, "learned:10", "learned:25", "learned:50"]
    cv, best = tuner.cross_validate(grid, folds, half_width="all", n_passes=3)
    plot_shape_cv(cv)
    res = tuner.evaluate(best, test_mask, half_width=12)
    templates = tuner.templates_for(best, ~test_mask)   # for simulate_from_hmpfit / plots

Everything is in microvolts.
"""
import numpy as np
import pandas as pd
from Scoring import per_channel

UV = 1e6  # volts -> microvolts


# =============================================================================
# 1. Cross-validation folds
# =============================================================================
def _shape_mask_np(mask):
    """Turns a trial mask into a plain numpy True/False grid.
    DataArray (recording, epoch) or array -> boolean numpy array."""
    if hasattr(mask, "dims"):
        mask = mask.transpose("recording", "epoch").values
    return np.asarray(mask, dtype=bool)


def shape_kfold_masks(epoch_data, k=5, seed=0, by="trial", exclude=None):
    """Split the trials into K folds. Each trial gets a fold number (0 to K−1), and the function returns K pairs (train, validation)

    by      : "trial"       -> random trials (mixed across participants).
              "participant" -> whole participants per fold (needs >= k participants).
    exclude : boolean (recording, epoch), True = trial kept out (e.g. test trials).

    Returns a list of K tuples (train_mask, val_mask), boolean DataArrays (recording, epoch).
    """
    import xarray as xr

    # Step 1: which trials can be used (the "pool")
    # .notnull().any(["channel", "sample"]) → for each trial: at least one non-NaN value on any electrode at any time
    pool = (epoch_data["data"].notnull().any(["channel", "sample"])
            .transpose("recording", "epoch").values).copy()
    if exclude is not None:     # Removes the excluded trials
        pool &= ~_shape_mask_np(exclude)

    # Step 2: give each trial a fold number
    rng = np.random.default_rng(seed)       # random number generator, with a fixed seed so same split every time.
    fold = np.full(pool.shape, -1, dtype=int)             # -1 = not in the pool
    # a) by random trials
    if by == "trial":
        idx = np.argwhere(pool)
        if len(idx) < k:       # Fewer trials than folds → impossible, clear error.
            raise ValueError(f"only {len(idx)} trials available for {k} folds")
        for j, o in enumerate(rng.permutation(len(idx))):   # trials in random order.
            fold[tuple(idx[o])] = j % k     # remainder of the division by k
    # b) whole participants: Stricter (it tests generalisation to new person), but you need at least K participants
    elif by == "participant":
        recs = np.where(pool.any(axis=1))[0] # participants have at least one usable trial
        if len(recs) < k:
            raise ValueError(f"only {len(recs)} participants available for {k} folds")
        for j, r in enumerate(rng.permutation(recs)):
            fold[r, pool[r]] = j % k       # all the trials of one participant go into the same fold
    else: # Any other value for by → error
        raise ValueError("by must be 'trial' or 'participant'")

    # Step 3: build the (train, validation) pairs
    coords = {"recording": epoch_data.recording, "epoch": epoch_data.epoch}

    def wrap(m):
        return xr.DataArray(m, dims=("recording", "epoch"), coords=coords)

    # validation =  trials of fold f (fold == f)
    # train = all the other usable trials (fold >= 0 = in the pool, and fold != f = not in fold f)
    return [(wrap((fold >= 0) & (fold != f)), wrap(fold == f)) for f in range(k)]


# =============================================================================
# 2. Small helpers
# =============================================================================
def as_shapes(widths, n_events):
    """# turns whatever you give it into the same format: a dictionary {event: shape}
    Number, string, list or dict -> dict {event: shape}."""
    # a) already gave a dictionary → return a copy of it
    if isinstance(widths, dict):
        return dict(widths)
    # b) gave a single value (like 50, or a string like "learned:25") → the same shape for every event
    if np.isscalar(widths) or isinstance(widths, str):
        return {e: widths for e in range(n_events)}
    return dict(enumerate(widths))


def is_learned_shape(spec):
    return isinstance(spec, str) and spec.startswith("learned:")


def learned_half_width(spec):
    return int(spec.split(":")[1])


class ShapeTemplate:
    """Template learned from the data; usable in simulate_from_hmpfit (needs `.template`)."""
    def __init__(self, template):
        self.template = np.asarray(template, dtype=float)

def pooled_r2(Y, P):
    """Pooled R2: one R2 per electrode (sklearn's r2_score, through Scoring.per_channel),
    averaged over electrodes. Y and P of shape (n_points, n_channels).
    Returns NaN when the prediction is undefined (e.g. ramp_prev for event 0), so the candidate is skipped."""
    ok = ~(np.isnan(Y).any(axis=1) | np.isnan(P).any(axis=1))   # points with no NaN
    if ok.sum() < 2:                                           # R2 undefined with < 2 points
        return np.nan
    return float(np.nanmean(per_channel(Y[ok].T, P[ok].T, "r2")))

# =============================================================================
# 3. The cross-validation engine
# =============================================================================
class EventShapeCV:
    """Holds the real EEG, the event times and the HMP weights in a compact form.

    Only samples from 0 to the RT of the trials HMP used are kept ("points"):
      Y[i]         : real EEG on all electrodes (microvolts)
      ri, ei, si   : participant, epoch (positions in epoch_data) and sample
    """

    def __init__(self, epoch_data, times, weights, sfreq, template_cls=None,
                 scale=UV, weights_scale=None, maps="train_mean"):
        """
        epoch_data : Dataset (recording, epoch, channel, sample); unused trials and
                     samples after the RT should be NaN.
        times      : hmp.utils.event_times(..., add_rt=True) (last column = RT).
        weights    : DataArray (channel, trial, event), PER TRIAL
                     (hmp.utils.event_channels(..., mean=False)).
        sfreq      : sampling frequency in Hz (use epoch_data.sfreq).
        maps       : "train_mean" (default) or "trial" (old behaviour, leakage).
        """
        if template_cls is None:
            from helper_functions import HalfSine as template_cls
        if maps not in ("train_mean", "trial", "lstsq"):
            raise ValueError("maps must be 'train_mean', 'trial' or 'lstsq'")
        self.sfreq, self.template_cls, self.maps = float(sfreq), template_cls, maps

        data = (epoch_data["data"].transpose("recording", "epoch", "channel", "sample")
                .values * scale)    # from Volt to microvolt
        R, E, C, S = data.shape
        self.shape = (R, E, S)

        # Event times and RT of every trial, on the (recording, epoch) grid
        other = [d for d in times.dims if d != "trial"][0]
        t = times.transpose("trial", other).values
        self.n_events = t.shape[1] - 1
        self.rec_idx = {str(r): i for i, r in enumerate(epoch_data.recording.values)}
        self.ep_idx = {int(e): i for i, e in enumerate(epoch_data.epoch.values)}
        self.ev_time = np.zeros((R, E, self.n_events), dtype=int)
        self.rt = np.zeros((R, E), dtype=int)              # 0 = trial not usable
        for i, (r, e) in enumerate(zip(times.recording.values, times.epoch.values)):
            ri, ei = self.rec_idx.get(str(r)), self.ep_idx.get(int(e))
            if ri is None or ei is None:
                continue
            self.ev_time[ri, ei] = t[i, :-1].astype(int)
            self.rt[ri, ei] = int(t[i, -1])
        self._trials = np.argwhere(self.rt > 0)

        # Valid points: before the RT, no NaN on any electrode
        before_rt = np.arange(S)[None, None, :] < self.rt[:, :, None]
        valid = ~np.isnan(data).any(axis=2) & before_rt
        self.ri, self.ei, self.si = np.nonzero(valid)
        self.Y = data[self.ri, self.ei, :, self.si]        # (n_points, n_channels)
        self.ev_time_pts = self.ev_time[self.ri, self.ei]  # (n_points, n_events)
        self.channels = epoch_data.channel.values
        self._tmpl, self._col = {}, {}

        # HMP weights per trial, on the (recording, epoch, event, channel) grid
        ws = scale if weights_scale is None else weights_scale
        self.W_trial = self._prepare_weights(weights, epoch_data, R, E, C) * ws

    def _prepare_weights(self, weights, epoch_data, R, E, C):
        """DataArray (channel, trial, event) -> array (R, E, n_events, C)."""
        # arranges the weights (HMP's scalp maps) in the same format as the EEG, so the map of any trial can be looked up easily.
        w = weights.reindex(channel=epoch_data.channel.values)
        if w.sizes["event"] != self.n_events:
            raise ValueError(f"{w.sizes['event']} events in weights, {self.n_events} in times")
        wv = w.transpose("trial", "event", "channel").values
        W = np.zeros((R, E, self.n_events, C))
        n_found = 0
        for i, (r, e) in enumerate(zip(weights.recording.values, weights.epoch.values)):
            ri, ei = self.rec_idx.get(str(r)), self.ep_idx.get(int(e))
            if ri is None or ei is None:
                continue
            W[ri, ei] = wv[i]
            n_found += 1
        if n_found != wv.shape[0]:
            print(f"warning: {wv.shape[0] - n_found} weight trials not in epoch_data")
        if np.isnan(W).any():
            raise ValueError("NaN in weights")
        return W

    # ---- scalp maps -----------------------------------------------------------
    def maps_from(self, train_mask):
        """Scalp maps (R, E, n_events, C) used to predict, given the training trials.

        maps="train_mean": per participant and event, the mean of the per-trial HMP
                           maps over the TRAINING trials, given to every trial.
        maps="trial"     : the per-trial maps (old behaviour, leakage).
        """
        if self.maps == "trial":
            return self.W_trial                    # ("lstsq" also starts from the train mean)
        train = _shape_mask_np(train_mask) & (self.rt > 0)
        W = np.zeros_like(self.W_trial)
        for r in range(self.shape[0]):
            if train[r].any():
                W[r] = self.W_trial[r][train[r]].mean(axis=0)   # (n_events, C), broadcast
        return W

    def fit_maps_lstsq(self, X, train_mask):
        """Least-squares maps on the training trials, per participant, all events jointly.

        Y ~ X @ B + b  ->  B (n_events, C) and b (C,) per participant.
        Returns W (R, E, n_events, C) and offsets (R, C).
        """
        train_pts = (_shape_mask_np(train_mask) & (self.rt > 0))[self.ri, self.ei]
        R, E, ne, C = self.W_trial.shape
        W = np.zeros((R, E, ne, C))
        b = np.zeros((R, C))
        for r in range(R):
            sel = train_pts & (self.ri == r)
            if sel.sum() <= ne + 1:
                continue
            Xr = np.column_stack([X[sel], np.ones(sel.sum())])        # + intercept
            coef = np.linalg.lstsq(Xr, self.Y[sel], rcond=None)[0]    # (ne + 1, C)
            W[r] = coef[:ne]
            b[r] = coef[ne]
        return W, b

    def _prediction_maps(self, X, W_mean, train_mask):
        """Maps (and offsets) used to predict: the train-mean maps, or least squares."""
        if self.maps == "lstsq":
            return self.fit_maps_lstsq(X, train_mask)
        return W_mean, None

    # ---- bump shapes ----------------------------------------------------------
    def _halfsine(self, width):
        key = float(width)
        if key not in self._tmpl:
            tmpl = np.asarray(self.template_cls(self.sfreq, width=width).template, dtype=float)
            # Guard against float noise: an exact number of samples gives exactly that many
            n = width * self.sfreq / 1000
            if abs(n - round(n)) < 1e-3:
                tmpl = tmpl[:int(round(n))]
            self._tmpl[key] = tmpl
        return self._tmpl[key]

    def learned_template(self, event, half_width, W, train_mask,
                         between_events=True, margin=4, min_frac=0.2):
        """Shape of `event` learned on the training trials (no regression).

        Every training point within +-half_width samples of the event is projected on
        the event's scalp map (one value per point), then averaged per lag.
        Normalised to 1 at the event time (like the half-sine peak).

        between_events : if True (default), in each trial only the samples BETWEEN the
                         previous and the next event are used (previous event = stimulus
                         onset for the first event, next event = RT for the last one),
                         minus `margin` samples on each side. This prevents the shape of
                         an event from absorbing its neighbours (e.g. event 0 picking up
                         events 1 and 2 with a +-400 ms window).
        margin         : samples kept away from the neighbouring events (default 4,
                         about half of a short bump at 256 Hz).
        min_frac       : lags covered by fewer than min_frac x the best-covered lag are
                         set to 0 (edges of the trial: too few trials, pure noise).
        """
        # Step 1: which points to use:
        train_pts = (_shape_mask_np(train_mask) & (self.rt > 0))[self.ri, self.ei]
        # True for the points that belong to a training trial used by HMP (rt > 0)

        t_ev = self.ev_time_pts[:, event] # for each point, time of this event in its own trial
        lag = self.si - t_ev #  distance between the point and the event
        sel = train_pts & (np.abs(lag) <= half_width) # Keeps training points within ±half_width samples of the event

        # Step 2: stay between the neighbouring events
        if between_events:
            # # time of previous event in the trial (for event 0: the stimulus, sample 0):
            prev_t = (self.ev_time_pts[:, event - 1] if event > 0
                      else np.zeros_like(t_ev))                         # stimulus onset
            # time of the next event (for the last event: the RT):
            next_t = (self.ev_time_pts[:, event + 1] if event < self.n_events - 1
                      else self.rt[self.ri, self.ei])                   # RT
            # allowed zone: from margin samples after the previous event, to margin samples before the next one
            lo = np.where(event > 0, prev_t + margin, prev_t)           # no margin at stimulus
            hi = np.where(event < self.n_events - 1, next_t - margin, next_t)
            sel &= (self.si >= np.minimum(lo, t_ev)) & (self.si <= np.maximum(hi, t_ev)) # Keeps only the points inside that zone

        # Step 3: one number per point, the projection on the map
        # For each kept point, the scalp map of this event (mean over the training trials):
        m = W[self.ri[sel], self.ei[sel], event]                        # (n_sel, C)

        # For each point: how much does the EEG on the 32 electrodes look like the event's map, and with which amplitude?
        with np.errstate(invalid="ignore", divide="ignore"):
            proj = np.einsum("pc,pc->p", self.Y[sel], m) / (m ** 2).sum(axis=1)
            # einsum("pc,pc->p", Y, m) = for each point, the sum over electrodes of EEG × map (a dot product);
            # divided by  sum of map² = normalised:
            # EEG exactly equal to the map gives 1, half of it gives 0.5, the opposite gives −1
        ok = np.isfinite(proj) # Removes the possible NaNs

        # Step 4: average by distance to the event
        n_lags = 2 * half_width + 1 # turns distances (−25…+25) into box numbers (0…50)
        # For each distance, sum of the projections of all points at that distance (all trials together):
        sums = np.bincount(lag[sel][ok] + half_width, weights=proj[ok], minlength=n_lags)
        # How many points fell at each distance:
        counts = np.bincount(lag[sel][ok] + half_width, minlength=n_lags)
        # Average projection at each distance:
        # = shape of the event over time (tc = "time course")
        # Distances with no points stay at 0.
        tc = np.divide(sums, counts, out=np.zeros(n_lags), where=counts > 0)

        # Step 5: clean up and normalise
        # Distances covered by too few points (less than 20 % of the best-covered distance) are set to 0:
        tc[counts < min_frac * counts.max()] = 0.0                      # too few trials
        # tc[half_width] = the value at the event (distance 0, in the middle):
        peak = tc[half_width] if tc[half_width] != 0 else 1.0
        # Divided by it, so shape = 1 at event (like  top of the half-sine)
        # Then shape × map gives exactly the map at the event
        return tc / peak

    def column(self, event, tmpl, key):
        """T_e(t) at every valid point for a given template (centred, clipped to [0, RT))."""
        if key in self._col:
            return self._col[key]
        L = len(tmpl)
        trace = np.zeros(self.shape)
        for ri, ei in self._trials:
            c, rt = int(self.ev_time[ri, ei, event]), int(self.rt[ri, ei])
            onset = c - L // 2
            offset = c + L // 2 + 1
            if L % 2 == 0:
                offset -= 1                               # keep exactly L samples
            on, off = max(onset, 0), min(offset, rt, self.shape[2])
            if off > on:
                trace[ri, ei, on:off] = tmpl[on - onset: L - (offset - off)]
        col = trace[self.ri, self.ei, self.si]
        self._col[key] = col
        return col

    def design(self, shapes, W, train_mask, fold_id):
        """Builds the matrix X, the input of _predict:
        One column per event, and in each column, the value of that event's bump at every point.
        Matrix X (n_points, n_events): one bump per event, with its own shape.
        Learned shapes are computed on `train_mask` (cached per fold)."""
        shapes = as_shapes(shapes, self.n_events)
        cols = []
        for e in range(self.n_events): #for each event
            s = shapes[e]
            # a) learned shape:
            if is_learned_shape(s):
                key = ("learned", e, learned_half_width(s), fold_id)
                # label for this column:
                # event e, window ±25, this fold (earned shape is computed from  training trials, and  differ in each fold)
                # -> used for the cache (self._col), so the column isn't recomputed every time.
                if key not in self._col:
                    # learns shape of event e on the training trials (train_mask), using the maps W
                    tmpl = self.learned_template(e, learned_half_width(s), W, train_mask)
                    # places this shape at the event's time in every trial, and stores result in the cache under key
                    self.column(e, tmpl, key)
                cols.append(self._col[key])
            # b) half-sine:
            else:
                cols.append(self.column(e, self._halfsine(s), ("hs", e, float(s))))
                # self._halfsine(s) = builds the half-sine of width s ms
                # self.column(...) = places it at the event's time in every trial
                # no fold_id: half-sine doesn't depend on  data, same in every fold and computed only once
        return np.column_stack(cols)

    # ---- windows, masks ---------------------------------------------------------
    def window(self, event, half_width):
        """Returns, for every point, True or False:
        True if the point is close to the given event, i.e. within ±half_width samples of it.
        Boolean over points: samples within +-half_width of the event time."""
        # self.si = the sample number of each point
        # self.ev_time_pts[:, event] = for each point, the time of this event in the point's trial
        return np.abs(self.si - self.ev_time_pts[:, event]) <= half_width

    def pts(self, trial_mask):
        """Converts a mask over trials into a mask over points.
        Boolean (recording, epoch) mask -> boolean mask over points."""
        return _shape_mask_np(trial_mask)[self.ri, self.ei]

    def _predict(self, X, sel, W, b=None):
        """Computes the predicted EEG at the selected points:
        for each point and each electrode, the sum over events of bump value × weight of that electrode.
        pred[c, t] = sum_e W[trial, e, c] * T_e(t) (+ offset b), on the points in `sel`."""
        Wp = W[self.ri[sel], self.ei[sel]]                 # (n_sel, n_events, C)
        # For each selected point, takes the scalp maps of its trial:
        # self.ri[sel] = its participant, self.ei[sel] = its trial

        P = np.einsum("pe,pec->pc", X[sel], Wp)
        # p = point, e = event, c = channel (electrode);
        # "pe,pec->pc" = for each point p and electrode c:
        # multiply bump value of event e by weight of event e on electrode c ] = X[p,e] x W[p,e,c]
        # then sum over e (the letter e disappears from the result)
        if b is not None: # With least squares only:
            P = P + b[self.ri[sel]]
            # adds each participant's offset per electrode ( intercept)
        return P

    # ---- cross-validation -------------------------------------------------------
    def cross_validate(self, widths_grid, folds, base_widths=50, half_width=None,
                       n_passes=1, verbose=True):
        """Find the best shape of each event (half-sine widths and/or learned shapes).

        widths_grid : candidates, e.g. [20, 50, 100, "learned:10", "learned:25"].
        folds       : output of `shape_kfold_masks`.
        base_widths : shapes of the other events at the start (number, string or dict).
        half_width  : half-size of the scoring window in samples, or "all" to score on
                      every sample before the RT. Default None: half of the widest
                      half-sine candidate.
        n_passes    : number of passes (events updated one after the other).

        Returns
        -------
        cv   : DataFrame, one row per (pass, event, shape, fold) and its R2.
        best : {event: best shape} from the last pass.
        """
        widths_grid = list(widths_grid)

        # defining scoring window around each event
        # half of the widest half-sine or 50/2, converted from ms to samples
        if half_width is None: # if no half_width given
            hs = [w for w in widths_grid if not is_learned_shape(w)] or [50]
            half_width = int(np.ceil(max(hs) / 1000 * self.sfreq / 2))
        current = as_shapes(base_widths, self.n_events)

        # each fold:
        # tr = training trials;
        # self.maps_from(tr) = scalp maps averaged over those training trials;
        # self.pts(va) = validation points
        fold_data = [(tr, self.maps_from(tr), self.pts(va)) for tr, va in folds]
        # before: val_pts = [self.pts(va) for _, va in folds]
        # train masks were not needed, as trials were thrown away (_): nothing was learned on train (no least square)

        if verbose:
            print(f"{len(folds)} folds, window = +-{half_width} samples, "
                  f"{len(widths_grid)} shapes, {self.n_events} events, maps = {self.maps}")

        # MAIN PART: search, event by event
        rows = [] # one row per (pass, event, shape, fold).
        previous = dict(current)    # keeps shapes from the previous pass, to know when to stop
        for p in range(1, n_passes + 1):    # Loop over the passes
            # One round over all the events: for each event in turn, try every candidate shape and keep the best
            for e in range(self.n_events):      # Loop over the events
                # decides which samples will count in the score ] score per trial or per event
                win = (np.ones(len(self.si), dtype=bool) if half_width == "all"
                       else self.window(e, half_width))
                for w in widths_grid:
                    cand = dict(current)
                    cand[e] = w     # shape of event e = w shape

                    # scoring a candidate:
                    for f, (tr, W_f, va) in enumerate(fold_data): # for each fold

                        X = self.design(cand, W_f, tr, f) # builds the bumps

                        W_p, b_p = self._prediction_maps(X, W_f, tr)
                        # maps used to predict: the train-mean maps (W_f), or the least-squares maps if maps="lstsq"
                        # b_p =  offsets (only for least squares, otherwise None)

                        sel = va & win # = validation points inside scoring window
                        # scoring:
                        r2 = pooled_r2(self.Y[sel], self._predict(X, sel, W_p, b_p))
                        rows.append({"pass": p, "event": e, "shape": str(w),
                                     "fold": f, "r2": r2, "_spec": w})
                # keeping the best shape for this event:
                cv = pd.DataFrame(rows)
                m = (cv[(cv["pass"] == p) & (cv["event"] == e)]
                     .groupby("shape")["r2"].mean())
                # Table of results → only this pass and this event → mean R² over the folds, for each shape

                best_label = m.idxmax() # shape with the highest mean R² as text
                current[e] = next(w for w in widths_grid if str(w) == best_label) # original value in the grid (correct type)
                if verbose:
                    print(f"pass {p}, event {e}: best shape {current[e]} "
                          f"(mean R2 = {m.max():.4f})")
            if current == previous: # a) f no shape changed, stop
                break
            previous = dict(current) # b) remember new shapes and do another pass
        return pd.DataFrame(rows), dict(current)

    # ---- events learned one after the other: old shapes or residual ---------------
    def cross_validate_residuals(self, widths_grid, folds, test_mask=None, min_frac=0.2,
                                 residual_widths=(10, 25, 50, 100), n_passes=3,
                                 criterion="ev", verbose=True):
        """Learn the events one after the other. For each event, the candidates are:
            - every shape of `widths_grid`, as in cross_validate (half-sine widths in ms,
              or "learned:N" learned on the REAL EEG, +-N samples around the event);
            - "residual": shape learned on the RESIDUAL (real EEG minus the events
              already kept), from the START OF THE TRIAL to the next event (RT for the
              last event), and kept only on that window;
            - "residual:N": the same, but only +-N samples around the event (still cut
              at the start of the trial and at the next event), for N in residual_widths.
        The candidate with the best explained variance per trial on the validation folds
        is kept; it is then removed from the EEG before the next event.
        criterion   : "ev" (default) = choose on the explained variance per trial;
                      "r2" = choose on the pooled R2 (as in cross_validate).

        widths_grid : e.g. [20, 50, 100, "learned:10", "learned:25"] ("residual" and
                      "residual:N" are added).
        residual_widths : the N of the "residual:N" candidates, in samples.
        n_passes    : number of passes. Pass 1 = one event after the other; in the next
                      passes every event is chosen again with all the others removed
                      (stops early when nothing changes).
        folds       : output of `shape_kfold_masks` (learn on train, choose on validation).
        test_mask   : optional; if given, the chosen shapes are relearned on all non-test
                      trials and the test trials are scored once.
        min_frac    : for "residual": lags seen in fewer than min_frac x the best-covered
                      lag are set to 0.

        Returns cv (one row per event, shape, fold), chosen {event: shape} and test (None,
        or a dict with 'r2_overall', 'ev_per_trial', 'prediction', 'test_points',
        'templates').
        """
        ne, C = self.n_events, self.Y.shape[1]      # ne = # of events, C = # of electrodes
        candidates = (list(widths_grid) + [f"residual:{n}" for n in residual_widths]
                      + ["residual"])
        usable = (self.rt > 0)[self.ri, self.ei]
        nxt = [self.ev_time_pts[:, e + 1] if e < ne - 1 else self.rt[self.ri, self.ei]
               for e in range(ne)]      # timepoint of next event: allows to define window for event shapes
        lag = [self.si - self.ev_time_pts[:, e] for e in range(ne)] # time difference of timepoints to event time
        res_win = [usable & (self.si < nxt[e]) for e in range(ne)]  # True for eacch point btwn start and next event

        def predict(kept, W, pts):
            """Sum of the kept events [(column, event)] on the points `pts`.
            kept        : list of events already kept"""
            P = np.zeros((int(pts.sum()), C))
            for col, e in kept:     # e = event, col: value of shape of event
                P += col[pts][:, None] * W[self.ri[pts], self.ei[pts], e]
                # col[pts] = values of shape at timepoints pts
                # W[self.ri[pts], self.ei[pts], e] = map of event for each time point pts (one value per electrode)
                # P = prediction of each electrodes at time points pts
            return P

        def learn(e, shape, W, train_mask, kept):
            """ Learn shape of candate: Column (bump of event e at every point) and template for one candidate."""
            if str(shape).startswith("residual"):       # for "residual" only
                win = res_win[e]        # window = from the start of the trial to the next event;
                if ":" in str(shape):   # for "residual:n": +-N samples around the event
                    win = win & (np.abs(lag[e]) <= int(str(shape).split(":")[1]))
                sel = self.pts(train_mask) & usable & win   # training points inside the window
                data = self.Y[sel] - predict(kept, W, sel)    # residual = real EEG - events already kept
                # project the residual on the event's map:
                # each point becomes one number, "how much of this event in each electrode":
                m = W[self.ri[sel], self.ei[sel], e]
                with np.errstate(invalid="ignore", divide="ignore"):
                    proj = np.einsum("pc,pc->p", data, m) / (m ** 2).sum(axis=1)
                ok = np.isfinite(proj)
                # average of these numbers at each lag from the event = the shape:
                H = max(int(np.abs(lag[e][win]).max()), 1)  # # biggest delay -> the shape goes from -H to +H
                idx = lag[e][sel][ok] + H  # shift lags to bin indices 0..2H (bincount needs >= 0); bin H = event
                sums = np.bincount(idx, weights=proj[ok], minlength=2 * H + 1) # sum of projections per lag
                counts = np.bincount(idx, minlength=2 * H + 1)  # number of points per lag
                tmpl = np.divide(sums, counts, out=np.zeros(2 * H + 1), where=counts > 0) # mean per lag = the shape (0 if no point)

                tmpl[counts < min_frac * counts.max()] = 0.0 # lags seen in too few trials are set to 0

                # place the shape in every trial, centred on the event, cut to its window
                col = self.column(e, tmpl, ("tmp", e)) * win  # kept only on its window
                self._col.pop(("tmp", e))
                return col, tmpl

            if is_learned_shape(shape):   # no residual, on whole real EEG
                tmpl = self.learned_template(e, learned_half_width(shape), W, train_mask)
                col = self.column(e, tmpl, ("tmp", e))
                self._col.pop(("tmp", e))
                return col, tmpl

            tmpl = self._halfsine(shape)                      # half-sine (does not depend on data)
            return self.column(e, tmpl, ("hs", e, float(shape))), tmpl


        # cross-validation: event by event, choose the shape, keep it, go on.
        # Pass 1: the events not fitted yet are absent. Later passes: each event is
        # chosen again, with ALL the other events (from the previous choices) removed.

        # one entry per fold: its training trials, its train-mean maps, its validation
        # points, and the shapes kept so far {event: column}
        folds = [{"tr": tr, "W": self.maps_from(tr), "val": self.pts(va), "kept": {}}
                 for tr, va in folds]
        rows, history = [], []                     # rows: every score; history: the choices of every pass
        for p in range(1, n_passes + 1):           # passes over all the events
            chosen = {}                            # shape chosen for each event in this pass
            for e in range(ne):                    # events one after the other
                cols = {}                          # column of every candidate, per fold
                for s in candidates:               # try every candidate shape
                    for f, d in enumerate(folds):  # in every fold
                        others = [(c, k) for k, c in d["kept"].items() if k != e]   # all OTHER kept events
                        col, _ = learn(e, s, d["W"], d["tr"], others)                # learn the shape on the training folds
                        cols[str(s), f] = col
                        r2 = pooled_r2(self.Y[d["val"]], predict(others + [(col, e)], d["W"], d["val"]))  # score on the validation fold
                        rows.append({"pass": p, "event": e, "shape": str(s), "fold": f,
                                     "r2": r2})
                if p > 1:                          # from pass 2: also try keeping the current shape
                    for f, d in enumerate(folds):
                        others = [(c, k) for k, c in d["kept"].items() if k != e]
                        cols["keep", f] = d["kept"][e]
                        r2 = pooled_r2(self.Y[d["val"]], predict(others + [(d["kept"][e], e)], d["W"], d["val"]))
                        rows.append({"pass": p, "event": e, "shape": "keep", "fold": f,
                                     "r2": r2})
                cv = pd.DataFrame(rows)
                # mean validation R2 over the folds, for every candidate of this event and pass
                mean_r2 = cv[(cv["pass"] == p) & (cv["event"] == e)].groupby("shape")["r2"].mean()
                best = mean_r2.idxmax()                                              # best candidate
                chosen[e] = (history[-1][e] if best == "keep"                        # "keep": same shape as last pass
                             else next(s for s in candidates if str(s) == best))     # otherwise: the candidate itself
                for f, d in enumerate(folds):
                    d["kept"][e] = cols[best, f]      # replaces this event's previous shape
                if verbose:
                    print(f"pass {p}, event {e}: best {chosen[e]} (R2 {mean_r2[best]:.4f})")
            history.append(chosen)                    # remember this pass's choices
            if p > 1 and chosen == history[-2]:       # nothing changed: stop
                break

        # final test: redo the same passes on all non-test trials, score the test trials
        test = None
        if test_mask is not None:
            tr = ~_shape_mask_np(test_mask)                        # all non-test trials
            W, kept, templates = self.maps_from(tr), {}, {}        # their maps; shapes rebuilt below
            for choice in history:                                 # replay every pass, in order
                for e in range(ne):
                    others = [(c, k) for k, c in kept.items() if k != e]
                    kept[e], tmpl = learn(e, choice[e], W, tr, others)   # relearn the chosen shape
                    templates[e] = ShapeTemplate(tmpl)                  # for simulate_from_hmpfit
            te = self.pts(test_mask)                               # test points
            P = predict([(c, k) for k, c in kept.items()], W, te)  # prediction with all events
            r2 = pooled_r2(self.Y[te], P)
            test = {"r2_overall": r2, "prediction": P,
                    "test_points": te, "templates": templates}
            if verbose:
                print(f"test: R2 pooled = {r2:.4f}")
        return pd.DataFrame(rows), chosen, test

    # ---- final evaluation -------------------------------------------------------
    def evaluate(self, widths, test_mask, half_width, train_mask=None):
        """Score the test trials. Maps and learned shapes are computed on `train_mask`
        (default: every usable trial that is not in the test set).

        Returns a dict with 'widths', 'r2_overall' (all test samples, mean over
        electrodes), 'r2_overall_per_channel', 'r2_event_windows' (event,).
        """
        # Defines the training trials for the final evaluation:
        # by default, every trial that isn't in the test set (the whole 80 %) ~ = "not"
        if train_mask is None:
            train_mask = ~_shape_mask_np(test_mask)      # turns a trial mask into a plain numpy True/False grid
                                                         # = Which trials to learn the shape from: only training trials
        widths = as_shapes(widths, self.n_events)
        W = self.maps_from(train_mask) # scalp maps = mean over the training trials, per participant
        X = self.design(widths, W, train_mask, "eval") # Builds the bumps
        W_p, b_p = self._prediction_maps(X, W, train_mask) # Predict: the mean maps (W), or the least-squares maps + offsets if maps="lstsq".

        # Test points → prediction → R² per electrode:
        te = self.pts(test_mask)
        overall = per_channel(self.Y[te].T, self._predict(X, te, W_p, b_p).T, "r2")

        # R² in a window around each event (test points only):
        per_event = []
        for e in range(self.n_events):
            sel = te & self.window(e, half_width)
            per_event.append(pooled_r2(self.Y[sel], self._predict(X, sel, W_p, b_p)))

        self._col = {k: v for k, v in self._col.items() if k[-1] != "eval"} # removing eval: not reusing learned shapes
        return {"widths": widths, "r2_overall": float(np.nanmean(overall)),
                "r2_overall_per_channel": overall,
                "r2_event_windows": np.array(per_event),
                "prediction": self._predict(X, te, W_p, b_p),     # (n_test_points, C)
                "test_points": te}

    def templates_for(self, widths, train_mask):
        """Gives the chosen shapes in a usable form.
        {event: template object} for simulate_from_hmpfit, learned shapes computed
        on `train_mask` (e.g. ~test_mask)."""
        widths = as_shapes(widths, self.n_events)
        W = self.maps_from(train_mask)
        out = {}
        for e, s in widths.items():
            if is_learned_shape(s):
                out[e] = ShapeTemplate(self.learned_template(e, learned_half_width(s), W, train_mask))
            else:
                out[e] = ShapeTemplate(self._halfsine(s))
        return out


# =============================================================================
# 4. Reading the results
# =============================================================================
def summarize_shape_cv(cv, pass_=None):
    """Mean, std and standard error of the CV R2 for every (event, shape)."""
    last = cv["pass"].max() if pass_ is None else pass_
    s = (cv[cv["pass"] == last].groupby(["event", "shape"])["r2"]
         .agg(["mean", "std", "count"]).reset_index())
    s["se"] = s["std"] / np.sqrt(s["count"])
    return s


def best_shapes(cv, pass_=None):
    """{event: shape with the highest mean CV R2}."""
    s = summarize_shape_cv(cv, pass_)
    out = {}
    for r in s.loc[s.groupby("event")["mean"].idxmax()].itertuples():
        out[int(r.event)] = r.shape
    return out

def _shape_order(labels):
    """Half-sine widths first (numeric order), then learned shapes, then residual
    shapes (residual:N, then residual), then 'keep'."""
    num = sorted([l for l in labels if l.replace(".", "", 1).isdigit()], key=float)
    lea = sorted([l for l in labels if l.startswith("learned")], key=lambda l: int(l.split(":")[1]))
    res = sorted([l for l in labels if l.startswith("residual:")], key=lambda l: int(l.split(":")[1]))
    end = [l for l in ("residual", "keep") if l in labels]
    return num + lea + res + end

def plot_shape_cv(cv, pass_=None):
    """One panel per event: mean CV R2 (+- standard error over folds) per shape,
    best shape in red."""
    import matplotlib.pyplot as plt
    s = summarize_shape_cv(cv, pass_)
    best = best_shapes(cv, pass_)
    events = sorted(s["event"].unique())
    fig, axes = plt.subplots(1, len(events), figsize=(3.6 * len(events), 3),
                             sharey=True, squeeze=False)
    for ax, e in zip(axes[0], events):
        d = s[s["event"] == e].set_index("shape").loc[_shape_order(s[s["event"] == e]["shape"].tolist())]
        x = np.arange(len(d))
        colors = ["red" if lab == best[e] else "C0" for lab in d.index]
        ax.errorbar(x, d["mean"], yerr=d["se"], fmt="none", ecolor="gray", capsize=3)
        ax.scatter(x, d["mean"], c=colors, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels(d.index, rotation=90, fontsize=7)
        ax.set_title(f"Event {e}: best {best[e]}")
    axes[0][0].set_ylabel("CV R2")
    plt.tight_layout()
    return fig


def plot_shape_templates(templates, sfreq):
    """Plot the shape of each event (e.g. from tuner.templates_for(best, ~test_mask))."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3))
    for e, t in templates.items():
        tm = np.asarray(t.template)
        lags = (np.arange(len(tm)) - len(tm) // 2) * 1000 / sfreq
        ax.plot(lags, tm, marker="o", ms=2, label=f"event {e}")
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("time from event (ms)")
    ax.set_ylabel("shape (1 at the event)")
    ax.legend()
    plt.tight_layout()
    return fig


def accumulation_shape(drift_rate, n_sim=2000, time_steps=3000, noise_std=0.1,
                       threshold=1.0, seed=0):
    """Average evidence-accumulation trace, aligned on the decision (threshold crossing).

    Same process as helper_functions.EvidenceAccumulation: a random walk
    (one step per sample, mean `drift_rate`, sd `noise_std`) until |evidence| reaches
    `threshold`, flipped if it reaches the negative bound. The traces are aligned on
    their crossing time and averaged (before its start a trace is 0: no evidence yet).
    Returns an array indexed by "samples before the decision": [0] = decision time.
    """
    rng = np.random.default_rng(seed)
    ev = np.cumsum(rng.normal(drift_rate, noise_std, (n_sim, time_steps)), axis=1)
    cross = np.abs(ev) >= threshold
    ok = cross.any(axis=1)                                 # traces that reach the bound
    ev, t = ev[ok], np.argmax(cross[ok], axis=1)           # first crossing of each trace
    ev *= np.sign(ev[np.arange(len(t)), t])[:, None]       # negative bound -> flipped
    out = np.zeros(t.max() + 1)
    for trace, ti in zip(ev, t):
        out[:ti + 1] += trace[:ti + 1][::-1]               # [0] = crossing, [k] = k before
    return out / len(t)


def compare_shapes(templates, sfreq, chosen=None, hs_widths=range(20, 601, 10),
                   drift_rates=(0.0, 0.005, 0.01, 0.02), noise_stds=(0.1, 0.05, 0.03, 0.02, 0.01),
                   plot=True):
    """Compare each learned shape with a half-sine and with an evidence-accumulation ramp.

    For every event, two reference shapes are fitted to the learned one, both placed
    like in the model (relative to the event time):
      - half-sine centred on the event, width w in `hs_widths` (ms);
      - accumulation ramp: average evidence-accumulation trace aligned on the
        decision (= the event), as in EvidenceAccumulation, then back to 0 after the
        event (slow rise, sharp drop); drift rate in `drift_rates` and noise in
        `noise_stds` (with threshold 1, the noise mostly sets how long the rise is:
        0.1, the value of EvidenceAccumulation, gives a rise of ~25-50 samples).
    For each family the parameter with the highest correlation is kept. The
    correlation is computed where either shape is non-zero. The plot shows the learned
    shape with the closer of the two references; the table gives both.

    templates : {event: template} (ShapeTemplate or array), e.g. tuner.templates_for(...)
    sfreq     : sampling rate (epoch_data.sfreq).
    chosen    : optional {event: shape label}, for the plot titles.

    Returns a DataFrame, one row per event: best half-sine width and its correlation,
    length of the best ramp (ms above 10 % of its peak before the event) and its
    correlation, its (drift rate, noise), and which one is closer.
    """
    ramps = {(d, n): accumulation_shape(d, noise_std=n)         # computed once
             for d in drift_rates for n in noise_stds}
    rows, fits = [], {}
    for e, tp in sorted(templates.items()):
        y = np.asarray(getattr(tp, "template", tp), dtype=float)
        k = np.arange(len(y)) - len(y) // 2                    # samples from the event
        x = k * 1000 / sfreq                                   # ms from the event

        def corr(ref):
            keep = (y != 0) | (ref != 0)                       # where either is non-zero
            if keep.sum() < 3 or ref[keep].std() == 0 or y[keep].std() == 0:
                return np.nan
            return float(np.corrcoef(y[keep], ref[keep])[0, 1])

        def best_fit(make, params):
            scores = [(corr(make(p)), p) for p in params]
            scores = [s for s in scores if np.isfinite(s[0])]
            return max(scores) if scores else (np.nan, None)

        halfsine = lambda w: np.where(np.abs(x) < w / 2, np.cos(np.pi * x / w), 0.0)

        def ramp(d):
            r, before = ramps[d], -k                           # samples before the event
            inside = (before >= 0) & (before < len(r))
            return np.where(inside, r[np.clip(before, 0, len(r) - 1)], 0.0)

        r_hs, w_hs = best_fit(halfsine, hs_widths)
        r_rp, d_rp = best_fit(ramp, list(ramps))
        if d_rp is not None:                                   # rise duration of the best ramp
            rr = ramps[d_rp]
            L_rp = int(np.argmax(rr < 0.1 * rr[0])) * 1000 / sfreq    # ms above 10 % of the peak
        else:
            L_rp = None
        fits[e] = (x, y, halfsine(w_hs) if w_hs else None, ramp(d_rp) if d_rp is not None else None)
        rows.append({"event": e, "shape": None if chosen is None else str(chosen[e]),
                     "half-sine width (ms)": w_hs, "corr half-sine": r_hs,
                     "ramp length (ms)": None if L_rp is None else round(L_rp),
                     "corr accumulation": r_rp,
                     "drift rate": None if d_rp is None else d_rp[0],
                     "noise": None if d_rp is None else d_rp[1],
                     "closer to": "half-sine" if r_hs >= r_rp else "accumulation"})

    if plot:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(fits), figsize=(4 * len(fits), 2.8))
        for ax, (e, (x, y, hs, rp)), row in zip(np.atleast_1d(axes), fits.items(), rows):
            nz = np.nonzero(y)[0]
            lo, hi = nz.min(), nz.max()
            pad = max(3, (hi - lo) // 10)
            sl = slice(max(lo - pad, 0), min(hi + pad, len(y) - 1) + 1)
            ax.plot(x[sl], y[sl], color="black", lw=2, label="learned")
            if row["closer to"] == "half-sine":                  # only the closer reference
                ref, col = hs, "C0"
                lab = f"half-sine {row['half-sine width (ms)']} ms (r={row['corr half-sine']:.2f})"
            else:
                ref, col = rp, "C3"
                lab = f"ramp {row['ramp length (ms)']} ms (r={row['corr accumulation']:.2f})"
            if ref is not None:                                   # scale the reference to the shape
                a = (y @ ref) / (ref @ ref) if ref @ ref > 0 else 0
                ax.plot(x[sl], a * ref[sl], color=col, lw=1.4, ls="--", label=lab)
            ax.axvline(0, color="grey", lw=0.6)
            ax.axhline(0, color="grey", lw=0.4)
            ax.set_title(f"event {e}" + (f": {row['shape']}" if row["shape"] else ""), fontsize=10)
            ax.set_xlabel("time from event (ms)")
            ax.legend(fontsize=7)
        np.atleast_1d(axes)[0].set_ylabel("shape")
        plt.tight_layout()
        plt.show()
    return pd.DataFrame(rows).set_index("event").round(3)

def mix_halfsine_ramp(template, sfreq, hs_widths=range(20, 201, 10),
                      drift_rates=(0.0, 0.005, 0.01, 0.02), noise_stds=(0.1, 0.05, 0.03, 0.02),
                      plot=True, title=None):
    """Fit the learned shape as a * half-sine + b * accumulation ramp (+ constant), by least
    squares, for every half-sine width and ramp; keep the best fit (highest R2).
    If plot: the learned shape, the fit, and its two components."""
    y = np.asarray(getattr(template, "template", template), dtype=float)
    k = np.arange(len(y)) - len(y) // 2                 # samples from the event
    x = k * 1000 / sfreq                                # ms from the event
    keep = y != 0
    best = None
    for (d, n) in [(d, n) for d in drift_rates for n in noise_stds]:
        r = accumulation_shape(d, noise_std=n)
        before = -k
        ramp = np.where((before >= 0) & (before < len(r)), r[np.clip(before, 0, len(r) - 1)], 0.0)
        for w in hs_widths:
            hs = np.where(np.abs(x) < w / 2, np.cos(np.pi * x / w), 0.0)
            X = np.column_stack([hs[keep], ramp[keep], np.ones(keep.sum())])
            coef, *_ = np.linalg.lstsq(X, y[keep], rcond=None)
            r2 = 1 - ((y[keep] - X @ coef) ** 2).sum() / ((y[keep] - y[keep].mean()) ** 2).sum()
            if best is None or r2 > best["R2"]:
                best = {"R2": r2, "half-sine width (ms)": w, "a (half-sine)": coef[0],
                        "b (ramp)": coef[1], "constant": coef[2],
                        "ramp length (ms)": round(int(np.argmax(r < 0.1 * r[0])) * 1000 / sfreq),
                        "drift rate": d, "noise": n, "_hs": hs, "_ramp": ramp}

    if plot:
        import matplotlib.pyplot as plt
        hs_part = best["a (half-sine)"] * best["_hs"]
        ramp_part = best["b (ramp)"] * best["_ramp"]
        fit = np.where(keep, hs_part + ramp_part + best["constant"], 0.0)
        nz = np.nonzero(y)[0]
        lo, hi = nz.min(), nz.max()
        pad = max(3, (hi - lo) // 10)
        sl = slice(max(lo - pad, 0), min(hi + pad, len(y) - 1) + 1)
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.plot(x[sl], y[sl], color="black", lw=2, label="learned")
        ax.plot(x[sl], fit[sl], color="C2", lw=1.5, label=f"fit (R2={best['R2']:.2f})")
        ax.plot(x[sl], hs_part[sl], color="C0", ls="--", lw=1.2,
                label=f"half-sine {best['half-sine width (ms)']} ms (a={best['a (half-sine)']:.2f})")
        ax.plot(x[sl], ramp_part[sl], color="C3", ls="--", lw=1.2,
                label=f"ramp {best['ramp length (ms)']} ms (b={best['b (ramp)']:.2f})")
        ax.axvline(0, color="grey", lw=0.6)
        ax.axhline(0, color="grey", lw=0.4)
        ax.set_xlabel("time from event (ms)")
        ax.set_ylabel("shape")
        if title:
            ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7)
        plt.tight_layout()
        plt.show()

    return pd.Series({k_: v for k_, v in best.items() if not k_.startswith("_")}).round(3)