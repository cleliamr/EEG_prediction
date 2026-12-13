"""Load_simulated_data.py
======================

Load the simulated dataset and prepare it for our pipeline.

The simulation (see tutorial-1 and `simulations.simulate`) writes two files:
    <name>_raw.fif                        continuous EEG (events + noise)
    <name>_raw_generating_events.npy      MNE events array (sample, 0, id)

The event IDs of every trial are, in this order:
    1            stimulus
    2 ... n+1    the n simulated events (n = 4 in the tutorial)
    n+2          response (a source with amplitude 0: it only marks the RT)
so a trial has n_events + 2 markers. The sample of each marker is the centre of
the half-sine, which is the convention of HMP's event times.

What this module returns
------------------------
epoch_data : xarray Dataset (recording, epoch, channel, sample), same layout as in
             the real-data pipeline (post-stimulus samples are cut later, as before).
info       : MNE info of the epochs.
estimates  : event probabilities from an HMP model fitted on this data (the real
             pipeline loads them from estimates.pkl; here there is no such file, so
             we fit the model, as in the tutorial).
model      : the fitted EventModel.
true_times : array (n_trials, n_events + 1): true time of each event after the
             stimulus, and the RT as last column, in samples of `sfreq`.

All the calls to HMP are taken from the tutorial / `simulations.demo()`.
"""
import numpy as np

import hmp
from hmp.patterns import HalfSine
from hmp.patterndata import PatternData
from hmp.models import EventModel

try:                                    # simulations.py inside the hmp package ...
    from hmp import simulations
except ImportError:                     # ... or the standalone file of the tutorial
    import simulations


def true_event_times(events, n_events=4, sfreq_raw=500, sfreq=500):
    """True event times from the generating events.

    Returns (n_trials, n_events + 1): time of each event after the stimulus,
    then the RT, in samples of `sfreq`. Requires the 1..n+2 order in every trial,
    which is checked.
    """
    per_trial = n_events + 2
    n_trials = len(events) // per_trial
    ids = events[:, 2].reshape(n_trials, per_trial)
    if not (ids == np.arange(1, per_trial + 1)).all():
        raise ValueError("events are not ordered 1..n+2 in every trial")
    onsets = events[:, 0].reshape(n_trials, per_trial)
    return (onsets[:, 1:] - onsets[:, [0]]) * sfreq / sfreq_raw


def load_simulated(raw_file, events_file, n_events=4, sfreq=500,
                   tmin=-0.2, tmax=2, n_comp=3, fit=True):
    """Epoch the simulated recording, optionally fit HMP, and return the truth.

    raw_file, events_file : paths of <name>_raw.fif and <name>_raw_generating_events.npy
    n_events   : number of simulated events (4 in the tutorial)
    sfreq      : sampling rate of the epochs (the raw file is at 500 Hz)
    tmin, tmax : epoch window around the stimulus, in seconds (tmin < 0 keeps a
                 pre-stimulus baseline, which we use to baseline-correct)
    n_comp     : number of PCA components used by HMP (3 in the tutorial)
    fit        : False -> skip the HMP fit (estimates and model are None)
    """
    events = np.load(events_file)
    resp_trigger = int(events[:, 2].max())          # response = last source of each trial
    stim_resp = events[(events[:, 2] == 1) | (events[:, 2] == resp_trigger)]

    preprocessing = dict(sfreq=sfreq, lowpass=40, highpass=0.1,
                         reference="average", pick_channels="eeg")
    epoch_data, info = hmp.io.read_mne_raw(
        [raw_file],
        centering_id={"stimulus/dummy": 1},
        event_id={"response/dummy": resp_trigger},
        events_provided=[stim_resp],
        montage=simulations.sim_info().get_montage(),
        preprocessing_kwargs=preprocessing,
        epoching_kwargs=dict(tmin=tmin, tmax=tmax),
    )
    true_times = true_event_times(events, n_events, sfreq_raw=500, sfreq=sfreq)

    estimates = model = None
    if fit:
        base_data = hmp.basedata.default(
            epoch_data, duration_id="response_time", min_duration=0, max_duration=None,
            offsets=0.03, reject_amplitude=None, n_comp=n_comp, whiten=True)
        pattern_data = PatternData.from_basedata(base_data, pattern=HalfSine())
        model = EventModel(n_events=n_events)
        _, estimates = model.fit_transform(pattern_data)
    return epoch_data, info, estimates, model, true_times