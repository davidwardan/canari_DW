import copy

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

from canari import DataProcess, Model, SKF
from canari.component import (
    Autoregression,
    FoundationModel,
    LocalAcceleration,
    LocalTrend,
    WhiteNoise,
)

HORIZON = 5


def make_data(num_time_steps=120):
    return make_data_processor(num_time_steps).get_splits()


def make_data_processor(num_time_steps=120):
    time = pd.date_range("2020-01-01", periods=num_time_steps, freq="h")
    values = np.sin(np.arange(num_time_steps) * 2 * np.pi / 24)
    data = pd.DataFrame({"values": values}, index=time)
    data.index.name = "date_time"
    return DataProcess(
        data=data, train_split=0.5, validation_split=0.2, output_col=[0]
    )


class RecordingPredictor:
    """Constant predictor that logs the context it is given at each call."""

    def __init__(self):
        self.context_lengths = []
        self.contexts = []

    def __call__(self, context, horizon):
        self.context_lengths.append(len(context))
        self.contexts.append(np.asarray(context).copy())
        return np.zeros(horizon), np.full(horizon, 0.1)


def test_forecaster_called_once_per_horizon():
    predictor = RecordingPredictor()
    foundation_model = FoundationModel(forecaster=predictor, horizon=HORIZON, context=[0.0] * 24)
    train_data, _, _, all_data = make_data()
    model = Model(LocalTrend(), foundation_model, WhiteNoise(std_error=0.1))
    model.auto_initialize_baseline_states(train_data["y"][0:24])

    num_time_steps = len(all_data["y"])
    model.filter(data=all_data)

    assert len(predictor.context_lengths) == int(np.ceil(num_time_steps / HORIZON))


def test_context_grows_with_foundation_model_posterior():
    predictor = RecordingPredictor()
    foundation_model = FoundationModel(forecaster=predictor, horizon=HORIZON, context=[0.0] * 24)
    train_data, _, _, all_data = make_data()
    model = Model(LocalTrend(), foundation_model, WhiteNoise(std_error=0.1))
    model.auto_initialize_baseline_states(train_data["y"][0:24])

    _, _, states = model.filter(data=all_data)

    # One point is appended per filtered time step, so the context grows by
    # exactly `horizon` between two consecutive calls.
    growth = np.diff(predictor.context_lengths)
    npt.assert_array_equal(growth, np.full(len(growth), HORIZON))
    assert len(foundation_model.context) == 24 + len(all_data["y"])

    # The appended values are the foundation-model + white-noise posteriors.
    foundation_model_posterior = states.get_mean(
        states_name="foundation model", states_type="posterior"
    ) + states.get_mean(states_name="white noise", states_type="posterior")
    npt.assert_allclose(foundation_model.context[24:], foundation_model_posterior, rtol=1e-10)


def test_reset_restores_initial_context():
    predictor = RecordingPredictor()
    foundation_model = FoundationModel(forecaster=predictor, horizon=HORIZON, context=[0.0] * 24)
    train_data, _, _, all_data = make_data()
    model = Model(LocalTrend(), foundation_model, WhiteNoise(std_error=0.1))
    model.auto_initialize_baseline_states(train_data["y"][0:24])

    model.filter(data=all_data)
    foundation_model.reset()
    assert len(foundation_model.context) == 24


def test_max_context_len_caps_the_context():
    predictor = RecordingPredictor()
    foundation_model = FoundationModel(
        forecaster=predictor, horizon=HORIZON, context=[0.0] * 24, max_context_len=30
    )
    train_data, _, _, all_data = make_data()
    model = Model(LocalTrend(), foundation_model, WhiteNoise(std_error=0.1))
    model.auto_initialize_baseline_states(train_data["y"][0:24])

    model.filter(data=all_data)

    assert max(predictor.context_lengths) == 30


def test_skf_shares_one_foundation_model_across_transition_models():
    predictor = RecordingPredictor()
    foundation_model = FoundationModel(forecaster=predictor, horizon=HORIZON, context=[0.0] * 24)
    train_data, _, _, all_data = make_data()
    noise = WhiteNoise(std_error=0.1)
    skf = SKF(
        norm_model=Model(LocalTrend(), foundation_model, noise),
        abnorm_model=Model(LocalAcceleration(), foundation_model, noise),
        std_transition_error=1e-4,
        norm_to_abnorm_prob=1e-4,
    )
    skf.auto_initialize_baseline_states(train_data["y"][0:24])

    # Like lstm_net, the component is shared with the SKF through 'norm_norm', so
    # that the external predictor is queried once per horizon, not once per model.
    assert skf.model["norm_norm"].foundation_model is foundation_model
    assert skf.foundation_model is foundation_model

    num_time_steps = len(all_data["y"])
    skf.filter(data=all_data)

    assert len(predictor.context_lengths) == int(np.ceil(num_time_steps / HORIZON))
    assert predictor.context_lengths[-1] == 24 + HORIZON * (
        len(predictor.context_lengths) - 1
    )
    # SKF.filter rewinds to time step 0 before returning, context included.
    assert len(foundation_model.context) == 24


def test_foundation_model_rejects_invalid_configuration():
    with pytest.raises(ValueError):
        FoundationModel(forecaster=lambda context, horizon: (0, 0), horizon=0)

    foundation_model = FoundationModel(
        forecaster=lambda context, horizon: (np.zeros(2), np.zeros(2)), horizon=3
    )
    with pytest.raises(ValueError):
        foundation_model.predict()


def test_split_at_by_index_and_by_time():
    _, _, _, all_data = make_data()

    context_data, filter_data = DataProcess.split_at(all_data, 40)
    assert len(context_data["y"]) == 40
    assert len(filter_data["y"]) == len(all_data["y"]) - 40
    assert filter_data["start_date"] == all_data["time"][40]
    npt.assert_array_equal(
        np.concatenate([context_data["y"], filter_data["y"]]), all_data["y"]
    )

    by_time_context, by_time_filter = DataProcess.split_at(
        all_data, all_data["time"][40]
    )
    npt.assert_array_equal(by_time_context["y"], context_data["y"])
    npt.assert_array_equal(by_time_filter["y"], filter_data["y"])


@pytest.mark.parametrize("split_point", [0, 120, 500])
def test_split_at_rejects_out_of_range(split_point):
    _, _, _, all_data = make_data()
    with pytest.raises(ValueError):
        DataProcess.split_at(all_data, split_point)


def test_initialize_from_context_seeds_context_and_baseline():
    _, _, _, all_data = make_data()
    context_data, _ = DataProcess.split_at(all_data, 60)

    predictor = RecordingPredictor()
    foundation_model = FoundationModel(forecaster=predictor, horizon=HORIZON)
    model = Model(LocalTrend(), foundation_model, WhiteNoise(std_error=0.1))
    model.initialize_from_context(context_data["y"])

    # The context holds the segment with its linear trend removed, which is the
    # quantity the component appends once filtering starts.
    trend, slope, _, _ = DataProcess.decompose_data(context_data["y"].flatten())
    npt.assert_allclose(foundation_model.context, context_data["y"].flatten() - trend)

    # The baseline is placed at the *end* of the context, i.e. where filtering resumes.
    npt.assert_allclose(model.mu_states[model.get_states_index("level")], trend[-1])
    npt.assert_allclose(model.mu_states[model.get_states_index("trend")], slope)


def test_filtering_starts_after_the_context_segment():
    _, _, _, all_data = make_data()
    context_data, filter_data = DataProcess.split_at(all_data, 60)

    predictor = RecordingPredictor()
    foundation_model = FoundationModel(forecaster=predictor, horizon=HORIZON)
    model = Model(LocalTrend(), foundation_model, WhiteNoise(std_error=0.1))
    model.initialize_from_context(context_data["y"])
    mu_preds, _, states = model.filter(data=filter_data)

    num_filtered = len(filter_data["y"])
    assert len(mu_preds) == num_filtered
    assert len(states.mu_posterior) == num_filtered

    # The context segment is never filtered: it costs no call and is only context.
    assert len(predictor.context_lengths) == int(np.ceil(num_filtered / HORIZON))
    assert predictor.context_lengths[0] == 60
    assert len(foundation_model.context) == 60 + num_filtered


def test_skf_filtering_starts_after_the_context_segment():
    _, _, _, all_data = make_data()
    context_data, filter_data = DataProcess.split_at(all_data, 60)

    predictor = RecordingPredictor()
    foundation_model = FoundationModel(forecaster=predictor, horizon=HORIZON)
    noise = WhiteNoise(std_error=0.1)
    skf = SKF(
        norm_model=Model(LocalTrend(), foundation_model, noise),
        abnorm_model=Model(LocalAcceleration(), foundation_model, noise),
        std_transition_error=1e-4,
        norm_to_abnorm_prob=1e-4,
    )
    skf.initialize_from_context(context_data["y"])
    filter_prob, states = skf.filter(data=filter_data)

    num_filtered = len(filter_data["y"])
    assert len(filter_prob) == num_filtered
    assert len(states.mu_posterior) == num_filtered
    assert predictor.context_lengths[0] == 60
    assert predictor.context_lengths[-1] == 60 + HORIZON * (
        len(predictor.context_lengths) - 1
    )
    # SKF.filter rewinds to time step 0 before returning, context included.
    assert len(foundation_model.context) == 60


class CountingPredictor(RecordingPredictor):
    """Predictor whose block `k` (0-based call count) has mean `k`, so that the
    foundation-model prior shows which block served each time step."""

    def __call__(self, context, horizon):
        super().__call__(context, horizon)
        return np.full(horizon, float(len(self.contexts) - 1)), np.full(horizon, 0.1)


def make_model(predictor, horizon=HORIZON, context=(0.0,) * 24, **kwargs):
    foundation_model = FoundationModel(
        forecaster=predictor, horizon=horizon, context=list(context), **kwargs
    )
    model = Model(LocalTrend(), foundation_model, WhiteNoise(std_error=0.1))
    return model, foundation_model


def foundation_model_prior(model, states):
    return states.get_mean(states_name="foundation model", states_type="prior")


def test_set_memory_at_start_replays_the_same_filter():
    predictor = RecordingPredictor()
    train_data, _, _, all_data = make_data()
    model, foundation_model = make_model(predictor)
    model.auto_initialize_baseline_states(train_data["y"][0:24])

    mu_first, _, _ = model.filter(data=all_data)
    model.smoother()
    first_calls = list(predictor.contexts)
    model.set_memory(time_step=0)
    assert len(foundation_model.context) == 24

    predictor.contexts.clear()
    mu_second, _, _ = model.filter(data=all_data)
    assert len(predictor.contexts) == len(first_calls)
    npt.assert_allclose(predictor.contexts[0], first_calls[0])
    assert all(
        len(a) == len(b) for a, b in zip(predictor.contexts, first_calls)
    )


def test_set_memory_mid_block_resumes_the_same_block():
    predictor = CountingPredictor()
    train_data, _, _, all_data = make_data()
    model, foundation_model = make_model(predictor)
    model.auto_initialize_baseline_states(train_data["y"][0:24])

    _, _, states = model.filter(data=all_data)
    first_prior = foundation_model_prior(model, states).copy()
    first_context = list(foundation_model.context)
    model.smoother()

    time_step = 2 * HORIZON + 1  # second step of the third block
    model.set_memory(time_step=time_step)
    # The context ends with the posterior of `time_step`, never a later one.
    npt.assert_allclose(foundation_model.context, first_context[: 24 + time_step + 1])

    num_calls = len(predictor.contexts)
    resume_data = DataProcess.split_at(all_data, time_step + 1)[1]
    _, _, states = model.filter(data=resume_data)
    replay_prior = foundation_model_prior(model, states)

    # The rest of the third block comes from the cached forecast, not a new call ...
    remaining = HORIZON - (time_step % HORIZON) - 1
    npt.assert_array_equal(replay_prior[:remaining], first_prior[time_step + 1 : 3 * HORIZON])
    # ... and the next call starts exactly at the next block boundary.
    assert predictor.context_lengths[num_calls] == 24 + 3 * HORIZON
    assert len(predictor.contexts) - num_calls == int(
        np.ceil((len(resume_data["y"]) - remaining) / HORIZON)
    )


def test_skf_filter_is_repeatable():
    predictor = RecordingPredictor()
    train_data, _, _, all_data = make_data()
    foundation_model = FoundationModel(forecaster=predictor, horizon=HORIZON, context=[0.0] * 24)
    noise = WhiteNoise(std_error=0.1)
    skf = SKF(
        norm_model=Model(LocalTrend(), foundation_model, noise),
        abnorm_model=Model(LocalAcceleration(), foundation_model, noise),
        std_transition_error=1e-4,
        norm_to_abnorm_prob=1e-4,
    )
    skf.auto_initialize_baseline_states(train_data["y"][0:24])
    skf.save_initial_states()

    first_prob, _ = skf.filter(data=all_data)
    first_calls = list(predictor.contexts)
    skf.load_initial_states()
    predictor.contexts.clear()
    second_prob, _ = skf.filter(data=all_data)

    npt.assert_allclose(second_prob, first_prob)
    assert len(predictor.contexts) == len(first_calls)
    for second, first in zip(predictor.contexts, first_calls):
        npt.assert_allclose(second, first)


def test_max_context_len_bounds_the_stored_context():
    predictor = RecordingPredictor()
    model, foundation_model = make_model(predictor, context=np.arange(50.0), max_context_len=30)
    npt.assert_array_equal(foundation_model.context, np.arange(20.0, 50.0))

    _, _, _, all_data = make_data()
    model.filter(data=all_data)
    assert len(foundation_model.context) == 30
    assert set(predictor.context_lengths) == {30}

    foundation_model.set_context(np.arange(40.0))
    assert len(foundation_model.context) == 30


def test_model_copy_has_independent_foundation_model_state():
    predictor = RecordingPredictor()
    train_data, _, _, all_data = make_data()
    model, foundation_model = make_model(predictor)
    model.auto_initialize_baseline_states(train_data["y"][0:24])
    model.filter(data=DataProcess.split_at(all_data, 12)[0])
    context, offset = list(foundation_model.context), foundation_model.offset

    model_copy = copy.deepcopy(model)
    assert model_copy.foundation_model is not foundation_model
    assert model_copy.foundation_model.forecaster is predictor
    model_copy.forecast(data=DataProcess.split_at(all_data, 12)[1])

    assert foundation_model.context == context
    assert foundation_model.offset == offset


def test_generate_time_series_paths_are_independent():
    horizon = 3
    predictor = RecordingPredictor()
    model, foundation_model = make_model(predictor, horizon=horizon, context=[0.0] * 4)
    start_state = foundation_model.get_state()

    num_time_steps = 7  # not a multiple of the horizon
    model.generate_time_series(num_time_series=2, num_time_steps=num_time_steps)

    calls_per_path = int(np.ceil(num_time_steps / horizon))
    assert len(predictor.contexts) == 2 * calls_per_path
    first_path = predictor.contexts[:calls_per_path]
    second_path = predictor.contexts[calls_per_path:]
    for path in (first_path, second_path):
        # Each path starts from the same context and feeds its samples back.
        npt.assert_array_equal(path[0], [0.0] * 4)
        assert [len(c) for c in path] == [4, 4 + horizon, 4 + 2 * horizon]
        assert np.any(path[-1][4:] != 0.0)

    end_state = foundation_model.get_state()
    npt.assert_array_equal(end_state["context"], start_state["context"])
    assert end_state["offset"] == start_state["offset"]
    assert end_state["block_mu"] is None


def test_initialize_from_context_without_baseline_keeps_the_level():
    data = np.full(30, 5.0)
    foundation_model = FoundationModel(forecaster=lambda c, h: (np.full(h, c[-1]), np.ones(h)))
    model = Model(foundation_model, WhiteNoise(std_error=0.1))
    model.initialize_from_context(data)
    npt.assert_allclose(foundation_model.context, data)

    filter_data = {
        "x": np.empty((3, 0)),
        "y": np.full((3, 1), 5.0),
        "time": pd.date_range("2020-01-01", periods=3, freq="h"),
    }
    mu_preds, _, _ = model.filter(data=filter_data)
    npt.assert_allclose(mu_preds[0], 5.0)


def test_initialize_from_context_single_observation():
    model, foundation_model = make_model(RecordingPredictor(), context=())
    model.initialize_from_context(np.array([3.0]))
    npt.assert_allclose(model.mu_states[model.get_states_index("level")], 3.0)
    npt.assert_allclose(model.mu_states[model.get_states_index("trend")], 0.0)
    npt.assert_allclose(foundation_model.context, [0.0])


def test_split_at_partial_date_label():
    _, _, _, all_data = make_data()  # hourly index starting 2020-01-01
    context_data, filter_data = DataProcess.split_at(all_data, "2020-01-02")
    assert len(context_data["y"]) == 24
    assert filter_data["time"][0] == pd.Timestamp("2020-01-02")


def test_model_rejects_two_foundation_model_components():
    forecaster = lambda c, h: (np.zeros(h), np.ones(h))
    with pytest.raises(ValueError):
        Model(
            LocalTrend(),
            FoundationModel(forecaster=forecaster),
            FoundationModel(forecaster=forecaster),
            WhiteNoise(std_error=0.1),
        )


def test_name_is_the_hidden_state_name():
    import matplotlib

    matplotlib.use("Agg")
    from canari import plot_states

    predictor = CountingPredictor()
    data_processor = make_data_processor()
    train_data, _, _, all_data = data_processor.get_splits()
    foundation_model = FoundationModel(
        forecaster=predictor, name="chronos2-small", horizon=HORIZON, context=[0.0] * 24
    )
    model = Model(LocalTrend(), foundation_model, WhiteNoise(std_error=0.1))
    model.auto_initialize_baseline_states(train_data["y"][0:24])
    assert model.states_name == ["level", "trend", "chronos2-small", "white noise"]

    _, _, states = model.filter(data=all_data)
    prior = states.get_mean(states_name="chronos2-small", states_type="prior")
    npt.assert_array_equal(prior, np.arange(len(prior)) // HORIZON)

    _, axes = plot_states(
        data_processor=data_processor, states=states, states_to_plot=["chronos2-small"]
    )
    assert np.atleast_1d(axes)[0].get_ylabel() == "chronos2-small"


def test_named_foundation_model_in_skf():
    predictor = RecordingPredictor()
    train_data, _, _, all_data = make_data()
    foundation_model = FoundationModel(
        forecaster=predictor, name="chronos2-small", horizon=HORIZON, context=[0.0] * 24
    )
    noise = WhiteNoise(std_error=0.1)
    skf = SKF(
        norm_model=Model(LocalTrend(), foundation_model, noise),
        abnorm_model=Model(LocalAcceleration(), foundation_model, noise),
        std_transition_error=1e-4,
        norm_to_abnorm_prob=1e-4,
    )
    skf.auto_initialize_baseline_states(train_data["y"][0:24])
    _, states = skf.filter(data=all_data)

    assert "chronos2-small" in skf.states_name
    assert len(predictor.contexts) == int(np.ceil(len(all_data["y"]) / HORIZON))
    assert len(states.get_mean(states_name="chronos2-small")) == len(all_data["y"])


def test_name_must_not_clash_with_another_state():
    forecaster = lambda c, h: (np.zeros(h), np.ones(h))
    with pytest.raises(ValueError):
        Model(LocalTrend(), FoundationModel(forecaster=forecaster, name="level"))


@pytest.mark.parametrize(
    "noise_components, noise_states",
    [
        ([], []),
        ([WhiteNoise(std_error=0.1)], ["white noise"]),
        ([Autoregression(phi=0.5, std_error=0.1)], ["autoregression"]),
        (
            # AGVI: only the "autoregression" state is observed
            [
                Autoregression(
                    phi=0.5,
                    mu_states=[0.0, 0.0, 0.0, 0.01],
                    var_states=[0.01, 0.01, 1e-6, 0.01],
                )
            ],
            ["autoregression"],
        ),
        (
            [Autoregression(phi=0.5, std_error=0.1), WhiteNoise(std_error=0.1)],
            ["autoregression", "white noise"],
        ),
    ],
)
def test_context_gets_foundation_model_plus_noise_posterior(
    noise_components, noise_states
):
    train_data, _, _, all_data = make_data()
    foundation_model = FoundationModel(
        forecaster=RecordingPredictor(), horizon=HORIZON, context=[0.0] * 24
    )
    model = Model(LocalTrend(), foundation_model, *noise_components)
    model.auto_initialize_baseline_states(train_data["y"][0:24])
    _, _, states = model.filter(data=all_data)

    expected = sum(
        states.get_mean(states_name=name, states_type="posterior")
        for name in ["foundation model"] + noise_states
    )
    npt.assert_allclose(foundation_model.context[24:], expected, rtol=1e-10)
    # The noise posteriors are not all zero, so the test tells the two apart.
    for name in noise_states:
        assert np.any(states.get_mean(states_name=name, states_type="posterior") != 0)


def test_skf_load_dict_restores_the_context():
    predictor = RecordingPredictor()
    foundation_model = FoundationModel(forecaster=predictor, horizon=HORIZON)
    noise = WhiteNoise(std_error=0.1)
    skf = SKF(
        norm_model=Model(LocalTrend(), foundation_model, noise),
        abnorm_model=Model(LocalAcceleration(), foundation_model, noise),
        std_transition_error=1e-4,
        norm_to_abnorm_prob=1e-4,
    )
    skf.initialize_from_context(np.arange(30.0))
    context = list(foundation_model.context)

    loaded = SKF.load_dict(skf.get_dict())
    assert loaded.foundation_model is not foundation_model
    loaded.foundation_model.predict()
    npt.assert_allclose(predictor.contexts[0], context)
    assert foundation_model.context == context


def test_model_load_dict_has_independent_foundation_model_state():
    predictor = RecordingPredictor()
    train_data, _, _, all_data = make_data()
    model, foundation_model = make_model(predictor)
    model.auto_initialize_baseline_states(train_data["y"][0:24])
    filter_data, forecast_data = DataProcess.split_at(all_data, 12)
    model.filter(data=filter_data)
    context, offset = list(foundation_model.context), foundation_model.offset

    loaded = Model.load_dict(model.get_dict())
    assert loaded.foundation_model is not foundation_model
    assert loaded.foundation_model.forecaster is predictor
    loaded.initialize_states_history()
    loaded.forecast(data=forecast_data)

    assert foundation_model.context == context
    assert foundation_model.offset == offset


def test_initial_baseline_variances():
    # auto_initialize_baseline_states keeps the library's default variances ...
    model = Model(LocalAcceleration(), WhiteNoise(std_error=0.1))
    model.auto_initialize_baseline_states(np.sin(np.arange(50) / 3))
    npt.assert_allclose(np.diag(model.var_states)[:3], [1e-2, 1e-2, 1e-5])

    # ... while initialize_from_context uses tighter ones
    model = Model(LocalAcceleration(), FoundationModel(forecaster=RecordingPredictor()))
    model.initialize_from_context(np.sin(np.arange(50) / 3))
    npt.assert_allclose(np.diag(model.var_states)[:3], [1e-5, 1e-5, 1e-6])


def make_skf(foundation_model):
    noise = WhiteNoise(std_error=0.1)
    return SKF(
        norm_model=Model(LocalTrend(), foundation_model, noise),
        abnorm_model=Model(LocalAcceleration(), foundation_model, noise),
        std_transition_error=1e-4,
        norm_to_abnorm_prob=1e-4,
    )


def test_skf_load_dict_keeps_the_reset_context():
    foundation_model = FoundationModel(forecaster=RecordingPredictor(), horizon=HORIZON)
    skf = make_skf(foundation_model)
    skf.initialize_from_context(np.arange(30.0))

    loaded = SKF.load_dict(skf.get_dict())
    loaded.foundation_model.reset()
    foundation_model.reset()
    assert len(foundation_model.context) == 30
    assert loaded.foundation_model.context == foundation_model.context


def ones_forecaster(context, horizon):
    return np.ones(horizon), np.full(horizon, 0.1)


@pytest.mark.parametrize("loader", ["model", "skf"])
def test_loaded_forecast_block_is_independent(loader):
    foundation_model = FoundationModel(forecaster=ones_forecaster, horizon=HORIZON)
    if loader == "model":
        model = Model(LocalTrend(), foundation_model, WhiteNoise(std_error=0.1))
        foundation_model.predict()  # partway into a block
        loaded = Model.load_dict(model.get_dict())
    else:
        skf = make_skf(foundation_model)
        skf.initialize_from_context(np.arange(30.0))
        foundation_model.predict()  # partway into a block
        loaded = SKF.load_dict(skf.get_dict())

    # Changing a returned mean changes neither the cached block nor the source
    mu, _ = loaded.foundation_model.predict()
    mu[0] = 42.0
    assert loaded.foundation_model.block_mu[1] == 1.0
    assert foundation_model.predict()[0][0] == 1.0
