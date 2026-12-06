"""EWMA coupling, Gaussian inference, and workflow tests for EwmaConstraint."""

import copy
import importlib.util
import inspect
import pickle

import numpy as np
import pandas as pd
import pytest

from canari import DataProcess, Model, SKF
from canari.component import (
    Autoregression,
    EwmaConstraint,
    FoundationModel,
    LocalAcceleration,
    LocalLevel,
    LocalTrend,
    LstmNetwork,
    Periodic,
    WhiteNoise,
)

# Combinations with other branches' features run only where those features exist.
HAS_RSR = importlib.util.find_spec("canari.rsr") is not None
HAS_SKF_ONLINE_TRAINING = "train_lstm" in inspect.signature(SKF.filter).parameters


def data(n=16):
    return {
        "x": np.empty((n, 0), dtype=np.float32),
        "y": (0.2 + np.sin(np.arange(n) * 0.5)).astype(np.float32)[:, None],
        "time": np.arange(n),
    }


def make_model(constrained=True, smoother=True, **kwargs):
    components = [
        LocalTrend(std_error=0.03, mu_states=[0.1, 0.005], var_states=[0.2, 0.01]),
        LstmNetwork(num_hidden_unit=4, manual_seed=11, smoother=smoother),
        WhiteNoise(std_error=0.1),
    ]
    if constrained:
        components.append(EwmaConstraint(fast_span=4, slow_span=16, **kwargs))
    return Model(*components)


def memory_indices(model, constraint):
    return [model.get_states_index(name) for name in constraint.states_name]


def fix_lstm_output(net, mu, var):
    """Replace the LSTM forward by fixed output moments."""
    net.forward = lambda **_: (np.array([mu]), np.array([var]))


def record_lstm_messages(net):
    """Record the learning messages sent to the LSTM instead of applying them."""
    messages = []
    net.set_delta_z = lambda dm, dv: messages.append((dm.item(), dv.item()))
    net.backward = lambda: None
    net.step = lambda: None
    return messages


def condition_reference(mu, var, matrix, observed, noise):
    """Independent Schur-complement reference (the implementation uses Joseph form)."""
    cross = var @ matrix.T
    gain = np.linalg.solve(matrix @ cross + noise, cross.T).T
    return mu + gain @ (observed - matrix @ mu), var - gain @ cross.T


def reference_transition(model):
    """Build the joint transition directly from the EWMA recurrence."""
    transition = model.transition_matrix.copy()
    source = model.get_states_index("lstm")
    injection = np.zeros((model.num_states, 1))
    injection[source] = 1
    for constraint in model.ewma_constraints:
        for index, rho in zip(memory_indices(model, constraint), constraint.rhos):
            transition[index, :] = 0
            transition[index, index] = rho
            injection[index] = 1 - rho
    noise = model.process_noise_matrix.copy()
    noise[source, source] = 0
    return transition, injection, noise


def test_joint_prediction_matches_independent_linear_transform():
    model = make_model(tau_mean=None, tau_slope=None)
    rng = np.random.default_rng(903)
    n = model.num_states
    mean = rng.normal(size=(n, 1))
    a = rng.normal(size=(n, n))
    covariance = a @ a.T + np.eye(n)
    model.set_states(mean, covariance)
    transition, injection, noise = reference_transition(model)
    raw_mean, raw_var = 1.3, 0.8
    expected_mean = transition @ mean + injection * raw_mean
    expected_cov = (
        transition @ covariance @ transition.T
        + noise
        + raw_var * injection @ injection.T
    )

    _, _, actual_mean, actual_cov = model.forward(
        mu_lstm_pred=np.array([raw_mean]), var_lstm_pred=np.array([raw_var])
    )
    np.testing.assert_allclose(actual_mean, expected_mean, atol=1e-12)
    np.testing.assert_allclose(actual_cov, expected_cov, atol=1e-12)

    model.initialize_states_history()
    model._set_posterior_states(actual_mean, actual_cov)
    model.save_states_history()
    np.testing.assert_allclose(
        model.states.cov_states[-1], covariance @ transition.T, atol=1e-12
    )


TWO_OBSERVATIONS = (0.8, -0.1)


def assert_two_step_smoother_matches(model, transition, mu1, cov1, mu2, cov2):
    """Filter and smooth two steps, then compare with their full joint Gaussian."""
    n = model.num_states
    constraint = model.ewma_constraints[0]
    c, r = constraint.constraint_observation(n, memory_indices(model, constraint))
    one_h = np.vstack([c, model.observation_matrix])
    k = len(one_h)
    h = np.zeros((2 * k, 2 * n))
    h[:k, :n] = h[k:, n:] = one_h
    observation_noise = np.zeros((2 * k, 2 * k))
    observation_noise[: k - 1, : k - 1] = np.diag(r)
    observation_noise[k : 2 * k - 1, k : 2 * k - 1] = np.diag(r)
    observed = np.zeros((2 * k, 1))
    observed[[k - 1, 2 * k - 1], 0] = TWO_OBSERVATIONS
    cross = cov1 @ transition.T
    expected_mu, expected_cov = condition_reference(
        np.vstack([mu1, mu2]),
        np.block([[cov1, cross], [cross.T, cov2]]),
        h,
        observed,
        observation_noise,
    )
    model.filter(
        {
            "x": np.empty((2, 0)),
            "y": np.array(TWO_OBSERVATIONS)[:, None],
            "time": np.arange(2),
        },
        train_lstm=False,
    )
    model.rts_smoother(0)
    for step in range(2):
        sl = slice(step * n, (step + 1) * n)
        np.testing.assert_allclose(
            model.states.mu_smooth[step], expected_mu[sl], atol=1e-10
        )
        np.testing.assert_allclose(
            model.states.var_smooth[step], expected_cov[sl, sl], atol=1e-10
        )
        assert np.linalg.eigvalsh(model.states.var_smooth[step]).min() > -1e-12


def test_two_step_smoother_matches_full_joint_gaussian():
    model = make_model(tau_mean=0.04, tau_slope=0.01)
    transition, injection, noise = reference_transition(model)
    raw = [(0.4, 0.8), (-0.2, 0.6)]
    mu1 = transition @ model.mu_states + injection * raw[0][0]
    cov1 = (
        transition @ model.var_states @ transition.T
        + noise
        + raw[0][1] * injection @ injection.T
    )
    mu2 = transition @ mu1 + injection * raw[1][0]
    cov2 = (
        transition @ cov1 @ transition.T + noise + raw[1][1] * injection @ injection.T
    )
    outputs = iter(raw)
    model.lstm_net.forward = lambda **_: tuple(np.array([v]) for v in next(outputs))
    assert_two_step_smoother_matches(model, transition, mu1, cov1, mu2, cov2)


def test_two_step_smoother_with_linear_source_matches_full_joint_gaussian():
    # The source has its own dynamics: l_t = l_{t-1} + eta_t, so the EWMAs
    # m_t = rho m_{t-1} + (1 - rho) l_t depend on l_{t-1} and on eta_t.
    std_level = 0.3
    model = Model(
        LocalLevel(std_error=std_level, mu_states=[0.5], var_states=[0.4]),
        WhiteNoise(std_error=0.1),
        EwmaConstraint(
            source="level", fast_span=4, slow_span=16, tau_mean=0.04, tau_slope=0.01
        ),
    )
    level = model.get_states_index("level")
    transition = model.transition_matrix.copy()
    level_noise = np.zeros((model.num_states, 1))
    level_noise[level] = 1
    for index, rho in zip(
        memory_indices(model, model.ewma_constraints[0]),
        model.ewma_constraints[0].rhos,
    ):
        transition[index, level] = 1 - rho
        level_noise[index] = 1 - rho
    noise = model.process_noise_matrix.copy()
    noise[level, level] = 0
    noise += std_level**2 * level_noise @ level_noise.T
    mu1 = transition @ model.mu_states
    cov1 = transition @ model.var_states @ transition.T + noise
    mu2 = transition @ mu1
    cov2 = transition @ cov1 @ transition.T + noise
    assert_two_step_smoother_matches(model, transition, mu1, cov1, mu2, cov2)


@pytest.mark.parametrize("observed", [0.9, np.nan])
def test_learning_messages_include_constraint_and_real_observation(observed):
    model = make_model(tau_mean=0.025, tau_slope=0.005)
    raw_mu, raw_var = 0.7, 0.6
    fix_lstm_output(model.lstm_net, raw_mu, raw_var)
    messages = record_lstm_messages(model.lstm_net)
    model.filter({"x": np.empty((1, 0)), "y": np.array([[observed]]), "time": [0]})
    dm, dv = messages[0]
    index = model.get_states_index("lstm")
    assert raw_mu + raw_var * dm == pytest.approx(model.mu_states[index, 0], abs=2e-7)
    assert raw_var + raw_var**2 * dv == pytest.approx(
        model.var_states[index, index], abs=2e-7
    )
    assert abs(dm) > 1e-5 and dv < 0


def test_disabled_constraints_preserve_predictions_and_learning():
    original = make_model(constrained=False)
    augmented = make_model(tau_mean=None, tau_slope=None)
    results = []
    for model in (original, augmented):
        model.lstm_net.num_samples = 20
        model.lstm_net.train()
        results.append(model.filter(data())[:2])
    np.testing.assert_allclose(results[0], results[1], rtol=2e-5, atol=2e-6)
    for layer in original.lstm_net.state_dict():
        for expected, actual in zip(
            original.lstm_net.state_dict()[layer],
            augmented.lstm_net.state_dict()[layer],
        ):
            np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)


def test_frozen_weights_keep_constraints_active():
    model = make_model(smoother=False)
    before = copy.deepcopy(model.lstm_net.state_dict())
    mean, std, _ = model.filter(data(), train_lstm=False)
    assert before == model.lstm_net.state_dict()
    assert np.all(np.isfinite(mean)) and np.all(std > 0)
    assert np.any(model.mu_states[model._ewma_indices] != 0)
    assert not np.allclose(model._mu_states_transition, model.mu_states_prior)


def test_forecast_applies_constraints():
    model = make_model(smoother=False)
    model.filter(data(), train_lstm=False)
    _, _, states = model.forecast(data(4))
    prior = np.hstack(states.mu_prior[-4:])
    posterior = np.hstack(states.mu_posterior[-4:])
    assert not np.allclose(prior, posterior)


def test_deterministic_source_and_memories_are_not_conditioned():
    model = make_model()
    model.forward(mu_lstm_pred=np.array([2.0]), var_lstm_pred=np.array([0.0]))
    model.backward(0.7)
    index = model.get_states_index("lstm")
    assert model.mu_states_posterior[index, 0] == 2
    assert model.var_states_posterior[index, index] == 0


def test_linear_source_and_multiple_constraints_are_order_independent():
    level = LocalLevel(std_error=0.1, mu_states=[1], var_states=[0.2])
    ar = Autoregression(phi=0.8, std_error=0.2)
    constraints = [
        EwmaConstraint(source="level"),
        EwmaConstraint(source="autoregression"),
    ]
    first = Model(level, ar, WhiteNoise(), *constraints)
    second = Model(constraints[1], ar, constraints[0], WhiteNoise(), level)
    for model in (first, second):
        model.filter(data(), train_lstm=False)
        model.smoother()
    for state in first.states_name:
        np.testing.assert_allclose(
            first.states.get_mean(state, "smooth"),
            second.states.get_mean(state, "smooth"),
            atol=1e-9,
        )


def test_offline_training_resets_ewma_at_epoch_start():
    num_steps = 60
    series = pd.DataFrame(
        {"values": 0.2 + np.sin(np.arange(num_steps) * 0.5)},
        index=pd.date_range("2000-01-01", periods=num_steps, freq="D"),
    )
    train, validation, _, _ = DataProcess(
        data=series, train_split=0.8, validation_split=0.2, output_col=[0]
    ).get_splits()
    model = make_model()
    before = copy.deepcopy(model.lstm_net.state_dict())
    for _ in range(2):
        mean, std, _ = model.lstm_train(train, validation, white_noise_decay=False)
        assert np.all(np.isfinite(mean)) and np.all(std > 0)
        np.testing.assert_array_equal(model.mu_states[model._ewma_indices], 0)
        np.testing.assert_array_equal(model.var_states[model._ewma_indices, :], 0)
        np.testing.assert_array_equal(model.var_states[:, model._ewma_indices], 0)
    assert before != model.lstm_net.state_dict()


def test_serialization_preserves_constraint_and_next_prediction():
    model = make_model()
    model.lstm_net.num_samples = 20
    model.lstm_net.eval()
    model.filter(data(8), train_lstm=False)
    model.lstm_net.set_lstm_states(model.lstm_net.get_lstm_states(7))
    restored = Model.load_dict(pickle.loads(pickle.dumps(model.get_dict())))
    np.testing.assert_allclose(restored.mu_states, model.mu_states)
    np.testing.assert_allclose(restored.var_states, model.var_states)
    assert restored.ewma_constraints[0].source == "lstm"
    restored.initialize_states_history()
    restored.lstm_net.num_samples = 20
    restored.lstm_net.eval()
    expected = model.forecast(data(3))
    actual = restored.forecast(data(3))
    np.testing.assert_allclose(actual[:2], expected[:2], rtol=1e-6, atol=1e-7)


def test_slope_calibration_for_steady_ramp():
    constraint = EwmaConstraint(source="level", fast_span=4, slow_span=16, dt=0.5)
    model = Model(LocalLevel(), constraint)
    slope, intercept = 0.03, 0.2
    memory = intercept - slope * constraint.lags
    for t in range(1, 15):
        value = intercept + slope * constraint.dt * t
        memory = constraint.rhos * memory + constraint.weights * value
    mean = np.array([[value], *[[v] for v in memory]])
    matrix, _ = constraint.constraint_observation(
        model.num_states, memory_indices(model, constraint)
    )
    assert (matrix @ mean)[1, 0] == pytest.approx(slope)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fast_span": 0},
        {"fast_span": 48},
        {"slow_span": np.inf},
        {"dt": 0},
        {"dt": np.nan},
        {"tau_mean": 0},
        {"tau_slope": -1},
        {"tau_slope": np.nan},
        {"tau_mean": 1e200},
        {"tau_mean": 1e-200},
        {"source": ""},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        EwmaConstraint(**kwargs)


def test_missing_duplicate_and_recursive_source_rejected():
    with pytest.raises(ValueError, match="Unknown EwmaConstraint source"):
        Model(LocalLevel(), EwmaConstraint())
    with pytest.raises(ValueError, match="distinct source"):
        Model(LocalLevel(), EwmaConstraint("level"), EwmaConstraint("level"))
    with pytest.raises(ValueError, match="another EWMA"):
        Model(LocalLevel(), EwmaConstraint("level"), EwmaConstraint("level ewma fast"))


def abnormal_model(*constraints):
    return Model(
        LocalAcceleration(),
        LstmNetwork(num_hidden_unit=4, manual_seed=11),
        WhiteNoise(std_error=0.1),
        *constraints,
    )


def test_switching_filter_requires_matching_constraints():
    with pytest.raises(ValueError, match="matching EwmaConstraint"):
        SKF(make_model(), abnormal_model())
    with pytest.raises(ValueError, match="matching EwmaConstraint"):
        SKF(make_model(constrained=False), abnormal_model(EwmaConstraint()))


def test_switching_filter_reindexes_constraints_after_alignment():
    skf = SKF(make_model(), abnormal_model(EwmaConstraint(fast_span=4, slow_span=16)))
    for model in skf.model.values():
        constraint = model.ewma_constraints[0]
        fast, slow = memory_indices(model, constraint)
        source = model.get_states_index("lstm")
        np.testing.assert_allclose(
            model._ewma_coupling[[fast, slow], source], constraint.weights
        )
    probability, states = skf.filter(data())
    skf.smoother()
    assert np.all(np.isfinite(probability))
    assert np.any(np.hstack(states.mu_posterior)[skf.model["norm_norm"]._ewma_indices])


@pytest.mark.skipif(not HAS_RSR, reason="needs online LSTM learning (canari.rsr)")
@pytest.mark.parametrize(
    "strategy",
    ["cached_filtered", "cached_smoothed", "replay_filtered", "replay_smoothed"],
)
def test_rsr_keeps_constraints_active_and_remains_causal(strategy):
    model = make_model()
    mean, std, states = model.rsr_filter(
        data(10), start=3, window_len=3, end=7, strategy=strategy, include_warmup=True
    )
    assert len(mean) == len(std) == len(states.mu_prior) == 7
    assert np.all(np.isfinite(mean)) and np.all(std > 0)
    assert np.any(np.hstack(states.mu_posterior)[model._ewma_indices])
    changed = data(10)
    changed["y"][6:] += 100
    causal = make_model().rsr_filter(
        changed, start=3, window_len=3, end=7, strategy=strategy, include_warmup=True
    )
    np.testing.assert_array_equal(mean, causal[0])


@pytest.mark.skipif(not HAS_RSR, reason="needs online LSTM learning (canari.rsr)")
@pytest.mark.parametrize("strategy", ["replay_filtered", "replay_smoothed"])
def test_rsr_replays_windows_from_joint_memories(strategy):
    model = make_model()
    starts, smoothed = [], []
    original_filter, original_smoother = model.filter, model.rts_smoother

    def record_filter(window, train_lstm=True):
        starts.append((model.mu_states.copy(), model.var_states.copy()))
        return original_filter(window, train_lstm=train_lstm)

    def record_smoother(step, *args, **kwargs):
        original_smoother(step, *args, **kwargs)
        if step == 0:
            smoothed.append(
                (model.states.mu_smooth[0].copy(), model.states.var_smooth[0].copy())
            )

    model.filter, model.rts_smoother = record_filter, record_smoother
    _, _, states = model.rsr_filter(
        data(10), start=3, window_len=3, end=7, strategy=strategy, include_warmup=True
    )
    boundaries = (
        list(zip(states.mu_posterior, states.var_posterior))
        if strategy == "replay_filtered"
        else smoothed
    )
    for actual, expected in zip(starts[1:], boundaries):
        np.testing.assert_allclose(actual[0], expected[0], atol=1e-12)
        np.testing.assert_allclose(actual[1], expected[1], atol=1e-12)


@pytest.mark.skipif(
    not HAS_SKF_ONLINE_TRAINING, reason="needs online LSTM training in SKF.filter"
)
def test_switching_filter_trains_from_raw_prediction():
    skf = SKF(make_model(), abnormal_model(EwmaConstraint(fast_span=4, slow_span=16)))
    raw_mu, raw_var = 0.7, 0.6
    fix_lstm_output(skf.lstm_net, raw_mu, raw_var)
    messages = record_lstm_messages(skf.lstm_net)
    skf.filter(data(1), train_lstm=True, reset_memory=False)
    index = skf.model["norm_norm"].get_states_index("lstm")
    dm, dv = messages[0]
    assert raw_mu + raw_var * dm == pytest.approx(
        skf.mu_states_posterior[index, 0], abs=2e-7
    )
    assert raw_var + raw_var**2 * dv == pytest.approx(
        skf.var_states_posterior[index, index], abs=2e-7
    )


def test_foundation_model_output_is_constrained():
    def forecaster(context, horizon):
        return np.full(horizon, 1.0), np.full(horizon, 0.5)

    model = Model(
        FoundationModel(forecaster=forecaster, name="chronos2-small"),
        WhiteNoise(std_error=0.1),
        EwmaConstraint(
            source="chronos2-small", fast_span=4, slow_span=16, tau_mean=0.05
        ),
    )
    missing = data(8)
    missing["y"][:] = np.nan
    _, _, states = model.filter(missing)
    np.testing.assert_allclose(states.get_mean("chronos2-small", "prior"), 1.0)
    posterior = states.get_mean("chronos2-small", "posterior")
    assert np.all(posterior < 1.0)
    # The forecaster's context holds the constrained posterior (plus the noise's)
    noise = states.get_mean("white noise", "posterior")
    np.testing.assert_allclose(model.foundation_model.context[-8:], posterior + noise)


# --- cycle and ripple ---------------------------------------------------------------

PERIOD = 24
CYCLE = np.sin(2 * np.pi * np.arange(PERIOD) / PERIOD + 0.3)


def reference_settled(cycle, fast_span, slow_span, num_cycles=60):
    """Fast and slow EWMAs over the last of many repeated cycles, run from zero, and
    the constraint's mean and slope readings (as in the experiments' scripts)."""
    signal = np.tile(cycle, num_cycles)
    memories = []
    for span in (fast_span, slow_span):
        rho, memory, values = np.exp(-1.0 / span), 0.0, []
        for value in signal:
            memory = rho * memory + (1 - rho) * value
            values.append(memory)
        memories.append(np.array(values[-len(cycle) :]))
    fast, slow = memories
    lags = [np.exp(-1.0 / s) / (1 - np.exp(-1.0 / s)) for s in (fast_span, slow_span)]
    return fast, slow, slow, (fast - slow) / (lags[1] - lags[0])


def test_cycle_starts_the_ewmas_settled():
    constraint = EwmaConstraint(fast_span=12, slow_span=48, cycle=CYCLE)
    fast, slow, _, _ = reference_settled(CYCLE, 12, 48)
    np.testing.assert_allclose(constraint.mu_states.flatten(), [fast[-1], slow[-1]])
    np.testing.assert_allclose(constraint.var_states.flatten(), 0)

    without_cycle = EwmaConstraint(fast_span=12, slow_span=48)
    np.testing.assert_allclose(without_cycle.mu_states.flatten(), 0)


def test_leakage_is_the_largest_settled_reading():
    _, _, mean, slope = reference_settled(CYCLE, 12, 48)
    leakage = EwmaConstraint.leakage(CYCLE, fast_span=12, slow_span=48)
    np.testing.assert_allclose(leakage, [np.abs(mean).max(), np.abs(slope).max()])


def test_ripple_states():
    constraint = EwmaConstraint(
        source="periodic 1",
        fast_span=12,
        slow_span=48,
        cycle=CYCLE,
        ripple_harmonics=2,
    )
    assert constraint.states_name == ["periodic 1 ewma fast", "periodic 1 ewma slow"] + [
        f"periodic 1 ewma {reading} ripple {k} {p}"
        for reading in ("mean", "slope")
        for k in (1, 2)
        for p in "ab"
    ]

    # Each harmonic rotates once per ripple period (the cycle's length by default)
    w = 2 * np.pi / PERIOD
    np.testing.assert_allclose(
        constraint.transition_matrix[2:4, 2:4],
        [[np.cos(w), np.sin(w)], [-np.sin(w), np.cos(w)]],
    )
    np.testing.assert_allclose(
        constraint.transition_matrix[4:6, 4:6],
        [[np.cos(2 * w), np.sin(2 * w)], [-np.sin(2 * w), np.cos(2 * w)]],
    )

    # Ripple variances are fractions of each reading's leakage
    leakage_mean, leakage_slope = EwmaConstraint.leakage(CYCLE, 12, 48)
    var_init = constraint.var_states.flatten()
    np.testing.assert_allclose(var_init[2:6], (0.5 * leakage_mean) ** 2)
    np.testing.assert_allclose(var_init[6:10], (0.5 * leakage_slope) ** 2)
    noise = np.diag(constraint.process_noise_matrix)
    np.testing.assert_allclose(noise[:2], 0)
    np.testing.assert_allclose(noise[2:6], (0.02 * leakage_mean) ** 2)
    np.testing.assert_allclose(noise[6:10], (0.02 * leakage_slope) ** 2)

    # The seeds' first states add up to the periodic part of each reading at the end
    # of the cycle; a sinusoidal cycle gives sinusoidal readings, fit exactly.
    _, _, mean, slope = reference_settled(CYCLE, 12, 48)
    seeds = constraint.mu_states.flatten()
    np.testing.assert_allclose(seeds[[2, 4]].sum(), mean[-1] - mean.mean(), atol=1e-10)
    np.testing.assert_allclose(seeds[[6, 8]].sum(), slope[-1] - slope.mean(), atol=1e-10)


def test_ripple_is_subtracted_from_the_readings():
    constraint = EwmaConstraint(
        fast_span=12, slow_span=48, cycle=CYCLE, ripple_harmonics=2
    )
    indices = list(range(constraint.num_states))
    matrix, _ = constraint.constraint_observation(constraint.num_states, indices)
    mean_row, slope_row = matrix
    # The first state of each harmonic enters its reading with a minus sign
    np.testing.assert_allclose(mean_row[2:6], [-1, 0, -1, 0])
    np.testing.assert_allclose(mean_row[6:10], 0)
    np.testing.assert_allclose(slope_row[2:6], 0)
    np.testing.assert_allclose(slope_row[6:10], [-1, 0, -1, 0])
    np.testing.assert_allclose(mean_row[:2], [0, 1])


def test_ripple_only_for_enabled_readings():
    constraint = EwmaConstraint(
        fast_span=12, slow_span=48, tau_slope=None, cycle=CYCLE, ripple_harmonics=1
    )
    assert constraint.states_name[2:] == ["lstm ewma mean ripple 1 a", "lstm ewma mean ripple 1 b"]


def test_ripple_needs_a_cycle():
    with pytest.raises(ValueError):
        EwmaConstraint(ripple_harmonics=1)


def cycle_forecaster(context, horizon):
    """Continues CYCLE from the context's length, which starts at one full cycle."""
    phase = (len(context) + np.arange(horizon)) % PERIOD
    return CYCLE[phase], np.full(horizon, 0.05)


def constrained_shift(ripple_harmonics):
    """How far the constraint moves a forecaster that only repeats the cycle."""
    tau_mean, tau_slope = 0.25 * np.array(EwmaConstraint.leakage(CYCLE, 12, 48))
    model = Model(
        FoundationModel(forecaster=cycle_forecaster, name="fm", context=CYCLE),
        EwmaConstraint(
            source="fm",
            fast_span=12,
            slow_span=48,
            tau_mean=tau_mean,
            tau_slope=tau_slope,
            cycle=CYCLE,
            ripple_harmonics=ripple_harmonics,
        ),
    )
    missing = data(3 * PERIOD)
    missing["y"][:] = np.nan
    _, _, states = model.filter(missing)
    prior = states.get_mean("fm", "prior")
    posterior = states.get_mean("fm", "posterior")
    return np.abs(posterior - prior).max()


def test_ripple_lets_the_source_keep_its_cycle():
    # Tight tolerances fight the cycle's own leakage, unless the ripple absorbs it
    assert constrained_shift(ripple_harmonics=1) < 0.1 * constrained_shift(0)


def test_ripple_survives_skf_alignment():
    def components(baseline):
        return [
            baseline,
            Periodic(period=PERIOD, mu_states=[1.0, 0.0], var_states=[0.1, 0.1]),
            WhiteNoise(std_error=0.1),
            EwmaConstraint(
                source="periodic 1",
                fast_span=12,
                slow_span=48,
                cycle=CYCLE,
                ripple_harmonics=1,
            ),
        ]

    skf = SKF(
        norm_model=Model(*components(LocalTrend())),
        abnorm_model=Model(*components(LocalAcceleration())),
        std_transition_error=1e-4,
        norm_to_abnorm_prob=1e-4,
    )
    for model in skf.model.values():
        for row, reading in enumerate(("mean", "slope")):
            a = model.get_states_index(f"periodic 1 ewma {reading} ripple 1 a")
            b = model.get_states_index(f"periodic 1 ewma {reading} ripple 1 b")
            assert model._ewma_matrix[row, a] == -1
            assert model._ewma_matrix[row, b] == 0


def test_set_memory_at_start_restores_the_initial_ewma_states():
    constraint = EwmaConstraint(
        source="periodic 1", fast_span=12, slow_span=48, cycle=CYCLE, ripple_harmonics=1
    )
    model = Model(
        LocalLevel(mu_states=[0.0], var_states=[0.1]),
        Periodic(period=PERIOD, mu_states=[1.0, 0.0], var_states=[0.1, 0.1]),
        WhiteNoise(std_error=0.1),
        constraint,
    )
    model.filter(data(2 * PERIOD))
    model.smoother()
    model.set_memory(time_step=0)
    indices = memory_indices(model, constraint)
    np.testing.assert_allclose(model.mu_states[indices], constraint.mu_states)
    np.testing.assert_allclose(
        np.diag(model.var_states)[indices], constraint.var_states.flatten()
    )


def source_models():
    """One model per kind of constrained source: a foundation model, a periodic
    component, the residual, and a foundation model with its residual."""
    fm = lambda: FoundationModel(forecaster=cycle_forecaster, name="chronos2-small")
    ewma = lambda source: EwmaConstraint(source=source, fast_span=4, slow_span=16)
    return {
        "foundation model": Model(
            LocalLevel(), fm(), WhiteNoise(std_error=0.1), ewma("chronos2-small")
        ),
        "periodic": Model(
            LocalLevel(),
            Periodic(period=PERIOD, mu_states=[1.0, 0.0], var_states=[0.1, 0.1]),
            WhiteNoise(std_error=0.1),
            ewma("periodic 1"),
        ),
        "white noise": Model(LocalLevel(), WhiteNoise(std_error=0.1), ewma("white noise")),
        "autoregression": Model(
            LocalLevel(),
            Autoregression(phi=0.8, std_error=0.1),
            ewma("autoregression"),
        ),
        "foundation model and residual": Model(
            LocalLevel(),
            fm(),
            WhiteNoise(std_error=0.1),
            ewma("chronos2-small"),
            ewma("white noise"),
        ),
    }


@pytest.mark.parametrize("kind", list(source_models()))
def test_every_kind_of_source_is_constrained(kind):
    model = source_models()[kind]
    for constraint in model.ewma_constraints:
        source = model.get_states_index(constraint.source)
        fast, slow = memory_indices(model, constraint)[:2]
        np.testing.assert_allclose(
            model._ewma_coupling[[fast, slow], source], constraint.weights
        )
    shifted = data(2 * PERIOD)
    shifted["y"] = shifted["y"] + 1.0  # the source has to absorb part of an offset
    _, _, states = model.filter(shifted)
    for constraint in model.ewma_constraints:
        prior = states.get_mean(constraint.source, "prior")
        posterior = states.get_mean(constraint.source, "posterior")
        assert np.all(np.isfinite(posterior))
        assert not np.allclose(prior, posterior)


# --- review fixes (B2, B5) ------------------------------------------------------------


def test_cycle_mean_is_removed():
    # The constraint acts on the long-term mean, so a cycle is its periodic part only
    shifted = EwmaConstraint(fast_span=12, slow_span=48, cycle=CYCLE + 1.0, ripple_harmonics=1)
    centered = EwmaConstraint(fast_span=12, slow_span=48, cycle=CYCLE, ripple_harmonics=1)
    np.testing.assert_allclose(shifted.mu_states, centered.mu_states, atol=1e-12)
    np.testing.assert_allclose(shifted.var_states, centered.var_states)
    np.testing.assert_allclose(
        EwmaConstraint.leakage(CYCLE + 1.0, 12, 48), EwmaConstraint.leakage(CYCLE, 12, 48)
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"cycle": []},
        {"cycle": [0.0, np.nan, 1.0]},
        {"cycle": CYCLE, "ripple_harmonics": -1},
        {"cycle": CYCLE, "ripple_harmonics": 1.5},
        {"cycle": CYCLE, "ripple_harmonics": 1, "ripple_init_std": -0.1},
        {"cycle": CYCLE, "ripple_harmonics": 1, "ripple_std_error": np.nan},
        # Harmonics at or above the Nyquist frequency of the cycle
        {"cycle": CYCLE[:4], "ripple_harmonics": 2},
    ],
)
def test_invalid_cycle_and_ripple(kwargs):
    with pytest.raises(ValueError):
        EwmaConstraint(fast_span=12, slow_span=48, **kwargs)


def test_ripple_period_is_the_cycle():
    with pytest.raises(TypeError):
        EwmaConstraint(cycle=CYCLE, ripple_harmonics=1, ripple_period=52.18)


def test_smoother_initialization_restores_the_initial_ewma_states():
    constraint = EwmaConstraint(
        source="periodic 1", fast_span=12, slow_span=48, cycle=CYCLE, ripple_harmonics=1
    )
    model = Model(
        LocalLevel(mu_states=[0.0], var_states=[0.1]),
        Periodic(period=PERIOD, mu_states=[1.0, 0.0], var_states=[0.1, 0.1]),
        WhiteNoise(std_error=0.1),
        constraint,
    )
    model.filter(data(2 * PERIOD))
    model.smoother()
    model.initialize_states_with_smoother_estimates()
    indices = memory_indices(model, constraint)
    np.testing.assert_allclose(model.mu_states[indices], constraint.mu_states)
    np.testing.assert_allclose(
        np.diag(model.var_states)[indices], constraint.var_states.flatten()
    )


def test_exponential_cross_covariance_uses_the_unconstrained_prior():
    from canari.component import Exponential

    model = Model(
        LocalLevel(mu_states=[0.0], var_states=[0.1]),
        Exponential(
            mu_states=[0, 0.15, 1, 0, 0], var_states=[0.04, 0.01, 0.1, 0, 0], std_error=0.0
        ),
        WhiteNoise(std_error=0.1),
        EwmaConstraint(source="level", fast_span=4, slow_span=16),
    )
    received = []
    original = model._exponential_cov_states

    def record(cov_states, mu_prior, var_prior, *args):
        received.append((mu_prior.copy(), var_prior.copy()))
        return original(cov_states, mu_prior, var_prior, *args)

    model._exponential_cov_states = record
    model.initialize_states_history()
    model.forward()
    model.backward(0.5)
    model.save_states_history()
    mu_prior, var_prior = received[0]
    np.testing.assert_allclose(mu_prior, model._mu_states_transition)
    np.testing.assert_allclose(var_prior, model._var_states_transition)


def test_deterministic_lstm_output_gets_no_learning_message():
    model = make_model(tau_mean=0.05)
    fix_lstm_output(model.lstm_net, 0.3, 0.0)
    messages = record_lstm_messages(model.lstm_net)
    model.filter(data(4))
    assert messages and np.all(np.isfinite(messages))


def test_skf_needs_matching_constraint_settings():
    def model(baseline, slow_span):
        return Model(
            baseline,
            Periodic(period=PERIOD, mu_states=[1.0, 0.0], var_states=[0.1, 0.1]),
            WhiteNoise(std_error=0.1),
            EwmaConstraint(source="periodic 1", fast_span=12, slow_span=slow_span),
        )

    with pytest.raises(ValueError):
        SKF(
            norm_model=model(LocalTrend(), 48),
            abnorm_model=model(LocalAcceleration(), 96),
            std_transition_error=1e-4,
            norm_to_abnorm_prob=1e-4,
        )


def test_infer_tolerances_matches_white_noise_variance():
    rng = np.random.default_rng(123)
    sigma = 1.4
    fast_span, slow_span, dt = 6.0, 24.0, 1.0
    context = sigma * rng.standard_normal(50_000)

    tau_mean, tau_slope = EwmaConstraint.infer_tolerances(
        context, fast_span=fast_span, slow_span=slow_span, dt=dt
    )
    ewma = EwmaConstraint(fast_span=fast_span, slow_span=slow_span, dt=dt)
    r1, r2 = ewma.rhos
    w1, w2 = ewma.weights
    d1, d2 = ewma.lags
    expected_mean = sigma * np.sqrt((1 - r2) / (1 + r2))
    p11 = (1 - r1) / (1 + r1) * sigma**2
    p22 = (1 - r2) / (1 + r2) * sigma**2
    p12 = w1 * w2 / (1 - r1 * r2) * sigma**2
    expected_slope = np.sqrt((p11 - 2 * p12 + p22) / (d2 - d1) ** 2)

    np.testing.assert_allclose(tau_mean, expected_mean, rtol=0.04)
    np.testing.assert_allclose(tau_slope, expected_slope, rtol=0.04)


def test_infer_tolerances_removes_aligned_cycle_and_hits_floor():
    period = 24
    steps = np.arange(256)
    pure_cycle_signal = 3.0 * np.sin(2 * np.pi * steps / period) + 0.5
    cycle = pure_cycle_signal[-period:]

    # With ripple_harmonics=2, both static and adaptive hit floor on a noiseless sine.
    for std_err, init_std in ((0.0, 0.0), (0.02, 0.5)):
        tau_mean, tau_slope = EwmaConstraint.infer_tolerances(
            pure_cycle_signal,
            fast_span=6.0,
            slow_span=24.0,
            cycle=cycle,
            ripple_harmonics=2,
            ripple_init_std=init_std,
            ripple_std_error=std_err,
            floor=1e-5,
        )
        assert tau_mean == 1e-5
        assert tau_slope == 1e-5

    # Without ripples (ripple_harmonics=0), periodic leakage stays in the inferred tolerances.
    tm_no_rip, ts_no_rip = EwmaConstraint.infer_tolerances(
        pure_cycle_signal, fast_span=6.0, slow_span=24.0, cycle=cycle, ripple_harmonics=0
    )
    leak_m, leak_s = EwmaConstraint.leakage(cycle, fast_span=6.0, slow_span=24.0)
    assert 0.5 * leak_m < tm_no_rip <= leak_m
    assert 0.5 * leak_s < ts_no_rip <= leak_s


def test_infer_tolerances_adaptive_ripple_tracks_drifting_cycle():
    rng = np.random.default_rng(7)
    period = 24
    steps = np.arange(256)
    amp = np.linspace(1.0, 4.0, len(steps))
    signal = amp * np.sin(2 * np.pi * steps / period) + 0.2 * rng.standard_normal(len(steps))
    cycle = signal[-period * (len(steps) // period) :].reshape(-1, period).mean(axis=0)

    tm_stat, ts_stat = EwmaConstraint.infer_tolerances(
        signal,
        fast_span=6.0,
        slow_span=24.0,
        cycle=cycle,
        ripple_harmonics=2,
        ripple_init_std=0.0,
        ripple_std_error=0.0,
    )
    tm_adapt, ts_adapt = EwmaConstraint.infer_tolerances(
        signal,
        fast_span=6.0,
        slow_span=24.0,
        cycle=cycle,
        ripple_harmonics=2,
        ripple_init_std=0.5,
        ripple_std_error=0.02,
    )
    assert tm_adapt < tm_stat
    assert ts_adapt < ts_stat


def test_infer_tolerances_dt_scaling():
    rng = np.random.default_rng(9)
    context = rng.standard_normal(500)
    tm1, ts1 = EwmaConstraint.infer_tolerances(context, fast_span=6.0, slow_span=24.0, dt=1.0)
    tm2, ts2 = EwmaConstraint.infer_tolerances(context, fast_span=12.0, slow_span=48.0, dt=2.0)
    np.testing.assert_allclose(tm1, tm2, rtol=1e-12)
    np.testing.assert_allclose(ts1, 2.0 * ts2, rtol=1e-12)


def test_infer_tolerances_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        EwmaConstraint.infer_tolerances([], fast_span=6.0, slow_span=24.0)
    with pytest.raises(ValueError):
        EwmaConstraint.infer_tolerances([1.0, np.nan], fast_span=6.0, slow_span=24.0)
    with pytest.raises(ValueError):
        EwmaConstraint.infer_tolerances([1.0, 2.0], fast_span=6.0, slow_span=24.0, cycle=[])
    with pytest.raises(ValueError):
        EwmaConstraint.infer_tolerances([1.0, 2.0], fast_span=6.0, slow_span=24.0, ripple_harmonics=2)
    with pytest.raises(ValueError):
        EwmaConstraint.infer_tolerances([1.0, 2.0], fast_span=6.0, slow_span=24.0, floor=0.0)
