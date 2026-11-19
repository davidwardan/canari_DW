"""Optimize and test an SKF anomaly detector built on Chronos-2 small with a seasonal
EWMA constraint.

Run this example from the repository root:

    python examples/anomaly_detection_chronos_ewma.py

This is `anomaly_detection_global_lstm.py` with the fine-tuned global LSTM replaced by
a frozen Chronos-2 small forecaster (`Auxiliary` component) whose long-term mean and
drift are softly constrained by an `EwmaConstraint`. The constraint's two readings
carry the forecaster's yearly cycle, so each reading gets annual ripple states that
absorb it, and the tolerances are tau = kappa * lambda, where lambda is the leakage of
the average seasonal cycle of the context and kappa is tuned with the SKF parameters.

Optimization uses the detrended series; the first `CONTEXT_LEN` weeks are Chronos's
initial context and are not filtered. Testing uses the separate raw series and can
also be run on its own by setting ``RUN_TRAINING_AND_OPTIMIZATION`` to ``False``.
Chronos cannot be pickled, so the saved file holds the selected parameters and the
test rebuilds the SKF from them.

The test filters the clean series, for the false-alarm rate, and the same synthetic
anomalies as the tuning, for the probability of detection and the time to detection
per slope. The hidden states of the clean run and of the first realization of each
slope and sign are saved for later plotting.
"""

import os

for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")  # many forked Chronos processes share the CPU

import multiprocessing as mp
import pickle
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pytagi import metric
from pytagi import Normalizer as normalizer
from ray import tune

from canari import DataProcess, Model, Optimizer, SKF, plot_skf_states
from canari.component import (
    Auxiliary,
    EwmaConstraint,
    LocalAcceleration,
    LocalTrend,
    WhiteNoise,
)
from canari.component.base_component import BaseComponent

SINGLE_COL = (3.5, 2.5)
DOUBLE_COL = (6.5, 3.5)

mpl.rcParams.update(
    {
        "pgf.texsystem": "pdflatex",
        "font.family": "serif",
        "text.usetex": True,
        "pgf.rcfonts": False,
        "pgf.preamble": r"\usepackage{amsfonts}\usepackage{amssymb}\usepackage{amsmath}",
        "lines.linewidth": 1,
        "figure.figsize": SINGLE_COL,
        "font.size": 9,
        "savefig.dpi": 300,
    }
)

ROOT = Path(__file__).resolve().parents[1]

SERIES_NAME = os.environ.get("CANARI_SERIES_NAME", "ts50")
RUN_TRAINING_AND_OPTIMIZATION = True

TRAIN_DATA_PATH = ROOT / "data/hq_benchmark_data/weekly/weekly_values.csv"
TRAIN_DATETIME_PATH = ROOT / "data/hq_benchmark_data/weekly/weekly_datetimes.csv"
TEST_DATA_PATH = ROOT / "data/hq_benchmark_data/weekly/weekly_values_raw.csv"
TEST_DATETIME_PATH = ROOT / "data/hq_benchmark_data/weekly/weekly_datetimes_raw.csv"
SAVED_PARAM_PATH = ROOT / f"saved_params/{SERIES_NAME}/anomaly_detection_chronos_ewma.pkl"
TEST_OUTPUT_PATH = (
    ROOT / f"saved_results/{SERIES_NAME}_results/anomaly_detection_chronos_ewma.csv"
)
TEST_FIGURE_PATH = (
    ROOT / f"saved_results/{SERIES_NAME}_results/anomaly_detection_chronos_ewma_test"
)
TEST_REALIZATIONS_PATH = (
    ROOT
    / f"saved_results/{SERIES_NAME}_results/anomaly_detection_chronos_ewma_realizations.csv"
)
TEST_SUMMARY_PATH = (
    ROOT / f"saved_results/{SERIES_NAME}_results/anomaly_detection_chronos_ewma_summary.csv"
)
TEST_STATES_PATH = (
    ROOT / f"saved_results/{SERIES_NAME}_results/anomaly_detection_chronos_ewma_states.pkl"
)

VALIDATION_RATIO = 0.2

PERIOD = 52
YEAR = 365.25 / 7  # weeks per year: period of the ripple states
CONTEXT_LEN = 3 * PERIOD  # Chronos's initial context and seasonal-cycle estimate

CHRONOS_MODEL_ID = "autogluon/chronos-2-small"
MAX_CONTEXT_LEN = None
QUANTILE_LEVELS = [0.1587, 0.8413]  # -1 and +1 standard deviation
STD_FLOOR = 1e-5

EWMA_SPANS = (104.0, 208.0)
RIPPLE_HARMONICS = 2
RIPPLE_INIT_STD = 0.5  # initial std of each ripple state, as a fraction of lambda
RIPPLE_NOISE = 0.02  # process-noise std of each ripple state, as a fraction of lambda

SIGMA_V_GRID = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20]
GRID_SEARCH_N_JOBS = 7  # -1 uses all available CPU cores
SKF_OPTIMIZATION_TRIALS = 150
SKF_STARTUP_TRIALS = 75
NUM_SYNTHETIC_ANOMALIES = 10
DETECT_SYNTHETIC_ANOMALIES_N_JOBS = 7
MAX_DETECTION_STEPS = 3 * 52
ANOMALY_SLOPES = [0.025, 0.05, 0.075, 0.225, 0.5, 0.75, 1.0]


# --- Chronos-2 small forecaster ---------------------------------------------------------

_PIPELINE = None  # loaded on first use in each process; never in the parent before Ray


def chronos_predict(context, horizon):
    """One-step Chronos-2 forecast; the std comes from the +-1 sigma quantiles."""

    global _PIPELINE
    import torch

    if _PIPELINE is None:
        from chronos import BaseChronosPipeline

        torch.set_num_threads(1)
        _PIPELINE = BaseChronosPipeline.from_pretrained(
            CHRONOS_MODEL_ID, device_map="cpu", dtype=torch.float32
        )
    inputs = torch.tensor(np.asarray(context, dtype=np.float32))[None, None, :]
    quantiles, mean = _PIPELINE.predict_quantiles(
        inputs=inputs, prediction_length=horizon, quantile_levels=QUANTILE_LEVELS
    )
    quantiles = quantiles[0][0].cpu().numpy()
    std = np.maximum((quantiles[:, 1] - quantiles[:, 0]) / 2.0, STD_FLOOR)
    return mean[0][0].cpu().numpy(), std**2


# --- seasonal EWMA constraint ------------------------------------------------------------


def ewma_rho_lag(span):
    rho = np.exp(-1.0 / span)
    return rho, rho / (1 - rho)


def ewma_steady_state(cycle, num_cycles=60):
    """Fast and slow EWMAs over the last cycle of a periodic signal, run from zero."""

    signal = np.tile(cycle, num_cycles)
    memories = []
    for span in EWMA_SPANS:
        rho, _ = ewma_rho_lag(span)
        memory, values = 0.0, np.empty(len(signal))
        for i, value in enumerate(signal):
            memory = rho * memory + (1 - rho) * value
            values[i] = memory
        memories.append(values[-len(cycle) :])
    return memories


def steady_readings(cycle):
    """The constraint's mean and slope readings over one settled seasonal cycle."""

    fast, slow = ewma_steady_state(cycle)
    slope_factor = 1.0 / (ewma_rho_lag(EWMA_SPANS[1])[1] - ewma_rho_lag(EWMA_SPANS[0])[1])
    return slow, (fast - slow) * slope_factor


def harmonic_seed(readings, t_end):
    """States [x_1a, x_1b, x_2a, ...] at week `t_end` of rotating annual harmonics whose
    first states sum to the periodic part of `readings`, which end at `t_end`."""

    t = np.arange(t_end - len(readings) + 1, t_end + 1, dtype=float)
    omegas = [2 * np.pi * k / YEAR for k in range(1, RIPPLE_HARMONICS + 1)]
    design = np.column_stack(
        [np.ones_like(t)] + [g(w * t) for w in omegas for g in (np.cos, np.sin)]
    )
    coefficients = np.linalg.lstsq(design, readings, rcond=None)[0][1:]
    seed = []
    for k, w in enumerate(omegas):
        a, b = coefficients[2 * k], coefficients[2 * k + 1]
        seed += [
            a * np.cos(w * t_end) + b * np.sin(w * t_end),
            b * np.cos(w * t_end) - a * np.sin(w * t_end),
        ]
    return seed


class EwmaRipple(BaseComponent):
    """Annual harmonics of one EWMA reading. They are not observed: they only enter the
    constraint's pseudo-observation, as the periodic part it should ignore."""

    def __init__(self, reading, mu_states, std_init, std_error):
        self.reading = reading
        self.std_error = std_error
        self._mu_states = mu_states
        self._var_states = [std_init**2] * (2 * RIPPLE_HARMONICS)
        super().__init__()

    def initialize_component_name(self):
        self._component_name = f"ripple {self.reading}"

    def initialize_num_states(self):
        self._num_states = 2 * RIPPLE_HARMONICS

    def initialize_states_name(self):
        self._states_name = [
            f"ripple {self.reading} {k} {p}"
            for k in range(1, RIPPLE_HARMONICS + 1)
            for p in "ab"
        ]

    def initialize_transition_matrix(self):
        matrix = np.zeros((self._num_states, self._num_states))
        for k in range(1, RIPPLE_HARMONICS + 1):
            w = 2 * np.pi * k / YEAR
            matrix[2 * k - 2 : 2 * k, 2 * k - 2 : 2 * k] = [
                [np.cos(w), np.sin(w)],
                [-np.sin(w), np.cos(w)],
            ]
        self._transition_matrix = matrix

    def initialize_observation_matrix(self):
        self._observation_matrix = np.zeros((1, self._num_states))

    def initialize_process_noise_matrix(self):
        self._process_noise_matrix = self.std_error**2 * np.eye(self._num_states)

    def initialize_mu_states(self):
        self._mu_states = np.atleast_2d(self._mu_states).T

    def initialize_var_states(self):
        self._var_states = np.atleast_2d(self._var_states).T


def context_cycle(context_y):
    """Average seasonal cycle of the context, i.e., of the values Chronos starts from."""

    trend, _, _, _ = DataProcess.decompose_data(context_y)
    return (context_y - trend).reshape(-1, PERIOD).mean(axis=0)


def seasonal_ewma(cycle, kappa):
    """EwmaConstraint on the Auxiliary state with tau = kappa * lambda, and the ripple
    states of its mean and slope readings."""

    mean_reading, slope_reading = steady_readings(cycle)
    leakage_mean = float(np.max(np.abs(mean_reading)))
    leakage_slope = float(np.max(np.abs(slope_reading)))
    components = [
        EwmaConstraint(
            source="auxiliary",
            fast_span=EWMA_SPANS[0],
            slow_span=EWMA_SPANS[1],
            tau_mean=kappa * leakage_mean,
            tau_slope=kappa * leakage_slope,
        )
    ]
    for reading, values, leakage in (
        ("mean", mean_reading, leakage_mean),
        ("slope", slope_reading, leakage_slope),
    ):
        components.append(
            EwmaRipple(
                reading,
                harmonic_seed(values, CONTEXT_LEN - 1),
                RIPPLE_INIT_STD * leakage,
                RIPPLE_NOISE * leakage,
            )
        )
    return components


# --- models -------------------------------------------------------------------------------


def interpolate_missing(y):
    return pd.Series(y.flatten()).interpolate(limit_direction="both").to_numpy()


def build_skf(parameters, sigma_v, context_y, zero_trend):
    """SKF whose models share one Chronos `Auxiliary`, constrained by the seasonal EWMA,
    started from `context_y`, and with its initial states saved."""

    cycle = context_cycle(context_y)
    auxiliary = Auxiliary(
        predict_fn=chronos_predict, horizon=1, max_context_len=MAX_CONTEXT_LEN
    )
    normal_model = Model(
        LocalTrend(),
        auxiliary,
        WhiteNoise(std_error=sigma_v),
        *seasonal_ewma(cycle, parameters["kappa"]),
    )
    abnormal_model = Model(
        LocalAcceleration(),
        auxiliary,
        WhiteNoise(std_error=sigma_v),
        *seasonal_ewma(cycle, parameters["kappa"]),
    )
    skf = SKF(
        norm_model=normal_model,
        abnorm_model=abnormal_model,
        std_transition_error=parameters["std_transition_error"],
        norm_to_abnorm_prob=parameters["norm_to_abnorm_prob"],
        abnorm_to_norm_prob=parameters["abnorm_to_norm_prob"],
    )
    skf.initialize_from_context(context_y)
    model = skf.model["norm_norm"]
    if zero_trend:
        model.mu_states[model.get_states_index("trend")] = 0.0

    # The SKF rebuilds each transition model's constraint matrix, so subtract the
    # ripple states from the readings again in all four.
    for transition_model in skf.model.values():
        for row, reading in enumerate(("mean", "slope")):
            for k in range(1, RIPPLE_HARMONICS + 1):
                ripple_index = transition_model.get_states_index(f"ripple {reading} {k} a")
                transition_model._ewma_matrix[row, ripple_index] = -1.0

    # Start the EWMAs settled on the seasonal cycle rather than at zero.
    fast, slow = ewma_steady_state(cycle)
    mu_states = model.mu_states.copy()
    mu_states[model.get_states_index("auxiliary ewma fast")] = fast[-1]
    mu_states[model.get_states_index("auxiliary ewma slow")] = slow[-1]
    model.set_states(mu_states, model.var_states.copy())

    skf.save_initial_states()
    return skf


# --- optimization ---------------------------------------------------------------------------


def read_time_series(data_path, datetime_path):
    values = pd.read_csv(data_path)[SERIES_NAME]
    datetimes = pd.to_datetime(pd.read_csv(datetime_path)[SERIES_NAME])

    last_valid_index = values.last_valid_index()
    values = values.iloc[: last_valid_index + 1]
    datetimes = datetimes.iloc[: last_valid_index + 1]
    return pd.DataFrame(
        {"values": values.to_numpy()},
        index=pd.DatetimeIndex(datetimes, name="date_time"),
    )


def prepare_data():
    return DataProcess(
        data=read_time_series(TRAIN_DATA_PATH, TRAIN_DATETIME_PATH),
        train_split=1 - VALIDATION_RATIO,
        validation_split=VALIDATION_RATIO,
        output_col=[0],
    )


def validation_log_likelihood(arguments):
    """Filter the training and validation weeks with an unconstrained normal model and
    score the validation weeks. Replaces the LSTM fine-tuning: Chronos stays frozen."""

    sigma_v, data_processor, context_y, train_validation_data = arguments
    model = Model(
        LocalTrend(),
        Auxiliary(predict_fn=chronos_predict, horizon=1, max_context_len=MAX_CONTEXT_LEN),
        WhiteNoise(std_error=sigma_v),
    )
    model.initialize_from_context(context_y)
    model.mu_states[model.get_states_index("trend")] = 0.0
    mu_preds, std_preds, _ = model.filter(data=train_validation_data)

    validation_start = data_processor.validation_start - CONTEXT_LEN
    validation_mean = normalizer.unstandardize(
        np.ravel(mu_preds)[validation_start:],
        data_processor.scale_const_mean[data_processor.output_col],
        data_processor.scale_const_std[data_processor.output_col],
    )
    validation_std = normalizer.unstandardize_std(
        np.ravel(std_preds)[validation_start:],
        data_processor.scale_const_std[data_processor.output_col],
    )
    validation_observations = data_processor.get_data("validation").flatten()
    observed = ~np.isnan(validation_observations)
    return sigma_v, float(
        metric.log_likelihood(
            validation_mean[observed],
            validation_observations[observed],
            validation_std[observed],
        )
    )


def skf_with_parameters(parameters, model_input):
    skf = build_skf(
        parameters, model_input["sigma_v"], model_input["context_y"], zero_trend=True
    )

    slope = float(parameters["slope"])
    synthetic_data = DataProcess.add_synthetic_anomaly(
        model_input["train_validation_data"],
        num_samples=NUM_SYNTHETIC_ANOMALIES,
        slope=[slope / 52, -slope / 52],
        anomaly_start=0.25,
        anomaly_end=0.75,
    )
    detection_rate, false_alarms = skf.detect_synthetic_anomaly(
        data=model_input["train_validation_data"],
        synthetic_data=synthetic_data,
        threshold=parameters["threshold"],
        max_timestep_to_detect=MAX_DETECTION_STEPS,
        n_jobs=DETECT_SYNTHETIC_ANOMALIES_N_JOBS,
    )
    false_alarms_per_year = false_alarms / model_input["data_length_years"]

    j1, j2, j3, skf.metric_optim = skf.objective(
        detection_rate,
        false_alarms_per_year,
        slope,
        return_components=True,
    )
    skf.print_metric = {
        "J1": float(j1),
        "J2": float(j2),
        "J3": float(j3),
        "total_metric": float(skf.metric_optim),
    }
    skf.load_initial_states()
    return skf


def train_and_optimize():
    print(f"Preparing data for {SERIES_NAME}...", flush=True)
    data_processor = prepare_data()
    context_data, train_validation_data = DataProcess.split_at(
        data_processor.get_splits(split="train_val"), CONTEXT_LEN
    )
    context_y = interpolate_missing(context_data["y"])

    grid_arguments = [
        (sigma_v, data_processor, context_y, train_validation_data)
        for sigma_v in SIGMA_V_GRID
    ]
    n_jobs = os.cpu_count() if GRID_SEARCH_N_JOBS == -1 else GRID_SEARCH_N_JOBS
    print(
        f"Scoring {len(SIGMA_V_GRID)} sigma_v candidates with {n_jobs} worker(s)...",
        flush=True,
    )
    # Always in worker processes: Chronos must not be loaded in this process before Ray
    # ships `skf_with_parameters` to its workers.
    with mp.get_context("fork").Pool(n_jobs) as pool:
        grid_results = pool.map(validation_log_likelihood, grid_arguments)
        pool.close()
        pool.join()

    print("Validation log-likelihoods:", flush=True)
    for sigma_v, log_likelihood in grid_results:
        print(f"sigma_v={sigma_v:.3f}: {log_likelihood:.4f}", flush=True)
    best_sigma_v, best_log_likelihood = max(grid_results, key=lambda result: result[1])
    print(
        f"Selected sigma_v={best_sigma_v:.3f} with validation log-likelihood="
        f"{best_log_likelihood:.4f}",
        flush=True,
    )

    data_length_years = (
        train_validation_data["time"][-1] - train_validation_data["time"][0]
    ).days / 365.25
    model_input = {
        "sigma_v": best_sigma_v,
        "context_y": context_y,
        "train_validation_data": train_validation_data,
        "data_length_years": data_length_years,
    }

    parameter_space = {
        "std_transition_error": tune.loguniform(1e-6, 1e-4),
        "norm_to_abnorm_prob": tune.loguniform(1e-6, 1e-4),
        "abnorm_to_norm_prob": tune.quniform(0.10, 0.20, 0.01),
        "threshold": tune.quniform(0.05, 0.50, 0.01),
        "slope": tune.choice(ANOMALY_SLOPES),
        "kappa": tune.loguniform(0.05, 1.0),
    }
    optimizer = Optimizer(
        model=skf_with_parameters,
        param=parameter_space,
        model_input=model_input,
        num_optimization_trial=SKF_OPTIMIZATION_TRIALS,
        mode="max",
        num_startup_trials=SKF_STARTUP_TRIALS,
        max_concurrent=1,  # allows for more informative sequential trials
    )
    print(
        f"Optimizing SKF parameters over {SKF_OPTIMIZATION_TRIALS} trials...",
        flush=True,
    )
    optimizer.optimize()
    best_skf_parameters = optimizer.get_best_param()

    saved_model = {
        "model_param": {"sigma_v": best_sigma_v},
        "skf_param": best_skf_parameters,
        "threshold": best_skf_parameters["threshold"],
        "preprocessing": {"output_col": data_processor.output_col},
    }
    SAVED_PARAM_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SAVED_PARAM_PATH.open("wb") as file:
        pickle.dump(saved_model, file)
    print(f"Saved selected parameters to {SAVED_PARAM_PATH}", flush=True)


# --- test -------------------------------------------------------------------------------------


def prepare_test_series(dataframe, preprocessing):
    """Standardize with the context's statistics; the context only starts Chronos, and the
    SKF filters the weeks after it."""

    context_processor = DataProcess(
        data=dataframe.iloc[:CONTEXT_LEN],
        train_split=1.0,
        validation_split=0.0,
        output_col=preprocessing["output_col"],
    )
    data_processor = DataProcess(
        data=dataframe.iloc[CONTEXT_LEN:],
        train_split=1.0,
        validation_split=0.0,
        scale_const_mean=context_processor.scale_const_mean,
        scale_const_std=context_processor.scale_const_std,
        output_col=preprocessing["output_col"],
    )
    _, _, _, context_data = context_processor.get_splits()
    _, _, _, test_data = data_processor.get_splits()
    return data_processor, interpolate_missing(context_data["y"]), test_data


def plot_test_results(data_processor, states, anomaly_probability, threshold):
    figure, axes = plot_skf_states(
        data_processor=data_processor,
        states=states,
        states_type="posterior",
        states_to_plot=["level", "trend", "acceleration", "auxiliary", "white noise"],
        model_prob=anomaly_probability,
        color="tab:blue",
    )
    figure.set_size_inches(DOUBLE_COL[0], 1.1 * len(axes))

    for axis in axes[:-1]:
        for uncertainty_band in axis.collections:
            uncertainty_band.set_alpha(0.3)
    for observation_line in axes[0].lines:
        if observation_line.get_color() in {"r", "red"}:
            observation_line.set_color("tab:red")

    detected = pd.Series(
        anomaly_probability > threshold,
        index=data_processor.data.index,
    )
    half_time_step = detected.index.to_series().diff().median() / 2
    region_starts = detected.index[detected & ~detected.shift(fill_value=False)]
    region_ends = detected.index[detected & ~detected.shift(-1, fill_value=False)]
    for region_index, (region_start, region_end) in enumerate(
        zip(region_starts, region_ends)
    ):
        axes[0].axvspan(
            region_start - half_time_step,
            region_end + half_time_step,
            color="red",
            alpha=0.4,
            linewidth=0,
            label="Detected anomaly" if region_index == 0 else None,
        )
    if len(region_starts):
        axes[0].legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            frameon=False,
        )

    axes[-2].axhline(0.0, color="red", linestyle="--", linewidth=0.8)

    probability_axis = axes[-1]
    probability_axis.lines[0].set_color("tab:blue")
    probability_axis.lines[0].set_label(r"$p(\mathrm{abnormal})$")
    probability_axis.axhline(
        threshold,
        color="red",
        linestyle="--",
        linewidth=0.8,
        label=rf"threshold $={threshold:.2f}$",
    )

    figure.tight_layout()
    TEST_FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(TEST_FIGURE_PATH.with_suffix(".pdf"))
    figure.savefig(TEST_FIGURE_PATH.with_suffix(".pgf"))
    plt.close(figure)


def test_realizations(test_data):
    """The synthetic anomalies of the tuning, on the test series: for each slope,
    `NUM_SYNTHETIC_ANOMALIES` upward then as many downward ramps. The first realization
    of each slope and sign keeps its hidden states."""

    realizations = []
    for slope in ANOMALY_SLOPES:
        synthetic_data = DataProcess.add_synthetic_anomaly(
            test_data,
            num_samples=NUM_SYNTHETIC_ANOMALIES,
            slope=[slope / 52, -slope / 52],
            anomaly_start=0.25,
            anomaly_end=0.75,
        )
        for index, realization in enumerate(synthetic_data):
            sample = index % NUM_SYNTHETIC_ANOMALIES
            realization.update(
                slope=slope,
                sign=1 if index < NUM_SYNTHETIC_ANOMALIES else -1,
                sample=sample,
                keep_states=sample == 0,
            )
            realizations.append(realization)
    return realizations


# SKF of the forked test workers, set before forking as in canari.skf.
_test_skf = None


def filter_realization(realization):
    anomaly_probability, states = _test_skf.filter(data=realization)
    _test_skf.load_initial_states()
    return anomaly_probability, states if realization["keep_states"] else None


def saved_run(realization, anomaly_probability, states, data_processor, index):
    """Everything needed to plot one run later: rebuild a DataProcess from `values` with
    the saved scale constants and pass it to `plot_skf_states` with `states`."""

    values = normalizer.unstandardize(
        realization["y"].flatten(),
        data_processor.scale_const_mean[data_processor.output_col],
        data_processor.scale_const_std[data_processor.output_col],
    )
    return {
        "slope": realization.get("slope", 0.0),
        "sign": realization.get("sign", 0),
        "anomaly_timestep": realization.get("anomaly_timestep"),
        "values": pd.DataFrame({"values": values}, index=index),
        "anomaly_probability": anomaly_probability,
        "states": states,
    }


def run_test():
    global _test_skf

    print(f"Loading selected parameters from {SAVED_PARAM_PATH}...", flush=True)
    dataframe = read_time_series(TEST_DATA_PATH, TEST_DATETIME_PATH)
    with SAVED_PARAM_PATH.open("rb") as file:
        saved_model = pickle.load(file)

    data_processor, context_y, test_data = prepare_test_series(
        dataframe, saved_model["preprocessing"]
    )
    skf = build_skf(
        saved_model["skf_param"],
        saved_model["model_param"]["sigma_v"],
        context_y,
        zero_trend=False,
    )
    threshold = float(saved_model["threshold"])

    # Clean test series: false alarms as in `SKF.detect_synthetic_anomaly`.
    anomaly_probability, states = skf.filter(data=test_data)
    skf.load_initial_states()
    test_length_years = (test_data["time"][-1] - test_data["time"][0]).days / 365.25
    false_alarms_per_year = (
        int(np.sum(anomaly_probability > threshold)) / test_length_years
    )

    filtered = dataframe.iloc[CONTEXT_LEN:]
    results = pd.DataFrame(
        {
            "values": filtered["values"].to_numpy(),
            "anomaly_probability": anomaly_probability,
            "is_anomaly": anomaly_probability > threshold,
        },
        index=filtered.index,
    )
    TEST_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(TEST_OUTPUT_PATH)
    plot_test_results(data_processor, states, anomaly_probability, threshold)
    saved_runs = [
        saved_run(test_data, anomaly_probability, states, data_processor, filtered.index)
    ]

    # Synthetic anomalies: detection window as in `SKF.detect_synthetic_anomaly`.
    realizations = test_realizations(test_data)
    print(
        f"Filtering {len(realizations)} test realizations with "
        f"{DETECT_SYNTHETIC_ANOMALIES_N_JOBS} worker(s)...",
        flush=True,
    )
    _test_skf = skf
    with mp.get_context("fork").Pool(DETECT_SYNTHETIC_ANOMALIES_N_JOBS) as pool:
        outputs = pool.map(filter_realization, realizations, chunksize=1)
        pool.close()
        pool.join()

    rows = []
    for realization, (probability, realization_states) in zip(realizations, outputs):
        onset = int(realization["anomaly_timestep"])
        alarms = np.flatnonzero(
            probability[onset : onset + MAX_DETECTION_STEPS] > threshold
        )
        rows.append(
            {
                "slope": realization["slope"],
                "sign": realization["sign"],
                "sample": realization["sample"],
                "anomaly_timestep": onset,
                "anomaly_start": filtered.index[onset],
                "detected": alarms.size > 0,
                "time_to_detection_weeks": alarms[0] if alarms.size else np.nan,
            }
        )
        if realization_states is not None:
            saved_runs.append(
                saved_run(
                    realization,
                    probability,
                    realization_states,
                    data_processor,
                    filtered.index,
                )
            )
    realization_results = pd.DataFrame(rows)

    summary_rows = []
    for slope, group in realization_results.groupby("slope"):
        detection_rate = float(group["detected"].mean())
        j1, j2, j3, total_metric = skf.objective(
            detection_rate, false_alarms_per_year, slope, return_components=True
        )
        summary_rows.append(
            {
                "slope": slope,
                "detection_rate": detection_rate,
                "mean_time_to_detection": group["time_to_detection_weeks"].mean(),
                "median_time_to_detection": group["time_to_detection_weeks"].median(),
                "false_alarms_per_year": false_alarms_per_year,
                "J1": float(j1),
                "J2": float(j2),
                "J3": float(j3),
                "total_metric": float(total_metric),
            }
        )
    summary = pd.DataFrame(summary_rows)
    realization_results.to_csv(TEST_REALIZATIONS_PATH, index=False)
    summary.to_csv(TEST_SUMMARY_PATH, index=False)
    with TEST_STATES_PATH.open("wb") as file:
        pickle.dump(
            {
                "threshold": threshold,
                "scale_const_mean": data_processor.scale_const_mean,
                "scale_const_std": data_processor.scale_const_std,
                "output_col": data_processor.output_col,
                "runs": saved_runs,
            },
            file,
        )

    print(
        f"Filtered {len(results)} test observations after a {CONTEXT_LEN}-week context "
        f"with threshold {threshold:.3f}",
        flush=True,
    )
    print(
        f"Detected {int(results['is_anomaly'].sum())} anomalous test observations "
        f"({false_alarms_per_year:.3f} false alarms per year)",
        flush=True,
    )
    print(summary.to_string(index=False), flush=True)
    print(f"Saved test results to {TEST_OUTPUT_PATH}", flush=True)
    print(f"Saved realization results to {TEST_REALIZATIONS_PATH}", flush=True)
    print(f"Saved per-slope summary to {TEST_SUMMARY_PATH}", flush=True)
    print(f"Saved states of {len(saved_runs)} runs to {TEST_STATES_PATH}", flush=True)
    print(
        f"Saved test figure to {TEST_FIGURE_PATH.with_suffix('.pdf')}", flush=True
    )
    print(
        f"Saved test figure to {TEST_FIGURE_PATH.with_suffix('.pgf')}", flush=True
    )


def main():
    if RUN_TRAINING_AND_OPTIMIZATION:
        train_and_optimize()
    else:
        print("Skipping training and optimization.", flush=True)

    run_test()


if __name__ == "__main__":
    main()
