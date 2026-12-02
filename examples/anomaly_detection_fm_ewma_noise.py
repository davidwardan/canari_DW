import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from chronos import BaseChronosPipeline

from canari import DataProcess, Model, SKF, plot_skf_states
from canari.component import (
    EwmaConstraint,
    FoundationModel,
    LocalAcceleration,
    LocalTrend,
    WhiteNoise,
)

HORIZON = 3  # foundation-model calls happen every HORIZON filtered steps
MODEL_ID = "autogluon/chronos-2-small"  # or "amazon/chronos-2": larger, slower
PERIOD = 24  # hours per seasonal cycle
SPANS = (24, 48)  # fast and slow EWMA spans, in hours
KAPPA = 1.0  # tolerances, as a multiple of the seasonal cycle's leakage
KAPPA_NOISE = 1.0  # white-noise tolerances, as a multiple of its readings' std

# Read data
data_file = "./data/toy_time_series/sine.csv"
df = pd.read_csv(data_file, skiprows=1, delimiter=",", header=None)
data_file_time = "./data/toy_time_series/sine_datetime.csv"
time_series = pd.to_datetime(
    pd.read_csv(data_file_time, skiprows=1, delimiter=",", header=None)[0]
)
df.index = time_series
df.index.name = "date_time"
df.columns = ["values"]

# Add a synthetic trend anomaly to the data
time_anomaly = 120
trend = np.zeros(len(df))
trend[time_anomaly:] = np.linspace(0, 1, num=len(df) - time_anomaly)
df = df.add(trend, axis=0)

# Data pre-processing
output_col = [0]
data_processor = DataProcess(
    data=df,
    train_split=0.3,
    validation_split=0.1,
    output_col=output_col,
)
train_data, validation_data, test_data, all_data = data_processor.get_splits()

# Foundation model
pipeline = BaseChronosPipeline.from_pretrained(
    MODEL_ID, device_map="cpu", dtype=torch.float32
)


def chronos_predict(context: np.ndarray, horizon: int):
    """Forecast `horizon` steps from `context`; return per-step mean and variance."""

    quantiles, mean = pipeline.predict_quantiles(
        # Chronos-2 inputs are shaped (series, variates, time)
        inputs=torch.tensor(context, dtype=torch.float32)[None, None, :],
        prediction_length=horizon,
        quantile_levels=[0.1587, 0.8413],  # -1 sigma, +1 sigma
    )
    # Mean for the location, and the +/-1 sigma quantile spread for the scale
    mu = mean[0][0].cpu().numpy()  # (horizon,)
    q = quantiles[0][0].cpu().numpy()  # (horizon, 2)
    std = (q[:, 1] - q[:, 0]) / 2.0
    return mu, np.maximum(std**2, 1e-6)


# Split the series: training is used as context
filter_start = data_processor.validation_start
context_data, filter_data = DataProcess.split_at(all_data, filter_start)

# Average seasonal cycle of the context, ending at its last time step: the pattern
# the foundation model's hidden state repeats
context_y = context_data["y"].flatten()
trend, _, _, _ = DataProcess.decompose_data(context_y)
num_cycles = len(context_y) // PERIOD
cycle = (context_y - trend)[-num_cycles * PERIOD :].reshape(-1, PERIOD).mean(axis=0)
leakage_mean, leakage_slope = EwmaConstraint.leakage(cycle, *SPANS)


def white_noise_readings_std(std: float, spans: tuple):
    """Standard deviations of the constraint's mean and slope readings, for white
    noise of standard deviation `std`, once the EWMAs are settled."""

    rho = np.exp(-1 / np.array(spans, dtype=float))
    weight = 1 - rho
    lag = rho / weight
    # Covariance of the fast and slow EWMAs of white noise
    cov = std**2 * np.outer(weight, weight) / (1 - np.outer(rho, rho))
    std_mean = np.sqrt(cov[1, 1])
    std_slope = np.sqrt(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]) / (lag[1] - lag[0])
    return std_mean, std_slope


# Components
sigma_v = 1e-3
std_mean_noise, std_slope_noise = white_noise_readings_std(sigma_v, SPANS)
foundation_model = FoundationModel(
    forecaster=chronos_predict, name="chronos2-small", horizon=HORIZON
)
noise = WhiteNoise(std_error=sigma_v)
ewma = EwmaConstraint(
    source="chronos2-small",
    fast_span=SPANS[0],
    slow_span=SPANS[1],
    tau_mean=KAPPA * leakage_mean,
    tau_slope=KAPPA * leakage_slope,
    cycle=cycle,
    ripple_harmonics=2,
)
ewma_noise = EwmaConstraint(
    source="white noise",
    fast_span=SPANS[0],
    slow_span=SPANS[1],
    tau_mean=KAPPA_NOISE * std_mean_noise,
    tau_slope=KAPPA_NOISE * std_slope_noise,
)

# Normal model
norm_model = Model(LocalTrend(), foundation_model, noise, ewma, ewma_noise)

# Abnormal model
abnorm_model = Model(LocalAcceleration(), foundation_model, noise, ewma, ewma_noise)

# SKF
skf = SKF(
    norm_model=norm_model,
    abnorm_model=abnorm_model,
    std_transition_error=1e-4,
    norm_to_abnorm_prob=1e-3,
)

# Initialize the baseline at the end of the context segment
skf.initialize_from_context(context_data["y"])

# Anomaly detection over the filtered segment
filter_marginal_abnorm_prob, states = skf.filter(data=filter_data)
smooth_marginal_abnorm_prob, states = skf.smoother()

# Plot the hidden states and the anomaly probability
fig, axes = plot_skf_states(
    data_processor=data_processor,
    states=states,
    states_type="posterior",
    states_to_plot=["level", "trend", "acceleration", "chronos2-small", "white noise"],
    model_prob=filter_marginal_abnorm_prob,
    color="b",
    legend_location="upper left",
    time_start_index=filter_start,  # states start where filtering started
)
for ax in axes:
    ax.axvline(df.index[time_anomaly], color="k", linestyle=":", linewidth=1)
fig.suptitle(f"LLM-SKF hidden states (H={HORIZON}, kappa={KAPPA})", fontsize=10, y=1)
plt.tight_layout()
plt.show()
