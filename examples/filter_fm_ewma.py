import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import pytagi.metric as metric
from pytagi import Normalizer as normalizer
from chronos import BaseChronosPipeline

from canari import DataProcess, Model, plot_data, plot_prediction, plot_states
from canari.component import EwmaConstraint, FoundationModel, LocalTrend, WhiteNoise

HORIZON = 1  # foundation-model calls happen every HORIZON filtered steps
MODEL_ID = "autogluon/chronos-2-small"  # or "amazon/chronos-2": larger, slower
PERIOD = 52  # weeks per seasonal cycle
SPANS = (52, 104)  # fast and slow EWMA spans, in weeks
KAPPA = 0.1  # tolerances, as a multiple of the seasonal cycle's leakage

# Read data
data_file = "./data/toy_time_series/synthetic_autoregression_periodic.csv"
df = pd.read_csv(data_file, skiprows=1, delimiter=",", header=None)
data_file_time = "./data/toy_time_series/synthetic_autoregression_periodic_datetime.csv"
time_series = pd.to_datetime(
    pd.read_csv(data_file_time, skiprows=1, delimiter=",", header=None)[0]
)
df.index = time_series
df.index.name = "date_time"
df.columns = ["values"]

# Add trend
trend_true = 0.1
df["values"] += np.arange(len(df)) * trend_true

# Data pre-processing
output_col = [0]
data_processor = DataProcess(
    data=df,
    train_split=0.5,
    validation_split=0.2,
    output_col=output_col,
)
train_data, validation_data, test_data, all_data = data_processor.get_splits()

# Split the series: training is used as context
filter_start = data_processor.validation_start
context_data, filter_data = DataProcess.split_at(all_data, filter_start)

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


# Average seasonal cycle of the context, ending at its last time step: the pattern
# the foundation model's hidden state repeats
context_y = context_data["y"].flatten()
trend, _, _, _ = DataProcess.decompose_data(context_y)
num_cycles = len(context_y) // PERIOD
cycle = (context_y - trend)[-num_cycles * PERIOD :].reshape(-1, PERIOD).mean(axis=0)
leakage_mean, leakage_slope = EwmaConstraint.leakage(cycle, *SPANS)

# Model
sigma_v = 0.1
model = Model(
    LocalTrend(),
    FoundationModel(forecaster=chronos_predict, name="chronos2-small", horizon=HORIZON),
    WhiteNoise(std_error=sigma_v),
    EwmaConstraint(
        source="chronos2-small",
        fast_span=SPANS[0],
        slow_span=SPANS[1],
        tau_mean=KAPPA * leakage_mean,
        tau_slope=KAPPA * leakage_slope,
        cycle=cycle,
        ripple_harmonics=2,
    ),
)

# Initialize the baseline at the end of the context segment
model.initialize_from_context(context_data["y"])

# Filter the remaining segment
mu_preds, std_preds, states = model.filter(data=filter_data)

# Unstandardize the predictions, then score the validation and test splits
mu_preds = normalizer.unstandardize(
    mu_preds,
    data_processor.scale_const_mean[output_col],
    data_processor.scale_const_std[output_col],
)
std_preds = normalizer.unstandardize_std(
    std_preds, data_processor.scale_const_std[output_col]
)
num_validation = data_processor.test_start - filter_start
mu_validation_preds, std_validation_preds = (
    mu_preds[:num_validation],
    std_preds[:num_validation],
)
mu_test_preds, std_test_preds = mu_preds[num_validation:], std_preds[num_validation:]

validation_obs = data_processor.get_data("validation").flatten()
test_obs = data_processor.get_data("test").flatten()
print(f"Validation MSE      :{metric.mse(mu_validation_preds, validation_obs): 0.4f}")
print(f"Test MSE            :{metric.mse(mu_test_preds, test_obs): 0.4f}")
print(
    f"Test Log-Lik        :"
    f"{metric.log_likelihood(mu_test_preds, test_obs, std_test_preds): 0.2f}"
)

# Plot the predictions
fig, ax = plt.subplots(figsize=(10, 6))
plot_data(
    data_processor=data_processor,
    standardization=False,
    plot_column=output_col,
    validation_label="y",
)
plot_prediction(
    data_processor=data_processor,
    mean_validation_pred=mu_validation_preds,
    std_validation_pred=std_validation_preds,
    validation_label=[r"$\mu$", r"$\pm\sigma$"],
)
plot_prediction(
    data_processor=data_processor,
    mean_test_pred=mu_test_preds,
    std_test_pred=std_test_preds,
    test_label=[r"$\mu^{\prime}$", r"$\pm\sigma^{\prime}$"],
    color="purple",
)
plt.legend(loc=(0.1, 1.01), ncol=6, fontsize=12)
plt.tight_layout()

# Plot the hidden states
fig, axes = plot_states(
    data_processor=data_processor,
    states=states,
    states_to_plot=["level", "trend", "chronos2-small", "white noise"],
    states_type="posterior",
    standardization=True,
    color="b",
    legend_location="upper left",
    time_start_index=filter_start,  # states start where filtering started
)

# True level and trend: the series' constant level of 5 plus the added trend, in
# standardized units
scale_const_mean = data_processor.scale_const_mean[output_col].item()
scale_const_std = data_processor.scale_const_std[output_col].item()
time = df.index[filter_start:]
level_true = 5.0 + trend_true * np.arange(len(df))
(true_line,) = axes[0].plot(
    time,
    (level_true[filter_start:] - scale_const_mean) / scale_const_std,
    color="k",
    linestyle="--",
)
axes[1].plot(
    time,
    np.full(len(time), trend_true / scale_const_std),
    color="k",
    linestyle="--",
)
legend = axes[0].get_legend()
axes[0].legend(
    legend.legend_handles + [true_line],
    [text.get_text() for text in legend.get_texts()] + ["true"],
    loc="upper left",
    ncol=3,
)
fig.suptitle(f"LLM-SSM hidden states (H={HORIZON}, kappa={KAPPA})", fontsize=10, y=1)
plt.tight_layout()
plt.show()
