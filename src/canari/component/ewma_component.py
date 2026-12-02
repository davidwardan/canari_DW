from typing import List, Optional, Tuple
import numpy as np
from canari.component.base_component import BaseComponent


class EwmaConstraint(BaseComponent):
    """
    `EwmaConstraint` class, inheriting from Canari's `BaseComponent`.
    It softly constrains the long-term mean and drift of another hidden state, the
    `source`, while leaving its short-term variations free. The source can be any
    scalar hidden state, e.g., the output of
    :class:`~canari.component.lstm_component.LstmNetwork` or of
    :class:`~canari.component.foundation_model_component.FoundationModel`, the state
    of a linear component such as "periodic 1", or the residual ("white noise" or
    "autoregression").

    The component tracks a fast and a slow exponentially weighted moving average (EWMA)
    of the source. At each time step, the EWMAs absorb the source's prediction, and the
    prior is conditioned on two zero-valued pseudo-observations: the slow EWMA, i.e.,
    the long-term mean, and the scaled difference between both EWMAs, i.e., the
    drift.
    The EWMAs do not contribute to the observation, and start from known zero values,
    unless `cycle` is given.

    A periodic source leaks its cycle into both readings. With `cycle`, one period of
    the source's typical pattern, the EWMAs start settled on that cycle instead of at
    zero. The cycle's mean is removed: a sustained mean is what the constraint acts on,
    so the cycle only describes the periodic part. With `ripple_harmonics`, each
    enabled reading also gets harmonic hidden states, the ripple, with the cycle's
    period, which absorb the periodic part of the reading, so that the
    pseudo-observation only constrains what remains. The ripple is seeded from
    `cycle`, and its variances are fractions of each reading's leakage, see
    :meth:`leakage`.

    Args:
        source (Optional[str]): Name of the hidden state to constrain.
            Defaults to "lstm".
        fast_span (Optional[float]): E-folding duration of the fast EWMA (not a pandas
            span). Defaults to 12.
        slow_span (Optional[float]): E-folding duration of the slow EWMA, larger than
            `fast_span`. Defaults to 48.
        tau_mean (Optional[float]): Standard deviation of the zero long-term mean
            pseudo-observation, in signal units. None disables it. Defaults to 0.1.
        tau_slope (Optional[float]): Standard deviation of the zero drift
            pseudo-observation, in signal units per unit time. None disables it.
            Defaults to 0.01.
        dt (Optional[float]): Time between consecutive steps, in span units.
            Defaults to 1.
        cycle (Optional[list[float]]): One period of the source's typical pattern,
            ending at the time step before the first filtered one. Defaults to None.
        ripple_harmonics (Optional[int]): Number of harmonics of the ripple of each
            reading, below half the length of `cycle`. 0 disables the ripple, otherwise
            `cycle` is needed. Defaults to 0.
        ripple_init_std (Optional[float]): Initial standard deviation of each ripple
            state, as a fraction of its reading's leakage. Defaults to 0.5.
        ripple_std_error (Optional[float]): Process noise standard deviation of each
            ripple state, as a fraction of its reading's leakage. Defaults to 0.02.

    Examples:
        >>> import numpy as np
        >>> from canari.component import EwmaConstraint
        >>> ewma = EwmaConstraint(source="lstm", fast_span=12, slow_span=48)
        >>> ewma.states_name
        ['lstm ewma fast', 'lstm ewma slow']
        >>> # A seasonal source, with tolerances at the cycle's leakage
        >>> cycle = np.sin(2 * np.pi * np.arange(52) / 52)
        >>> leakage_mean, leakage_slope = EwmaConstraint.leakage(cycle, 104, 208)
        >>> ewma = EwmaConstraint(
        ...     source="chronos2-small",
        ...     fast_span=104,
        ...     slow_span=208,
        ...     tau_mean=leakage_mean,
        ...     tau_slope=leakage_slope,
        ...     cycle=cycle,
        ...     ripple_harmonics=2,
        ... )
    """

    def __init__(
        self,
        source: Optional[str] = "lstm",
        fast_span: Optional[float] = 12.0,
        slow_span: Optional[float] = 48.0,
        tau_mean: Optional[float] = 0.1,
        tau_slope: Optional[float] = 0.01,
        dt: Optional[float] = 1.0,
        cycle: Optional[list[float]] = None,
        ripple_harmonics: Optional[int] = 0,
        ripple_init_std: Optional[float] = 0.5,
        ripple_std_error: Optional[float] = 0.02,
    ):
        if not isinstance(source, str) or not source.strip():
            raise ValueError("EwmaConstraint's source must be a nonempty state name.")
        if not (
            np.all(np.isfinite([fast_span, slow_span, dt]))
            and 0 < fast_span < slow_span
            and dt > 0
        ):
            raise ValueError(
                "EwmaConstraint expects finite 0 < fast_span < slow_span and dt > 0."
            )
        for tau in (tau_mean, tau_slope):
            if tau is None:
                continue
            with np.errstate(over="ignore", under="ignore"):
                variance = np.float64(tau) ** 2
            valid = np.isfinite(tau) and tau > 0 and np.isfinite(variance)
            if not (valid and variance > 0):
                raise ValueError(
                    "EwmaConstraint's tolerances must be None or positive, with a "
                    "finite nonzero square."
                )
        if cycle is not None:
            cycle = np.ravel(cycle).astype(float)
            if len(cycle) == 0 or not np.all(np.isfinite(cycle)):
                raise ValueError("EwmaConstraint's cycle must be nonempty and finite.")
        if not isinstance(ripple_harmonics, (int, np.integer)) or ripple_harmonics < 0:
            raise ValueError("EwmaConstraint's ripple_harmonics must be an integer >= 0.")
        if ripple_harmonics > 0:
            if cycle is None:
                raise ValueError("EwmaConstraint's ripple needs a cycle.")
            if 2 * ripple_harmonics >= len(cycle):
                raise ValueError(
                    "EwmaConstraint's ripple_harmonics must be below half the length "
                    "of its cycle."
                )
        for std in (ripple_init_std, ripple_std_error):
            if not (np.isfinite(std) and std >= 0):
                raise ValueError(
                    "EwmaConstraint's ripple standard deviations must be finite and >= 0."
                )
        self.source = source
        self.fast_span = fast_span
        self.slow_span = slow_span
        self.tau_mean = tau_mean
        self.tau_slope = tau_slope
        self.dt = dt
        durations = np.array([fast_span, slow_span], dtype=float)
        with np.errstate(
            over="ignore", divide="ignore", invalid="ignore", under="ignore"
        ):
            self.rhos = np.exp(-dt / durations)
            self.weights = -np.expm1(-dt / durations)
            # Delay of each EWMA behind a steady ramp, used to recover its slope.
            self.lags = dt * self.rhos / self.weights
        if not (np.all(np.isfinite(self.lags)) and self.lags[1] > self.lags[0]):
            raise ValueError("EwmaConstraint's spans and dt must give distinct lags.")

        # Readings with a pseudo-observation, each with its ripple if enabled
        self.readings = [
            reading
            for reading, tau in (("mean", tau_mean), ("slope", tau_slope))
            if tau is not None
        ]
        self.cycle = None if cycle is None else cycle - cycle.mean()
        self.ripple_harmonics = ripple_harmonics
        self.ripple_init_std = ripple_init_std
        self.ripple_std_error = ripple_std_error
        super().__init__()

    @staticmethod
    def leakage(
        cycle: list[float],
        fast_span: float,
        slow_span: float,
        dt: Optional[float] = 1.0,
    ) -> Tuple[float, float]:
        """
        Largest mean and slope readings of the EWMAs of a periodic source repeating
        `cycle`, without its mean, once settled. Tolerances below these values make the
        constraint fight the cycle itself, unless the ripple absorbs it.

        Args:
            cycle (list[float]): One period of the source's typical pattern.
            fast_span (float): E-folding duration of the fast EWMA.
            slow_span (float): E-folding duration of the slow EWMA.
            dt (Optional[float]): Time between consecutive steps, in span units.
                Defaults to 1.

        Returns:
            Tuple[float, float]: Leakage of the mean reading and of the slope reading.

        Examples:
            >>> leakage_mean, leakage_slope = EwmaConstraint.leakage(cycle, 104, 208)
            >>> kappa = 1
            >>> tau_mean, tau_slope = kappa * leakage_mean, kappa * leakage_slope
        """

        constraint = EwmaConstraint(fast_span=fast_span, slow_span=slow_span, dt=dt)
        cycle = np.ravel(cycle).astype(float)
        mean, slope = constraint._settled_readings(cycle - cycle.mean())
        return float(np.max(np.abs(mean))), float(np.max(np.abs(slope)))

    def _settled_ewmas(self, cycle: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fast and slow EWMAs over one period of a source repeating `cycle`, once
        settled.
        """

        ewmas = []
        num_steps = len(cycle)
        spans = (self.fast_span, self.slow_span)
        for rho, weight, span in zip(self.rhos, self.weights, spans):
            # Settled value at the end of a period, then one more period from there
            ewma = weight * np.sum(rho ** np.arange(num_steps) * cycle[::-1])
            ewma = ewma / -np.expm1(-num_steps * self.dt / span)  # 1 - rho**num_steps
            values = []
            for value in cycle:
                ewma = rho * ewma + weight * value
                values.append(ewma)
            ewmas.append(np.array(values))
        return ewmas[0], ewmas[1]

    def _settled_readings(self, cycle: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Mean and slope readings over one period of a source repeating `cycle`, once
        settled.
        """

        fast, slow = self._settled_ewmas(cycle)
        return slow, (fast - slow) / (self.lags[1] - self.lags[0])

    def _ripple_frequencies(self) -> np.ndarray:
        """
        Angle by which each ripple harmonic rotates per time step.
        """

        if self.ripple_harmonics == 0:
            return np.array([])
        harmonics = np.arange(1, self.ripple_harmonics + 1)
        return 2 * np.pi * harmonics / len(self.cycle)

    def _ripple_seed(self, reading: np.ndarray) -> np.ndarray:
        """
        Ripple states, at the end of the cycle, of the harmonics fitted to the
        periodic part of a reading over the cycle.
        """

        steps = np.arange(1 - len(reading), 1)  # the cycle ends at step 0
        design = [np.ones(len(steps))]
        for w in self._ripple_frequencies():
            design += [np.cos(w * steps), np.sin(w * steps)]
        coefficients = np.linalg.lstsq(np.column_stack(design), reading, rcond=None)[0]
        # At step 0, the states of each harmonic are its cosine and sine coefficients
        return coefficients[1:]

    def initialize_component_name(self):
        self._component_name = "ewma"

    def initialize_num_states(self):
        self._num_states = 2 + 2 * self.ripple_harmonics * len(self.readings)

    def initialize_states_name(self):
        self._states_name = [f"{self.source} ewma fast", f"{self.source} ewma slow"]
        for reading in self.readings:
            for k in range(1, self.ripple_harmonics + 1):
                self._states_name += [
                    f"{self.source} ewma {reading} ripple {k} a",
                    f"{self.source} ewma {reading} ripple {k} b",
                ]

    def initialize_transition_matrix(self):
        self._transition_matrix = np.zeros((self._num_states, self._num_states))
        self._transition_matrix[:2, :2] = np.diag(self.rhos)
        index = 2
        for _ in self.readings:
            for w in self._ripple_frequencies():
                self._transition_matrix[index : index + 2, index : index + 2] = [
                    [np.cos(w), np.sin(w)],
                    [-np.sin(w), np.cos(w)],
                ]
                index += 2

    def initialize_observation_matrix(self):
        self._observation_matrix = np.zeros((1, self._num_states))

    def initialize_process_noise_matrix(self):
        variances = [0.0, 0.0]
        for leakage in self._ripple_leakages():
            variances += [(self.ripple_std_error * leakage) ** 2] * (
                2 * self.ripple_harmonics
            )
        self._process_noise_matrix = np.diag(variances)

    def initialize_mu_states(self):
        self._mu_states = np.zeros((self._num_states, 1))
        if self.cycle is not None:
            fast, slow = self._settled_ewmas(self.cycle)
            self._mu_states[:2, 0] = [fast[-1], slow[-1]]
            if self.ripple_harmonics > 0:
                readings = dict(zip(("mean", "slope"), self._settled_readings(self.cycle)))
                seeds = [self._ripple_seed(readings[reading]) for reading in self.readings]
                self._mu_states[2:, 0] = np.concatenate(seeds)

    def initialize_var_states(self):
        variances = [0.0, 0.0]
        for leakage in self._ripple_leakages():
            variances += [(self.ripple_init_std * leakage) ** 2] * (
                2 * self.ripple_harmonics
            )
        self._var_states = np.array(variances).reshape(-1, 1)

    def _ripple_leakages(self) -> List[float]:
        """
        Leakage of each reading with a ripple.
        """

        if self.ripple_harmonics == 0:
            return []
        leakage = dict(
            zip(
                ("mean", "slope"),
                self.leakage(self.cycle, self.fast_span, self.slow_span, self.dt),
            )
        )
        return [leakage[reading] for reading in self.readings]

    def constraint_observation(
        self, num_states: int, memory_indices: List[int]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Observation matrix and noise variances of the zero-valued pseudo-observations.

        Args:
            num_states (int): Number of hidden states in the model.
            memory_indices (List[int]): Model indices of the component's hidden
                states, in the order of :attr:`states_name`.

        Returns:
            Tuple[np.ndarray, np.ndarray]: One row per enabled pseudo-observation, and
            the corresponding noise variances.
        """

        fast, slow = memory_indices[:2]
        num_ripple = 2 * self.ripple_harmonics
        rows, variances = [], []
        for i, reading in enumerate(self.readings):
            row = np.zeros(num_states)
            if reading == "mean":
                row[slow] = 1
                variances.append(self.tau_mean**2)
            else:
                row[[fast, slow]] = np.array([1, -1]) / (self.lags[1] - self.lags[0])
                variances.append(self.tau_slope**2)
            # The first state of each ripple harmonic is the periodic part to ignore
            ripple = memory_indices[2 + i * num_ripple : 2 + (i + 1) * num_ripple]
            row[ripple[::2]] = -1
            rows.append(row)
        return np.reshape(rows, (-1, num_states)), np.array(variances)
