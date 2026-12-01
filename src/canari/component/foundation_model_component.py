import copy
from typing import Callable, Optional, Tuple
import numpy as np
from canari.component.base_component import BaseComponent


class FoundationModel(BaseComponent):
    """
    `FoundationModel` class, inheriting from Canari's `BaseComponent`.
    It plugs an external forecaster, typically a pretrained time-series foundation
    model (e.g. Chronos, TimesFM or Moirai), into the state-space model. It fills the
    same role as :class:`~canari.component.lstm_component.LstmNetwork`, e.g. to model
    recurrent patterns such as seasonal and periodic patterns.

    The hidden state is named after the forecaster (`name`, e.g. "chronos2-small"),
    so that plots and :class:`~canari.data_struct.StatesHistory` refer to it by
    that name.

    The component owns a growing context: at each filtered time step, the posterior
    mean of its hidden state plus those of the noise hidden states ("white noise"
    and "autoregression", if used) is appended, so that the context always ends
    with the most recently assimilated value. With `max_context_len`, only the most recent
    values are kept.

    Predictions are made in blocks of `horizon` time steps: `forecaster` is called
    once with the current context and returns `horizon` means and variances, which
    are then used one time step at a time before the next call. With `horizon=1`,
    `forecaster` is called at every time step.

    Args:
        forecaster (Callable): Function `forecaster(context, horizon)`,
            where `context` is a 1D array of past values, returning the means and
            variances for the next `horizon` time steps as two 1D arrays.
        name (Optional[str]): Name of the forecaster, used as the name of the hidden
            state, e.g. in plots. Defaults to "foundation model".
        horizon (Optional[int]): Number of time steps forecast per call to
            `forecaster`. Defaults to 1.
        context (Optional[list[float]]): Initial context, e.g. the training
            observations. Defaults to an empty context.
        max_context_len (Optional[int]): Maximum number of values kept in the
            context. Defaults to None (no limit).
        std_error (Optional[float]): Standard deviation of the process noise.
            Defaults to 0.0.
        mu_states (Optional[list[float]]): Initial mean of the hidden state. Defaults:
            initialized to zeros.
        var_states (Optional[list[float]]): Initial variance of the hidden state.
            Defaults: initialized to zeros.

    Examples:
        >>> import numpy as np
        >>> from canari.component import FoundationModel
        >>> def forecaster(context, horizon):
        ...     return np.zeros(horizon), np.ones(horizon)
        >>> foundation_model = FoundationModel(
        ...     forecaster=forecaster, name="chronos2-small", horizon=4, context=[1.0, 2.0]
        ... )
        >>> foundation_model.states_name
        ['chronos2-small']
    """

    def __init__(
        self,
        forecaster: Callable,
        name: Optional[str] = "foundation model",
        horizon: Optional[int] = 1,
        context: Optional[list[float]] = None,
        max_context_len: Optional[int] = None,
        std_error: Optional[float] = 0.0,
        mu_states: Optional[list[float]] = None,
        var_states: Optional[list[float]] = None,
    ):
        if horizon < 1:
            raise ValueError("FoundationModel's horizon must be at least 1.")
        self.forecaster = forecaster
        self.name = name
        self.horizon = horizon
        self.max_context_len = max_context_len
        self.std_error = std_error
        self._initial_context = [] if context is None else np.ravel(context).tolist()
        self._mu_states = mu_states
        self._var_states = var_states
        self.reset()
        super().__init__()

    def __deepcopy__(self, memo):
        """
        Create a deep copy of the component while sharing `forecaster`, which may
        hold a large pretrained model.

        Args:
            memo (dict): Python deepcopy memoization dictionary.

        Returns:
            FoundationModel: Deep-copied instance sharing `forecaster`.
        """

        memo[id(self.forecaster)] = self.forecaster
        cls = self.__class__
        obj = cls.__new__(cls)
        memo[id(self)] = obj
        for k, v in self.__dict__.items():
            setattr(obj, k, copy.deepcopy(v, memo))
        return obj

    def reset(self):
        """
        Reset the context to the initial one, and discard the current block of
        predictions so that the next :meth:`predict` calls `forecaster`.
        """

        self.context = self._bound(list(self._initial_context))
        self.block_mu = None
        self.block_var = None
        self.offset = 0

    def set_context(self, context: list[float]):
        """
        Replace the initial context, and reset to it.

        Args:
            context (list[float]): Values the external forecaster starts from.
        """

        self._initial_context = np.ravel(context).tolist()
        self.reset()

    def get_state(self) -> dict:
        """
        Get the context, the current block of predictions, and the position in
        that block.

        Returns:
            dict: Keys "context", "block_mu", "block_var" and "offset".
        """

        return {
            "context": list(self.context),
            "block_mu": self.block_mu,
            "block_var": self.block_var,
            "offset": self.offset,
        }

    def set_state(self, state: dict):
        """
        Set the context, the current block of predictions, and the position in
        that block, as returned by :meth:`get_state`.

        Args:
            state (dict): Keys "context", "block_mu", "block_var" and "offset".
        """

        self.context = self._bound(list(state["context"]))
        self.block_mu = copy.copy(state["block_mu"])
        self.block_var = copy.copy(state["block_var"])
        self.offset = state["offset"]

    def predict(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get the one-step-ahead mean and variance. `forecaster` is called only when
        the current block of `horizon` predictions is used up.

        Returns:
            Tuple[np.ndarray, np.ndarray]: Mean and variance, each of size 1.
        """

        if self.block_mu is None or self.offset == self.horizon:
            mu, var = self.forecaster(np.array(self.context), self.horizon)
            self.block_mu = np.ravel(mu).astype(float)
            self.block_var = np.ravel(var).astype(float)
            if len(self.block_mu) != self.horizon or len(self.block_var) != self.horizon:
                raise ValueError(
                    f"forecaster must return {self.horizon} means and variances, "
                    f"got {len(self.block_mu)} and {len(self.block_var)}."
                )
            self.offset = 0

        mu = self.block_mu[self.offset : self.offset + 1].copy()
        var = self.block_var[self.offset : self.offset + 1].copy()
        self.offset += 1
        return mu, var

    def update_context(self, value: float):
        """
        Append a new value to the context.

        Args:
            value (float): Value to append.
        """

        self.context.append(value)
        self._bound(self.context)

    def _bound(self, context: list) -> list:
        """
        Keep only the most recent `max_context_len` values of a context.
        """

        if self.max_context_len is not None and len(context) > self.max_context_len:
            del context[: len(context) - self.max_context_len]
        return context

    def initialize_component_name(self):
        self._component_name = "foundation model"

    def initialize_num_states(self):
        self._num_states = 1

    def initialize_states_name(self):
        self._states_name = [self.name]

    def initialize_transition_matrix(self):
        self._transition_matrix = np.array([[0]])

    def initialize_observation_matrix(self):
        self._observation_matrix = np.array([[1]])

    def initialize_process_noise_matrix(self):
        self._process_noise_matrix = np.array([[self.std_error**2]])

    def initialize_mu_states(self):
        if self._mu_states is None:
            self._mu_states = np.zeros((self.num_states, 1))
        elif len(self._mu_states) == self.num_states:
            self._mu_states = np.atleast_2d(self._mu_states).T
        else:
            raise ValueError(
                "Incorrect mu_states dimension for the foundation model component."
            )

    def initialize_var_states(self):
        if self._var_states is None:
            self._var_states = np.zeros((self.num_states, 1))
        elif len(self._var_states) == self.num_states:
            self._var_states = np.atleast_2d(self._var_states).T
        else:
            raise ValueError(
                "Incorrect var_states dimension for the foundation model component."
            )
