EWMA constraints for predictor outputs
======================================

``EwmaConstraint`` limits the sustained mean and drift of another hidden state while
leaving its short-term variations free. It targets a scalar **state name**, so the same
constraint works with the LSTM output, with the states of linear components, and with
any predictor that fills the model's predictor slot.

.. code-block:: python

   from canari import Model
   from canari.component import EwmaConstraint, LocalTrend, LstmNetwork, WhiteNoise

   model = Model(
       LocalTrend(),
       LstmNetwork(num_hidden_unit=16),
       WhiteNoise(std_error=0.1),
       EwmaConstraint(
           source="lstm",
           fast_span=12,
           slow_span=48,
           tau_mean=0.1,
           tau_slope=0.01,
       ),
   )

These parameters illustrate the API; choose durations and tolerances for your signal
and sampling frequency. Spans are exponential e-folding durations, not pandas EWMA
spans. ``dt`` defaults to one sample. ``tau_mean`` is in signal units; ``tau_slope`` is
in signal units per unit time. Smaller tolerances impose stronger constraints. Set
either tolerance to ``None`` to disable that pseudo-observation, or both to track the
EWMAs without constraining the source. Each source takes at most one constraint, and
an EWMA cannot itself be a source.

Training, filtering and forecasting
-----------------------------------

The component follows the ordinary ``Model`` workflows:

.. code-block:: python

   # Offline training: the constraint enters every training update, and each epoch
   # restarts from known zero EWMAs.
   for epoch in range(10):
       mean, std, states = model.lstm_train(train_data, validation_data)

   # Filtering with frozen parameters still applies the constraint.
   mean, std, states = model.filter(test_data, train_lstm=False)

   # Online parameter updates.
   mean, std, states = model.filter(new_data, train_lstm=True)

``forecast`` applies the constraint too, so multi-step forecasts keep the source's
long-term mean and drift near zero. ``smoother`` propagates the constraint evidence
backward. ``set_memory(time_step=0)`` resets the EWMAs to their initial values (zero,
or settled on ``cycle``, see below); at any other time step they are restored with the
other hidden states.

The EWMAs are named after their source, e.g. ``lstm ewma fast`` and ``lstm ewma
slow``, and are available through ``StatesHistory``. Posterior and smoothed estimates
include the constraint. The prior history holds each step's prediction **before** the
constraint, which the smoother needs; for the LSTM, it is the network's raw output.

For a switching Kalman filter, include matching ``EwmaConstraint`` components in the
normal and abnormal models. Their indices are rebuilt when SKF aligns the state spaces.

Model configuration and joint hidden states, EWMAs included, use the standard
``get_dict``/``load_dict`` serialization.

Other sources
-------------

A linear component needs no special integration, e.g.
``EwmaConstraint(source="periodic 1")`` for a ``Periodic`` component, or
``EwmaConstraint(source="white noise")`` and ``EwmaConstraint(source="autoregression")``
for the residual. A ``FoundationModel`` is constrained the same way as the LSTM, under
the name of its hidden state, e.g. ``EwmaConstraint(source="chronos2-small")``: its
fresh prediction enters the EWMAs, and the constraint conditions it before the
observation does. Several sources can be constrained at once, e.g. a foundation model
and the residual, with one ``EwmaConstraint`` each.

Seasonal sources: cycle and ripple
----------------------------------

A periodic source leaks its cycle into both readings, so tolerances below that
leakage make the constraint fight the cycle itself. ``EwmaConstraint.leakage`` gives the
largest settled readings of a source repeating ``cycle``, one period of its typical
pattern, e.g. to set the tolerances to ``kappa`` times the leakage:

.. code-block:: python

   leakage_mean, leakage_slope = EwmaConstraint.leakage(cycle, 104, 208)
   ewma = EwmaConstraint(
       source="chronos2-small",
       fast_span=104,
       slow_span=208,
       tau_mean=kappa * leakage_mean,
       tau_slope=kappa * leakage_slope,
       cycle=cycle,  # the EWMAs start settled on the cycle
       ripple_harmonics=2,  # the readings' periodic part is not constrained
   )

``cycle`` must end at the time step before the first filtered one. Its mean is
removed: a sustained mean is what the constraint acts on. With it, the EWMAs start
settled on the cycle instead of at zero. With ``ripple_harmonics``, below half the
length of ``cycle``, each enabled reading gets that many pairs of harmonic hidden
states with the cycle's period. They are seeded from the cycle, and their
initial and process-noise standard deviations are ``ripple_init_std`` and
``ripple_std_error`` times the reading's leakage. The pseudo-observations then
constrain each reading minus its ripple, so the cycle passes freely while a sustained
offset or drift does not. The ripple states are named after their source and reading,
e.g. ``chronos2-small ewma mean ripple 1 a``.

Mathematical definition
-----------------------

For source :math:`r_t`, the EWMAs obey

.. math::

   m_{j,t}=\rho_j m_{j,t-1}+(1-\rho_j)r_t,
   \qquad \rho_j=\exp(-\Delta t / s_j).

With :math:`\ell_j=\Delta t\,\rho_j/(1-\rho_j)`, the delay of each EWMA behind a steady
ramp, the two pseudo-observations are

.. math::

   0=m_{\mathrm{slow},t}+\epsilon_m,
   \qquad
   0=\frac{m_{\mathrm{fast},t}-m_{\mathrm{slow},t}}
            {\ell_{\mathrm{slow}}-\ell_{\mathrm{fast}}}+\epsilon_d,

where the independent noise standard deviations are ``tau_mean`` and ``tau_slope``. The
second one recovers the slope of a steady ramp after start-up transients. These are
Gaussian soft constraints, not hard bounds.

With the ripple, each pseudo-observation subtracts the first state of each of its
reading's harmonics, :math:`0=m_{\mathrm{slow},t}-\sum_k a_{k,t}+\epsilon_m` for the
mean, where each harmonic :math:`(a_k, b_k)` rotates by :math:`\omega_k=2\pi k/P` per
time step, with :math:`P` the number of time steps in ``cycle``.

At each time step, the source's prediction is added to the EWMAs after the transition
step, and the joint prior is conditioned on both pseudo-observations, using Joseph
covariance updates, before the real observation. Smoothing uses the predictions before
these pseudo-observations, and the LSTM's learning messages compare the final
posterior with its **raw** output, so the network learns from both the constraint and
the observation. A deterministic source with deterministic EWMAs cannot be altered by
Gaussian conditioning.

See ``examples/toy_ewma.py`` for a runnable example: offline training, then filtering
the test split with frozen parameters and with online updates.
