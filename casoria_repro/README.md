# Casoria et al. (2026) — reproduction

A small, readable reproduction of the cost model and Monte Carlo analysis in

> Casoria, Araldo, Patanè & Romano (2026). *From Hype to ROI: An Economic Model
> for LLM Adoption in Information Systems and Security Operations.*
> arXiv:2610.33352.

It is the core model for our seminar paper; the extra risk terms (missed
incidents, prompt injection, data exposure) will be added later through the
hook described at the end.

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest            # 72 tests, < 2 s
.venv/bin/python run_all.py # ~25 s, writes results/
```

`run_all.py` takes an optional path to another YAML file.

## The model in one page

Everything is a cost per 24-hour window. Indices: role $r \in \lbrace L1, L2, L3 \rbrace$,
severity $a \in \lbrace \text{low}, \text{medium}, \text{high} \rbrace$, task
$k \in \lbrace \text{triage}, \text{analysis}, \text{documentation} \rbrace$, model archetype $m$.

**Analyst hours and cost without an LLM** (Eq. 1–3; the fixed overhead $C_{\text{inv}}$ cancels in the savings):

$$
\tau_r^{\text{noLLM}} = N \sum_a h_a \, p_a \sum_k \tau_{k,r,a},
\qquad
\tau_{k,r,a} = \tau_{k,a} \, \alpha_{a,r},
\qquad
C^{\text{noLLM}} = \sum_r c_r \, \tau_r^{\text{noLLM}}
$$

**Analyst hours with LLM $m$** (Eq. 4–5). With probability $E^m$ the LLM is right
and the analyst needs only the share $\eta$ of the usual time; otherwise the
task is redone at $(1 + \beta)$ times the usual time:

$$
\tau_r^{m} = N \sum_a h_a \, p_a \sum_k \Big[ E^m \eta \, \tau_{k,r,a} + (1 - E^m)(1 + \beta) \, \tau_{k,r,a} \Big],
\qquad
C^{m} = \sum_r c_r \, \tau_r^{m} + C^m_{\text{tech}}
$$

**Technology cost** (Eq. 6–12). API models pay per token ($C_{\text{infra}} = 0$),
self-hosted models pay GPU rent ($C_{\text{tok}} = 0$):

$$
C^m_{\text{tech}} = C^m_{\text{tok}} + C^m_{\text{infra}},
\qquad
C^m_{\text{tok}} = N \sum_a h_a \, p_a \, \text{req}_a \cdot 10^{-6} \big( \text{tok}^{\text{in}}_a \, \gamma^{m,\text{in}} + \text{tok}^{\text{out}}_a \, \gamma^{m,\text{out}} \big)
$$

$$
D = N \sum_a h_a \, p_a \, \text{req}_a \big( \text{tok}^{\text{in}}_a + \text{tok}^{\text{out}}_a \big),
\qquad
\phi^m = \phi_{\text{ref}} \cdot \frac{\delta_{\text{ref}}}{\delta^m_{\text{act}}} \cdot n^m_{\text{mem}}
$$

$$
n^m_{\text{mem}} = \left\lceil \frac{2 \, \delta^m_{\text{tot}}}{V_{\text{gpu}}} \right\rceil,
\qquad
n^m_{\text{gpu}} = n^m_{\text{mem}} \cdot \left\lceil \frac{D}{\phi^m \, \Delta T \cdot 3600} \right\rceil,
\qquad
C^m_{\text{infra}} = n^m_{\text{gpu}} \, c_{\text{gpu}} \, \Delta T
$$

**Savings and ROI** (Eq. 13–15). $\theta$ is the capex ratio, swept as a decision variable:

$$
\Delta C^m = C^{\text{noLLM}} - C^m,
\qquad
\theta = \frac{C_{\text{cap}}}{C^{\text{noLLM}}},
\qquad
\text{ROI}^m = \frac{\Delta C^m - C_{\text{cap}}}{C_{\text{cap}}}
$$

**Proposition 1** (Eq. 16) and the **missed-incident bound** (Eq. 17), where
$\lambda$ is the rate of undetected wrong answers that each cost $C_{\text{miss}}$:

$$
\text{ROI}^m > y \iff \theta < \frac{\Delta C^m}{(1 + y) \, C^{\text{noLLM}}},
\qquad
\text{ROI}^m > 0 \iff \lambda < \lambda_{\max} = \frac{\Delta C^m - \theta \, C^{\text{noLLM}}}{C_{\text{miss}}}
$$

**Uncertainty** (Eq. 19–20), with $z = 0.1$. CVaR is our addition, because our
paper is about tail risk:

$$
p_{CV}(\theta) = \mathbb{P}\big(\text{ROI}^m > 0 \mid CV\big),
\qquad
\text{VaR}_z(\text{ROI}) = -q_z(\text{ROI}),
\qquad
\text{CVaR}_z(\text{ROI}) = -\mathbb{E}\big[\text{ROI} \mid \text{ROI} \le q_z(\text{ROI})\big]
$$

**Break-even accuracy.** From Eq. 4, the LLM saves analyst time only if
$E^m \eta + (1 - E^m)(1 + \beta) < 1$, i.e.

$$
E^m > \frac{\beta}{1 + \beta - \eta},
$$

which is **75%** at the baseline $\eta = \beta = 0.75$.

### Where each equation lives in the code

| Equation | Code (`src/casoria/`) |
|---|---|
| Eq. 1, 3: $\tau_r^{\text{noLLM}}$, $\tau_{k,r,a}$ | `model.baseline_hours_per_role`, `model.role_task_effort_hours` |
| Eq. 2, 5: $\sum_r c_r \tau_r$ | `model.personnel_cost` |
| Eq. 4: $\tau_r^m$ | `model.llm_hours_per_role` |
| Eq. 7–8: $C^m_{\text{tok}}$ | `model.token_cost` |
| Eq. 9–12: $D$, $\phi^m$, $n^m_{\text{gpu}}$, $C^m_{\text{infra}}$ | `model.token_demand`, `replica_throughput`, `gpus_per_replica`, `replicas_needed`, `infra_cost` |
| Eq. 13: $\Delta C^m$ | `model.Outcome.savings` |
| Eq. 14–15: $\text{ROI}^m$ | `metrics.roi` |
| Eq. 16: Proposition 1 | `metrics.max_theta` |
| Eq. 17: $\lambda_{\max}$ | `metrics.max_missed_incident_rate` |
| Eq. 19–20: $p_{CV}$, $\text{VaR}_z$, $\text{CVaR}_z$ | `metrics.probability_of_profit`, `value_at_risk`, `conditional_value_at_risk` |
| Break-even accuracy | `model.break_even_accuracy` |

### Array conventions

Every input that can be uncertain has a leading **draw** axis, so the same
functions do one deterministic evaluation (1 draw) and a Monte Carlo run
(10,000 draws). Axis order is always draw $n$, severity $a$, task $k$, role $r$;
e.g. `role_task_effort` has shape (n, a, k, r).

## Files

```
config/baseline.yaml        every number, each with its source; our choices say "# ASSUMPTION"
src/casoria/params.py       pydantic models: loads + validates the YAML, dotted-path overrides
src/casoria/model.py        Eq. 1-13 as small pure functions; evaluate() puts them together
src/casoria/metrics.py      ROI, Proposition 1, Eq. 17, P(profit), VaR, CVaR
src/casoria/distributions.py mean + CV -> scipy Beta / Gamma (method of moments)
src/casoria/simulate.py     Monte Carlo runner -> summary table per scenario x archetype x CV x theta
src/casoria/sensitivity.py  one-at-a-time tornado, parameters listed in the YAML
src/casoria/plots.py        figures
run_all.py                  writes results/
tests/                      the validation targets below
```

## Outputs (`results/`)

| File | Content |
|---|---|
| `central_values.csv` | deterministic costs, savings, ROI at $\theta = 0.1$, Eq. 17 bound, per scenario and archetype |
| `mc_summary.csv` | $p_{CV}$, mean ROI, $\text{VaR}_{0.1}$, $\text{CVaR}_{0.1}$ per scenario × archetype × CV × $\theta$ |
| `max_confident_theta.csv` | the largest $\theta$ with $p_{CV}(\theta) \ge 0.95$ |
| `sensitivity.csv` | tornado table, ranked per archetype |
| `qualitative_checks.txt` | our results next to the paper's qualitative statements |
| `figures/p_profit_<scenario>.png` | $p_{CV}$ against $\theta$, one panel per CV |
| `figures/roi_distribution_<scenario>.png` | ROI at $\theta = 0.1$; boxes = quartiles, whiskers = 5th–95th percentile |
| `figures/tornado.png` | sensitivity of ROI at $\theta = 0.1$ |

## Validation

The tests check these deterministic central values (no uncertainty, before capex):

| | Paper / our recomputation | Code |
|---|---|---|
| Baseline analyst hours/day | L1 34.75, L2 29.5, L3 4.5 | ✓ |
| $C^{\text{noLLM}}$ | \$4,818/day | \$4,817.85 |
| Token demand $D$ | 20.6M tokens/day, 1 replica per self-hosted model | 20.625M, 1 |
| API-High $\Delta C$ | +\$708 (14.7%) | +\$707.7 |
| API-Mid | +\$573 (11.9%) | +\$573.2 |
| API-Low | −\$930 (−19.3%) | −\$930.4 |
| SH-High | −\$334 (−6.9%), 5 GPUs = \$960/day | −\$333.7 |
| SH-Mid | −\$192 (−4.0%) | −\$192.0 |
| SH-Low | −\$1,637 (−34.0%) | −\$1,637.4 |
| Break-even accuracy | 0.75 | 0.75 |
| Full automation ($\eta = 0$), API-High | $\Delta C / C^{\text{noLLM}} \approx 0.84$ | 0.837 |

Proposition 1 and Eq. 17 are property-tested on 100,000 random inputs.

### Against the paper's qualitative findings (reported, not enforced)

| Paper says | We get |
|---|---|
| At $CV = 0.05$, only high-accuracy API models are confidently profitable, for $\theta < 0.1$ roughly | Only API-High and API-Mid reach $p_{CV} \ge 0.95$, but only up to $\theta = 0.04$ and $0.02$. At $\theta = 0.10$, $p_{CV}$ is 0.81 for API-High |
| At $CV \ge 0.25$, no model is | ✓ none reaches 95% anywhere on the $\theta$ grid |
| $\text{VaR}_{0.1}$: the worst decile loses more than half the capex almost everywhere | ✓ $\text{VaR}_{0.1} > 0.5$ on 99% of the conservative grid; the exceptions are API-High ($\theta \le 0.14$) and API-Mid ($\theta \le 0.09$) at $CV = 0.05$ |
| $\eta$ dominates for accurate models; $\beta$ matters for weak ones, most for SH-Low; $N$ only for self-hosted | ✓ all three (see `tornado.png`) |
| SH-High loses money because GPU rent absorbs the time saved | ✓ \$626/day of analyst time saved vs \$960/day GPU rent |
| Full automation: API-High stays profitable only if a missed incident occurs less than once every ~7 years | ✓ 7.9 years at $\theta = 0.1$ |

The gap in the first row most likely comes from how finely the paper draws
its inputs. We draw $\eta$, $\beta$ and $E^m$ once per draw; if the paper draws
them independently per task, role or alert, the noise averages out and the
spread of the ROI shrinks. We have not tuned anything to close the gap.

## Assumptions (all also marked in the YAML or docstrings)

1. **High-severity output tokens = 4,000**, from the paper's stated 4:1 ratio.
2. **Request and token counts are per alert that needs an analyst**, not per
   task and role. This reproduces $D = 20.6\text{M}$ tokens/day.
3. **Mean + CV → distribution by method of moments**, with $\sigma = \mu \cdot CV$:

   $$
   \text{Gamma:}\quad \text{shape} = \frac{1}{CV^2}, \qquad \text{scale} = \mu \, CV^2
   $$

   $$
   \text{Beta:}\quad k = \frac{\mu (1 - \mu)}{\sigma^2} - 1, \qquad a = \mu k, \qquad b = (1 - \mu) k
   $$

4. **Infeasible Beta configurations are skipped.** A Beta distribution needs
   $\sigma^2 < \mu(1 - \mu)$. API-High's accuracy $\mu = 0.92$ at $CV = 0.35$ gives
   $\sigma^2 = 0.104 > 0.92 \cdot 0.08 = 0.074$, so no Beta distribution fits.
   The run warns and writes NaN rows with a `note`.
5. **$\theta$ is applied per draw**: $C_{\text{cap}} = \theta \cdot C^{\text{noLLM}}$ of that draw.
   This is what makes $N$ irrelevant for API models, as the paper reports.
6. **Shared draws across archetypes** (common random numbers): all six
   models are evaluated on the same random workload; only $E^m$ is drawn
   per model. Every stream has its own seed.
7. **Requests and tokens are drawn as continuous Gamma values**, not integers.
8. **"Confidently profitable" means $p_{CV}(\theta) \ge 0.95$**, a value we chose.
9. **1 GB = $10^9$ bytes**; this changes no GPU count here.

## Extending the model (planned risk terms)

`model.evaluate()` takes a list of **risk adjustments**: functions

```python
def my_risk(config, inputs, archetype_name, accuracy) -> np.ndarray:  # $ per window, shape (n,)
    ...
```

Their sum is subtracted from the savings:

$$
\Delta C^m_{\text{risk}} = \Delta C^m - \sum_i \text{risk}_i
$$

In the code this is `Outcome.savings_after_risk`.

The Monte Carlo runner and the tornado already use `savings_after_risk`, so
ROI, $p_{CV}$, VaR and CVaR pick the new terms up without other changes.
Planned terms:

- per-stage missed incidents (recall $\rho$, spot-check share $\kappa$, detection rate $d$, breach probability $q$)
- prompt-injection misses (attack rate $A$, success rate $s_{\text{inj}}$)
- a data-exposure cost for cloud models only

New parameters go into the YAML (and a pydantic model in `params.py`); a new
uncertain input becomes a field of `model.SocInputs` and a line under
`monte_carlo.distributions`; a new tornado bar is one line under
`sensitivity.parameters`.
