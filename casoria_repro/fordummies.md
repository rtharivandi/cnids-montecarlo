# What this code does, in plain words

This page explains the project without assuming you know statistics or
Monte Carlo simulation. The technical details are in `README.md`.

---

## 1. The question

A security team (a SOC, Security Operations Center) gets about 1,000 alerts
a day. Analysts look at the important ones, figure out what happened and
write it up. That costs money: analyst hours.

**Should the team buy an AI assistant (a large language model, LLM) to help
with that work, and will it actually save money?**

The paper we reproduce (Casoria et al., 2026) answers this with a cost
model. Our code rebuilds that model so we can check its numbers, understand
it, and later add risks the paper leaves out.

---

## 2. The basic calculation (no randomness yet)

Think of it as a household budget with two columns.

**Without the AI**, the team spends about 69 analyst hours a day on alerts.
At US analyst wages that is about **\$4,818 a day**.

**With the AI**, two things change:

1. **Analysts spend less time when the AI is right.** If the AI's answer is
   correct, the analyst only needs 75% of the usual time (to ask the AI and
   check its answer).
2. **Analysts spend more time when the AI is wrong.** If the answer is
   wrong, the analyst redoes the task by hand and loses extra time: 175% of
   the usual time.

On top of that, the AI itself costs money: either a **per-use fee** to a
cloud provider (paid per "token", roughly per word), or **rented GPUs** (the
hardware) if the team runs the model itself.

**Savings = cost without AI − cost with AI.**

Example for the best cloud model in the paper ("API-High", Grok-3):

| | per day |
|---|---|
| Analysts without AI | \$4,818 |
| Analysts with AI | \$3,999 |
| AI usage fees | \$111 |
| **Savings** | **\$708** (about 15%) |

The model is 92% accurate, so it is wrong 8% of the time. Those mistakes
cost enough that the savings are modest. A model needs to be right **more
than 75% of the time** just to save any analyst time at all. Below that, it
creates more work than it removes.

Some models lose money even at their best guess. The big self-hosted model
saves \$626 a day of analyst time but costs \$960 a day in GPU rent.

---

## 3. Why one number is not enough

Every input above is a **guess**: 1,000 alerts a day, 10 minutes per easy
alert, 75% of the time when the AI is right, 92% accuracy. Reality can
differ, and nobody knows by exactly how much.

If we only compute the result for the best guesses, we get one number
("+\$708 a day") that looks far more certain than it is. Decision-makers
need to know: **how likely is it that this works out, and how bad is it if
it doesn't?**

---

## 4. Monte Carlo, explained simply

Monte Carlo simulation means: **instead of computing one answer, compute
thousands of answers in thousands of slightly different "possible worlds",
and look at the spread.**

An analogy: you want to know how long your commute takes. One answer is
"25 minutes". A better answer comes from imagining 10,000 mornings. On each
one, traffic, weather and train delays are a little different. On most
mornings you arrive in 20–30 minutes, but on 1 in 10 you take over 45. That
second answer is what you need when you have an important meeting.

Our code does exactly that:

1. **Make one possible world.** For each uncertain input, pick a random
   value near the best guess. For example, the alert count might be 1,040
   today, effort per alert 9.5 minutes, AI accuracy 0.90.
2. **Run the budget calculation** from section 2 for that world.
3. **Repeat 10,000 times.**
4. **Count and summarize** the 10,000 results (section 6).

### How "near the best guess" is decided

Every uncertain input gets the same amount of wobble, called the
**coefficient of variation (CV)**. A CV of 5% means a typical world is off
by about 5% from the best guess; a CV of 35% means about 35%. We run
everything at four levels (5%, 15%, 25%, 35%) to see how much the answer
depends on how unsure we are.

The random values come from two standard bell-like shapes:

- **Beta distribution** for things that must stay between 0 and 1, like
  accuracy (you can't be 105% accurate).
- **Gamma distribution** for things that must stay positive but have no
  upper limit, like alert counts or minutes of work.

Both are set up so that on average they give the best guess, with the
chosen amount of wobble.

**Which inputs wobble?** AI accuracy, the time factors (75% when right,
175% when wrong), alert count, effort per alert, and AI usage per alert.
Wages, prices and the hardware are taken as fixed.

---

## 5. The investment question: capex and ROI

Adopting the AI also costs a **one-off amount up front**: integration work,
setup, maybe hardware. This is called **capex** (capital expenditure). It is
spread over 3 years.

Nobody knows that amount in advance, so the paper expresses it as a share
of the daily analyst budget, called **θ (theta)**. θ = 10% means the setup
costs, spread over 3 years, amount to 10% of the daily analyst cost (about
\$480 a day, or about \$528,000 in total). We try every θ from 1% to 100%.

**ROI (return on investment)** then says how the savings compare to that
capex:

- ROI = 0: the savings exactly pay back the capex.
- ROI = +0.5: you get the capex back plus 50% on top.
- ROI = −1: the savings are zero, so the whole capex is lost.
- ROI below −1: the AI costs more to run than it saves, so you lose the
  capex *and more*.

For API-High at θ = 10% with the best guesses: savings \$708 a day vs. capex
\$482 a day, so ROI ≈ **+0.47**.

---

## 6. The metrics, and how each one is collected

After the 10,000 worlds, each model and each θ has 10,000 ROI values. We
boil them down to four numbers:

| Metric | Question it answers | How it is computed from the 10,000 results |
|---|---|---|
| **P(profit)**, probability of profit | "How often does this pay off?" | Count the worlds with ROI above 0, divide by 10,000. |
| **Mean ROI** | "What happens on average?" | Average of the 10,000 ROI values. |
| **VaR 10%** (Value at Risk) | "In a bad year (1 in 10), how much do we lose *at least*?" | Sort the results from worst to best, take the value at the 10% mark (result number 1,000), flip its sign. |
| **CVaR 10%** (Conditional Value at Risk) | "In that worst 10%, how much do we lose *on average*?" | Average of the worst 1,000 results, sign flipped. Not in the paper; we add it because our paper is about rare, expensive outcomes. |

VaR and CVaR are written as losses, so **bigger is worse**. A VaR of 0.26
means: in the worst 10% of worlds, you lose at least 26% of the capex.

We also report the **largest θ that still gives at least a 95% chance of
profit**. In plain words: how much can you spend up front and still be
quite sure it pays off?

### Example: API-High at θ = 10%

| Uncertainty (CV) | P(profit) | Mean ROI | VaR 10% | CVaR 10% |
|---|---|---|---|---|
| 5% | 81% | +0.48 | 0.26 | 0.61 |
| 15% | 67% | +0.46 | 1.62 | 3.25 |
| 25% | 60% | +0.48 | 1.67 | 6.11 |

The **average stays the same** (about +0.47), but as uncertainty grows, the
chance of profit drops and the bad cases get much worse. At 25% CV, the
worst 10% of worlds lose on average **six times the capex**. This is why one
best-guess number is misleading.

---

## 7. Three "what if" scenarios

The whole simulation runs three times, each with different assumptions about
how analysts work with the AI:

| Scenario | Assumption |
|---|---|
| **Conservative** (the paper's baseline) | Right answer: 75% of the usual time. Wrong answer: 175%. |
| **No rework penalty** | Wrong answers cost no extra time, only the normal 100%. |
| **Full automation** | When the AI is right, the analyst spends no time at all; humans only fix mistakes. |

Full automation is the optimistic upper bound: API-High saves about 84% of
the analyst budget there.

---

## 8. Which input matters most? (the tornado chart)

This part is **not** Monte Carlo. It is simpler: take the best-guess
budget, then **turn one knob at a time** 25% down and 25% up, keep
everything else fixed, and see how much the ROI moves.

The result is drawn as a "tornado chart": one horizontal bar per input,
with the biggest bars at the top. The longest bar is the input whose
uncertainty matters most.

The main findings, which match the paper:

- For accurate models, **how much time analysts still spend when the AI is
  right** (the 75%) matters most.
- For weak models, **accuracy** and **the cost of fixing mistakes** matter
  most.
- **The number of alerts** matters only for self-hosted models, because
  their GPU bill is fixed while cloud fees grow with use.

---

## 9. What the code produces

Running `python run_all.py` creates a `results/` folder:

| File | What's in it |
|---|---|
| `central_values.csv` | The budget calculation with best guesses only (section 2), for every model and scenario |
| `mc_summary.csv` | The four metrics (section 6) for every scenario × model × CV × θ |
| `max_confident_theta.csv` | The largest θ with at least a 95% chance of profit |
| `sensitivity.csv` | The tornado table (section 8) |
| `qualitative_checks.txt` | Our results next to what the paper says |
| `figures/p_profit_*.png` | Chance of profit against θ, one panel per CV level |
| `figures/roi_distribution_*.png` | The spread of the 10,000 ROI values per model (box plots) |
| `figures/tornado.png` | The tornado chart |

---

## 10. Which part of the code does what

A run goes through the files in this order:

```
config/baseline.yaml          all the numbers (the "best guesses") and their sources
        │
        ▼
src/casoria/params.py         reads the numbers and checks them
        │
        ▼
run_all.py                    the conductor: calls everything below, saves the results
   ├── model.py               the budget calculation (section 2)
   ├── simulate.py            the 10,000 possible worlds (section 4)
   │     └── distributions.py     how random values are drawn (Beta, Gamma)
   ├── metrics.py             ROI, P(profit), VaR, CVaR (sections 5-6)
   ├── sensitivity.py         one knob at a time (section 8)
   └── plots.py               the figures
```

| File | Job, in one sentence |
|---|---|
| `config/baseline.yaml` | Every number the model uses, each with a comment saying where it comes from. Our own guesses are marked `ASSUMPTION`. **To change an input, change it here, never in the code.** |
| `src/casoria/params.py` | Loads the YAML file and refuses it if something is wrong: shares that don't add up to 100%, accuracy above 1, a misspelled name. Also applies scenario changes ("set the rework penalty to 0"). |
| `src/casoria/model.py` | The budget calculation from section 2, split into small functions, one per formula in the paper: analyst hours without AI, hours with AI, token fees, GPU count and rent, savings. Works the same for 1 world or 10,000 at once. |
| `src/casoria/distributions.py` | Turns "best guess + wobble (CV)" into a random-number generator of the right shape (Beta or Gamma). Raises an error when the wobble is too big for a value that must stay between 0 and 1. |
| `src/casoria/simulate.py` | Creates the 10,000 worlds for every scenario and CV level, runs `model.py` on them, and collects the metrics into one table. All six models are tested on the same random worlds, so they are compared fairly. A fixed random seed means every run gives exactly the same numbers. |
| `src/casoria/metrics.py` | The formulas for ROI, the largest θ that still pays off, P(profit), VaR and CVaR. |
| `src/casoria/sensitivity.py` | The one-knob-at-a-time analysis. Which knobs to turn is listed in the YAML file, so adding a knob needs no code change. |
| `src/casoria/plots.py` | Draws the three kinds of figures. |
| `run_all.py` | Runs everything in order and writes the `results/` folder. Also prints the comparison with the paper. |
| `tests/` | Automatic checks (72 of them). Most importantly, they confirm the code reproduces the paper's numbers (e.g. \$4,818 baseline cost, +\$708 savings for API-High) to the dollar. |

---

## 11. Known gaps

- **One case can't be simulated.** The most accurate model (92%) at the
  highest uncertainty (35%) would need random accuracy values above 100%.
  The Beta shape can't do that, so that case is skipped and marked in the
  results.
- **Our results are a bit more pessimistic than the paper's** at low
  uncertainty. The paper says the best cloud model is "confidently
  profitable" for θ up to about 10%; we get about 4%. Most likely the paper
  draws its random values in finer pieces (per task or per alert), which
  averages out the noise. Its exact method isn't published.
- **The paper assumes every AI mistake is caught.** A wrong answer costs
  only analyst time, never a missed attack. In real intrusion detection, an
  alert the AI wrongly dismisses may never be looked at again. Adding that
  risk, along with prompt injection and data leaks to cloud providers, is
  the next step of our seminar paper. The code has a ready-made slot for it
  (`risk_adjustments` in `model.py`).

---

## Symbol cheat sheet

| Symbol | Meaning |
|---|---|
| N | alerts per day (1,000) |
| E | AI accuracy: share of answers that are right |
| η (eta) | share of the usual analyst time still needed when the AI is right (0.75) |
| β (beta) | extra time when the AI is wrong (0.75, i.e. 175% of the usual time) |
| CV | how uncertain the inputs are (5%–35%) |
| θ (theta) | up-front cost (capex) as a share of the daily analyst budget |
| ROI | return on investment: savings compared with capex |
| VaR / CVaR | how much is lost in the worst 10% of worlds (at least / on average) |
| SOC | Security Operations Center, the team handling alerts |
| API / self-hosted | AI rented per use from a cloud provider / run on your own (rented) GPUs |
