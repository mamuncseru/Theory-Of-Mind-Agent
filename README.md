# Theory of Mind Agent

[![Docs](https://img.shields.io/badge/docs-mamuncseru.github.io-7c3aed)](https://mamuncseru.github.io/Theory-Of-Mind-Agent/)
![Status](https://img.shields.io/badge/status-work%20in%20progress-f59e0b)
![Python](https://img.shields.io/badge/python-3.11%2B-3776ab)

An agent that maintains an explicit, inspectable belief model of **another**
agent — what it knows, what it wants, and what it *falsely* believes — updates
that model from observed actions, and uses it to decide what to do. Compared
against an otherwise identical control that projects its own knowledge onto the
other agent.

📖 **Documentation:** <https://mamuncseru.github.io/Theory-Of-Mind-Agent/>

## The question

> Does an explicit theory-of-mind model earn its keep — improving both
> belief-prediction accuracy and task success — against an otherwise identical
> agent that shares the same planner, policy, and goal space, and only lacks the
> ability to represent a worldview different from its own?

If two agents always observe the same world, modelling the other is cheap:
assume they think what you think. That baseline is hard to beat — until
information is asymmetric. When Alice steps out of the room and Bob moves the
ball, Alice will walk to where the ball *was*. An agent that predicts her by
projecting its own knowledge predicts the wrong room (and invents a wrong goal
to explain her detour); an agent that tracks *what Alice could have seen*
predicts the right one, and can then repair her belief (`Tell`) when the task
turns on it.

This repo builds that situation as a partially observable simulator, makes the
false belief emerge from the observation model rather than from a script, and
scores all four arms on it.

## Headline result

Across **112 scenarios** (8 templates across cooperative/competitive ×
control/ignorance/false-belief, 2 layouts, 8 seeds each), all run offline on
CPU:

| Slice | Arm | Task success | Action log-loss | Belief accuracy | Goal accuracy | Told |
| --- | --- | --- | --- | --- | --- | --- |
| `coop_division_false_belief` (8 ep) | **ToM** | **1.000 (8/8)** | **0.760** | **1.000** | **1.000** | 1.000 (8/8) |
| `coop_division_false_belief` (8 ep) | `no_tom` | 0.000 (0/8) | 3.642 | 0.000 | 0.500 | 0.000 (0/8) |
| `coop_division_control` (8 ep) | **ToM** | 1.000 (8/8) | 0.726 | 1.000 | 1.000 | 0.000 (0/8) |
| `coop_division_control` (8 ep) | `no_tom` | 1.000 (8/8) | 0.587 | 1.000 | 1.000 | 0.000 (0/8) |
| False-belief steps only (40 ep) | **ToM** | — | **0.893** | **1.000** | — | — |
| False-belief steps only (40 ep) | `no_tom` | — | 1.377 | 0.000 | — | — |
| All 112 scenarios | **ToM** | **1.000** | **1.163** | **1.000** | **0.804** | 0.071 |
| All 112 scenarios | `no_tom` | 0.929 | 1.304 | 0.794 | 0.696 | 0.000 |

Three takeaways hold up cleanly:

- **Prediction changes the outcome where belief gates the task.** On
  `coop_division_false_belief`, the ToM arm succeeds **8/8** by spending its
  first turn telling the misled partner where their item actually is; `no_tom`
  succeeds **0/8**.
- **The control is kept honest.** On `coop_division_control` (partner correctly
  informed), both arms are step-for-step identical (9.0 steps, **0/8** tells).
  The ToM arm is not simply chattier; it speaks only when it perceives a gap.
- **Where the ego already holds good information, ToM does not move task
  success.** In the competitive races (`comp_*`), both arms finish in the exact
  same number of steps — modelling the other mind improves belief and goal
  inference without changing the winner.

See [Results](https://mamuncseru.github.io/Theory-Of-Mind-Agent/results/) for
all four arms (`tom`, `no_tom`, `frequency`, `uniform`), per-template
breakdowns, and caveats.

## Quick start

```bash
git clone https://github.com/mamuncseru/Theory-Of-Mind-Agent.git
cd Theory-Of-Mind-Agent

python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest              # 321 passed, 6 skipped (CPU only)
```

Everything runs offline. `ANTHROPIC_API_KEY` is optional and is reserved for
the planned LLM-based ToM arm (Phase 11).

## How the comparison is kept honest

| Commitment | Enforced by |
| --- | --- |
| **Emergent false beliefs:** no `false_belief = True` flag anywhere; every scenario plays a prologue so stale beliefs fall out of room-scoped sight and container opacity | `tommind/eval/scenarios.py` (`_Stage`) and `tests/test_scenarios.py` |
| **Belief-driven partner:** the other agent genuinely plans over its own `WorldBelief`, so a false belief produces real detours and surprise | `BeliefDrivenActor` (`tommind/agents/actor.py`) |
| **Single-axis ablation:** `NoToMPredictor` is literally the same `InversePlanner` with only the `INFORMED` stance; both arms run identical `EgoAgent` policy code | `tommind/tom/predictors.py` and `tommind/agents/ego.py` |
| **Predict before record:** the episode loop enforces `observe → predict → act → record` and scores only steps where the other agent is visible | `run_episode` (`tommind/eval/runner.py`) |
| **Readable ground truth:** the scorer reads the simulated partner's actual `WorldBelief` (never shown to the ego) to measure belief accuracy directly | `score_episode` (`tommind/eval/metrics.py`) |

## Status

| Phase | State |
| --- | --- |
| 0–4: scaffold, gridworld, environment, `WorldBelief`, planner & belief-driven actor | ✅ Done |
| 5–7: common-ground perspective taking, Bayesian inverse planning, `Predictor` baselines | ✅ Done |
| 8–9: prologue-built scenario suite (8 templates), `EgoAgent` policies, episode runner | ✅ Done |
| 10: evaluation harness (metrics, aggregation, bootstrap CIs built; report script & tests pending) | 🚧 In progress |
| 11–12: LLM ToM arm (`ANTHROPIC_API_KEY` + offline mock), `examples/offline_demo.py`, final report | ⏳ Not started |

The full plan, design commitments, and bug log are in [ROADMAP.md](ROADMAP.md).

## Layout

```
tommind/
  world/    partially observable gridworld: rooms, opaque containers, actions
  agents/   belief states, goal-conditioned planner, belief-driven actor, ego policy
  tom/      common-ground perspective taking, inverse planning, predictor arms
  eval/     prologue-built scenarios, episode runner, metrics & bootstrap CIs
tests/      offline test suite (321 passed, 6 skipped)
examples/   runnable demos (Phase 12)
results/    evaluation outputs (gitignored subdirectories)
docs/       this project's documentation site
```

## Documentation site

```bash
pip install -r requirements-docs.txt
mkdocs serve
```

It deploys to GitHub Pages automatically on every push to `main`.
