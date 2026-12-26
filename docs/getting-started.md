# Getting Started

This page takes you from a fresh clone to running the test suite and scoring
all four arms across the 112-scenario matrix. Everything runs offline on CPU in
seconds.

!!! warning "Work in progress"
    Phases 0–9 are complete and tested (321 passing tests). Phase 10's metrics
    and aggregation module (`tommind/eval/metrics.py`) is in place, while the
    CLI report generator, the optional LLM ToM arm (Phase 11), and
    `examples/offline_demo.py` (Phase 12) are still pending. See the
    [roadmap](roadmap.md).

---

## Requirements

- **Python 3.11 or later** (uses `match` statements and modern union typing).
- `numpy >= 2.0`, `pytest >= 8.0`, `matplotlib >= 3.8`, `anthropic >= 0.60`.
- No GPU and no API key are required. `ANTHROPIC_API_KEY` is optional and is
  reserved for the planned Phase 11 LLM arm.

## Install

```bash
git clone https://github.com/mamuncseru/Theory-Of-Mind-Agent.git
cd Theory-Of-Mind-Agent

python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

There is no build step. `tommind/` lives at the repository root, so running
Python from the repo root imports `tommind` directly.

---

## Step 1: Run the test suite

```bash
.venv/bin/python -m pytest
```

You should see **321 passed, 6 skipped** in about 2 seconds. The 6 skipped tests
are division-task-only assertions in `tests/test_scenarios.py` skipped on the
6 non-division templates.

Key test files to look at first:

- `tests/test_belief.py` — negative evidence, ruled-out values, and emergent
  Sally–Anne false beliefs.
- `tests/test_perspective.py` — common-ground observation attribution and
  derived false beliefs.
- `tests/test_inverse.py` — Bayesian posterior over `(goal, stance)` and
  visibility-gated evidence.
- `tests/test_predictors.py` — the four arms (`tom`, `no_tom`, `frequency`,
  `uniform`) and the wrong-goal failure mode of `no_tom`.
- `tests/test_ego.py` — the 8/8 vs 0/8 cooperative division result and the
  0/8-tell control check.

## Step 2: Run the 112-scenario matrix

Until the Phase 10 CLI wrapper lands, you can run and summarise the full matrix
directly from Python:

```bash
.venv/bin/python - <<'EOF'
from tommind.eval.scenarios import suite
from tommind.eval.runner import run_matrix
from tommind.eval.metrics import score_all, by_arm, by_condition

setups = suite(seeds=range(8))
results = run_matrix(setups)
scores = score_all(results)

for arm, s in by_arm(scores).items():
    print(
        f"{arm:10s} n={s.episodes:3d} succ={s.success:.3f} "
        f"acc={s.accuracy:.3f} ll={s.log_loss:.3f} "
        f"bel={s.belief_accuracy:.3f} goal={s.goal_accuracy:.3f} told={s.told:.3f}"
    )
EOF
```

Output:

```text
frequency  n=112 succ=0.929 acc=0.256 ll=1.436 bel=0.000 goal=0.000 told=0.000
no_tom     n=112 succ=0.929 acc=0.492 ll=1.304 bel=0.794 goal=0.696 told=0.000
tom        n=112 succ=1.000 acc=0.515 ll=1.163 bel=1.000 goal=0.804 told=0.071
uniform    n=112 succ=0.929 acc=0.000 ll=1.365 bel=0.000 goal=0.000 told=0.000
```

How to read the columns:

| Column | Meaning |
| --- | --- |
| `succ` | Fraction of episodes that achieved the scenario's win condition within budget |
| `acc` | Top-1 accuracy predicting the other agent's next action on visible steps |
| `ll` | Mean negative log-likelihood (log-loss) of the other agent's actual action on visible steps (lower is better) |
| `bel` | Fraction of visible steps where the arm's model of the other's belief about the goal item matches the other's real internal belief |
| `goal` | Fraction of episodes whose final inferred goal matches the other's true goal |
| `told` | Fraction of episodes where the ego issued a `Tell` action |

---

## What next

- Follow the data flow from prologue to score in the [End-to-End Guide](end-to-end.md).
- Work through the four hands-on [Tutorials](tutorials/index.md).
- Read [Concepts](concepts.md) for the observation model, common ground, and
  inverse-planning likelihood.
- Inspect the full tables on [Results](results.md).
