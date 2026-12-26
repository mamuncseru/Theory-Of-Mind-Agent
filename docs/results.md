# Results

All numbers on this page come from running `run_matrix(suite(seeds=range(8)))`
and scoring with `tommind/eval/metrics.py` across all **112 scenarios** (8
templates × 2 layouts where applicable × 8 seeds) and all **4 predictor arms**.
Everything runs offline on CPU.

!!! warning "Work in progress"
    These are the verified Phase 9–10 offline numbers from the current
    codebase. The automated Phase 10 report writer and the Phase 11 LLM ToM arm
    are not built yet.

<div class="ag-verdict" markdown>
**Verdict so far:** On tasks where a partner's false belief gates success
(`coop_division_false_belief`), the explicit ToM model achieves **8/8 (1.000)**
against **0/8 (0.000)** for the projection control — while behaving
step-for-step identically with **0/8 tells** on the matched control
(`coop_division_control`). Across all visible false-belief steps (40 episodes),
ToM models the partner's belief with **1.000** accuracy vs **0.000** for
`no_tom`, and cuts action log-loss from **1.377** to **0.893**.
</div>

---

## Overall summary (all 112 scenarios)

| Arm | n | Success | Acc. | Log-loss ↓ | Belief | Goal | Told |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`tom`** | 112 | **1.000** | **0.515** | **1.163** | **1.000** | **0.804** | 0.071 |
| `no_tom` | 112 | 0.929 | 0.492 | 1.304 | 0.794 | 0.696 | 0.000 |
| `frequency` | 112 | 0.929 | 0.256 | 1.436 | 0.000 | 0.000 | 0.000 |
| `uniform` | 112 | 0.929 | 0.000 | 1.365 | 0.000 | 0.000 | 0.000 |

---

## Breakdown by epistemic condition

The three conditions separate *why* an arm wins:

| Condition | Arm | n | Success | Acc. | Log-loss ↓ | Belief | Goal | Told |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `control` | `tom` | 40 | 1.000 | 0.666 | 0.971 | 1.000 | 0.800 | 0.000 |
| `control` | `no_tom` | 40 | 1.000 | **0.729** | **0.782** | 1.000 | 0.800 | 0.000 |
| `control` | `frequency` | 40 | 1.000 | 0.234 | 1.459 | 0.000 | 0.000 | 0.000 |
| `control` | `uniform` | 40 | 1.000 | 0.000 | 1.357 | 0.000 | 0.000 | 0.000 |
| `false_belief` | **`tom`** | 40 | **1.000** | **0.480** | **1.127** | **1.000** | **0.875** | 0.200 |
| `false_belief` | `no_tom` | 40 | 0.800 | 0.380 | 1.722 | 0.506 | 0.575 | 0.000 |
| `false_belief` | `frequency` | 40 | 0.800 | 0.291 | 1.414 | 0.000 | 0.000 | 0.000 |
| `false_belief` | `uniform` | 40 | 0.800 | 0.000 | 1.344 | 0.000 | 0.000 | 0.000 |
| `ignorance` | `tom` | 32 | 1.000 | 0.222 | 1.735 | 1.000 | 0.719 | 0.000 |
| `ignorance` | `no_tom` | 32 | 1.000 | 0.181 | 1.565 | 1.000 | 0.719 | 0.000 |
| `ignorance` | `frequency` | 32 | 1.000 | 0.222 | 1.433 | 0.000 | 0.000 | 0.000 |
| `ignorance` | `uniform` | 32 | 1.000 | 0.000 | 1.441 | 0.000 | 0.000 | 0.000 |

Notice the honest cost of a wider hypothesis space on `control`: because `tom`
carries extra `located:<box>` stances alongside `tracked` and `informed`, its
early-step log-loss on `control` is slightly higher than `no_tom` (0.971 vs
0.782) until evidence concentrates the posterior. When a false belief actually
occurs, the gap flips sharply in `tom`'s favour (1.127 vs 1.722).

---

## False-belief steps only

Restricting scoring strictly to visible steps where `other_belief` diverges
from the true world on the goal item (40 episodes):

| Arm | Episodes with FB steps | FB action acc | FB log-loss ↓ | FB belief acc |
| --- | --- | --- | --- | --- |
| **`tom`** | 40 | 0.600 | **0.893** | **1.000** |
| `no_tom` | 40 | 0.600 | 1.377 | 0.000 |
| `frequency` | 40 | 0.000 | 1.514 | 0.000 |
| `uniform` | 40 | 0.000 | 1.269 | 0.000 |

Top-1 action accuracy ties at 0.600 because two boxes often lie in the same
cardinal direction from the partner — every hypothesis says "move west" during
the corridor walk, so argmax cannot separate them while log-loss and belief
accuracy do.

---

## Per-template breakdown (`tom` vs `no_tom`)

| Template | Arm | n | Success | Acc. | Log-loss ↓ | Belief | Goal | Told |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `coop_division_false_belief` | **`tom`** | 8 | **1.000** | **0.818** | **0.760** | **1.000** | **1.000** | 1.000 |
| `coop_division_false_belief` | `no_tom` | 8 | 0.000 | 0.000 | 3.642 | 0.000 | 0.500 | 0.000 |
| `coop_division_control` | `tom` | 8 | 1.000 | 0.889 | 0.726 | 1.000 | 1.000 | 0.000 |
| `coop_division_control` | `no_tom` | 8 | 1.000 | 0.889 | 0.587 | 1.000 | 1.000 | 0.000 |
| `coop_false_belief` | `tom` | 16 | 1.000 | 0.375 | **1.352** | **1.000** | 1.000 | 0.000 |
| `coop_false_belief` | `no_tom` | 16 | 1.000 | 0.377 | 1.390 | 0.849 | 1.000 | 0.000 |
| `coop_control` | `tom` | 16 | 1.000 | 0.471 | 1.355 | 1.000 | 1.000 | 0.000 |
| `coop_control` | `no_tom` | 16 | 1.000 | 0.440 | 1.274 | 1.000 | 1.000 | 0.000 |
| `coop_ignorance` | `tom` | 16 | 1.000 | 0.222 | 1.735 | 1.000 | 1.000 | 0.000 |
| `coop_ignorance` | `no_tom` | 16 | 1.000 | 0.181 | 1.565 | 1.000 | 1.000 | 0.000 |
| `comp_false_belief` | `tom` | 16 | 1.000 | 0.417 | **1.086** | **1.000** | **0.688** | 0.000 |
| `comp_false_belief` | `no_tom` | 16 | 1.000 | 0.573 | 1.094 | 0.417 | 0.188 | 0.000 |
| `comp_control` | `tom` | 16 | 1.000 | 0.750 | 0.709 | 1.000 | 0.500 | 0.000 |
| `comp_control` | `no_tom` | 16 | 1.000 | 0.938 | 0.388 | 1.000 | 0.500 | 0.000 |
| `comp_ignorance` | `tom` | 16 | 1.000 | — | — | — | 0.438 | 0.000 |
| `comp_ignorance` | `no_tom` | 16 | 1.000 | — | — | — | 0.438 | 0.000 |

In `comp_ignorance`, the ego wins the race before the partner enters its room,
so there are zero visible partner steps (`—`).

---

## Findings and caveats

1. **Where ToM changes the outcome:** In `coop_division_false_belief`, the
   13-step budget has no slack — the partner must walk straight to `box5`
   instead of detouring to `box1`. Because `tom` tracks common ground, it sees
   the gap on turn 0, spends one turn on `Tell`, and finishes 8/8 in 11.0 steps.
   `no_tom` never speaks and finishes 0/8.
2. **Where ToM changes inference but not outcome:** In `comp_false_belief`, the
   ego already knows where the prize is, so both arms win in the same number of
   steps. Even so, `tom` infers the rival's true goal on **68.8%** of episodes
   versus **18.8%** for `no_tom` (which invents the decoy goal to explain the
   detour).
3. **Dropped scenario:** A "follow the better-informed rival" competitive
   scenario was built and removed because room-scoped visibility hides the
   rival at the doorway — right when their path stops being generic and starts
   naming a box. That is a real property of room-scoped sight, not a tuning
   failure.
