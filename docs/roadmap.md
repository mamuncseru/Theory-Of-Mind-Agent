# Roadmap

This project is built in 13 phases (0–12). Phases 0–9 are complete and covered
by 321 passing tests; Phase 10 is underway. The full status log and bug notes
live in [ROADMAP.md](https://github.com/mamuncseru/Theory-Of-Mind-Agent/blob/main/ROADMAP.md).

!!! warning "Work in progress"
    Phases 10 (report generator & tests), 11 (LLM ToM arm), and 12 (offline
    demo script & final write-up) are not finished yet.

| Phase | Milestone | State |
| --- | --- | --- |
| 0 | **Scaffold** — repo, venv, package skeleton, pytest, smoke tests | ✅ Done |
| 1 | **World model** — rooms/doorways, precomputed visibility, item-location union, 8-verb action grammar | ✅ Done |
| 2 | **Environment** — room-scoped sight, container opacity, negative evidence, quiet failure transitions | ✅ Done |
| 3 | **Belief state** — `WorldBelief` last-observed-value store, ruled-out values, testimony, `imagine()` | ✅ Done |
| 4 | **Planner & belief-driven actors** — memoised BFS, expected sequential search, softmax-rational distribution, `BeliefDrivenActor` | ✅ Done |
| 5 | **ToM part 1: perspective taking** — common-ground observation attribution, frozen beliefs, derived false beliefs | ✅ Done |
| 6 | **ToM part 2: inverse planning** — Bayesian posterior over `(goal, stance)`, ordered `sync → predict → record` cycle | ✅ Done |
| 7 | **Baselines** — `Predictor` protocol with `tom`, `no_tom` (projection control), `frequency`, and `uniform` arms | ✅ Done |
| 8 | **Scenario suite** — 8 prologue-built templates across cooperative/competitive × control/ignorance/false-belief on 2 layouts | ✅ Done |
| 9 | **Ego policies** — shared `EgoAgent` reading only the `Predictor` surface; belief repair via `Tell`; `run_episode` & `run_matrix` | ✅ Done |
| 10 | **Evaluation harness** — `tommind/eval/metrics.py` built (scoring, summaries, bootstrap CIs, paired difference); CLI report script & metric tests pending | 🚧 In progress |
| 11 | **LLM ToM arm** — structured-output predictor over narrated belief model vs raw-history predictor; offline scripted client + optional `ANTHROPIC_API_KEY` | ⏳ Not started |
| 12 | **Demo & write-up** — `examples/offline_demo.py`, final report | ⏳ Not started |

## Bugs caught by the tests along the way

Documenting real bugs from the build log is part of keeping the comparison
honest:

- **Fear of looking (Phase 4):** an agent refused to open boxes because a
  single pessimistic future could only disappoint. Fixed by splitting `Open`
  outcomes into found vs missed-and-ruled-out.
- **Unrecognised completion (Phase 4):** dropping an item at the dropoff looked
  like losing it. Fixed by checking `believes_satisfied` first in `cost_to_go`.
- **Free junk pickup (Phase 6):** carrying an irrelevant item scored as zero
  cost, causing take/drop loops. Fixed by billing encumbered hands `ACT_COST`.
- **Tie-break hallucinations (Phase 9):** `predicted_belief()` originally
  returned the MAP hypothesis' private belief, causing `Tell` on a tie-break.
  Replaced with a posterior marginal gated at 0.5 (and 0.3 for movement hunches).
- **Blank ToM prior at episode start (Phase 9):** discarding the prologue's
  joint history made the ego explain something both agents had just watched.
  Fixed by carrying `ego_tom_prior` out of `_Stage`.
