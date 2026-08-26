# Roadmap — Theory-of-Mind Agent

**Goal.** Build an agent that maintains an explicit, inspectable belief model of
another agent — what it *knows*, what it *wants*, and what it *falsely believes* —
updates that model from observed actions, and uses it to act. Show that the model
pays for itself: measure task success and belief-prediction accuracy against a
baseline agent that has no explicit ToM model, on scenarios built around
information asymmetry and false belief.

## Design commitments

These are the decisions that make the result meaningful rather than circular.

1. **False beliefs are emergent, not scripted.** Every agent's belief is a
   *last-observed-value* store over a partially observable world. If Alice leaves
   the room and Bob moves the ball, Alice's belief is stale *because the simulator
   never delivered her an observation* — nobody writes `alice.false_belief = True`.
   The Sally–Anne structure falls out of the observation model.
2. **The other agent genuinely acts on its beliefs.** The partner/opponent plans
   over *its own* belief-world, so a wrong belief produces wrong behaviour that is
   actually observable. Predicting it is a real inference problem.
3. **Ground truth for belief accuracy is readable.** Because the other agent is
   simulated, its true internal belief state is available to the scorer (never to
   the ego agent). So "did the ToM model correctly represent what the other
   believes" is directly measurable, not a proxy.
4. **The baseline differs in exactly one thing.** `NoToM` shares the ego's
   planner, policy, and action space; it only replaces perspective-taking with
   *projection* — it assumes the other knows what the ego knows. Any performance
   gap is attributable to the ToM model, not to a better planner.
5. **Everything runs offline.** No API key is required for the full experiment;
   the LLM layer is an additional arm with a scripted client for tests.

## Phases

- [x] **Phase 0 — Scaffold.** Repo, venv, package skeleton, pytest, roadmap, smoke tests.
- [x] **Phase 1 — World model.** Grid with rooms/doors, movable objects, opaque
      containers, agent state, action grammar, deterministic serialization.
- [x] **Phase 2 — Environment.** Visibility model (room-scoped + container opacity),
      observation generation per agent, transition semantics, episode loop, seeding.
- [x] **Phase 3 — Belief state.** `WorldBelief` last-observed-value store;
      observation → belief update with negative evidence (looking and not finding
      rules a location *out*) and testimony; materialise a believed world.
- [x] **Phase 4 — Planner & belief-driven actors.** Goal-conditioned planner over
      the *believed* world (navigate → open → take → deliver, search on failure),
      a softmax-rational action distribution to serve as the likelihood term, and
      an actor that acts on its belief so false beliefs produce false behaviour.
- [x] **Phase 5 — ToM part 1: perspective taking.** Maintain a model of the other's
      knowledge by simulating *their* observability; freeze unobserved facts;
      flag divergence from ground truth as an explicit false belief.
- [x] **Phase 6 — ToM part 2: inverse planning.** Bayesian posterior over
      (goal, belief-hypothesis) from the observed action sequence, using the
      Phase-4 planner as the likelihood; produce next-action predictions.
- [x] **Phase 7 — Baselines.** Common `Predictor` interface; `NoToMPredictor`
      (projection), plus frequency and uniform floors.
- [x] **Phase 8 — Scenario suite.** Cooperative and competitive scenarios with and
      without information asymmetry, including canonical false-belief structures;
      seeded generator + hand-authored diagnostic cases.
- [x] **Phase 9 — Ego policies.** Turning predictions into behaviour: cooperative
      complement/belief-repair (`tell`), competitive intercept/preempt.
- [ ] **Phase 10 — Evaluation harness.** Metrics (task success, next-action
      accuracy, belief-state accuracy, goal-inference latency, false-belief
      subset), run matrix, bootstrap confidence intervals, markdown report.
- [ ] **Phase 11 — LLM ToM arm.** Structured-output predictor over a narrated
      belief model vs. a raw-history predictor; scripted client offline, live via
      `ANTHROPIC_API_KEY`.
- [ ] **Phase 12 — Demo & write-up.** `examples/offline_demo.py`, README, final
      results.

## Metrics (what Phase 10 reports)

| Metric | Definition |
| --- | --- |
| Task success | Scenario-specific goal achieved within the step budget |
| Next-action accuracy | Top-1 accuracy predicting the other's next action |
| Action log-loss | Calibration of the predicted action distribution |
| Belief-state accuracy | Fraction of tracked facts where the model's *belief about the other's belief* matches the other's actual belief |
| False-belief subset | All of the above, restricted to steps where the other's belief diverges from the true world |
| Goal-inference latency | Steps until the posterior's argmax is the other's true goal, and stays there |

## Status log

- **2026-08-15** — Phase 0 complete. Repo initialised, venv on Python 3.11,
  package skeleton in place.
- **2026-08-15** — Phase 1 complete. Grid/room/doorway map with precomputed
  visibility, item-location union (floor / container / carried), fact table for
  scoring, and the eight-verb action grammar including `Tell`.
- **2026-08-15** — Phase 2 complete. Observation model (room-scoped sight,
  container opacity, held-item visibility, `Tell` messages) that reports *where
  the agent looked* so negative evidence can falsify a stale belief; full
  transition semantics with quiet failure for impossible actions.
- **2026-08-15** — Phase 3 complete. `WorldBelief`: last-observed-value store
  with provenance, negative evidence recorded as *ruled-out values* (so a
  searcher moves on instead of re-opening the same empty box), testimony, and
  `imagine()` to materialise the believed world for the planner. Sally-Anne now
  runs end to end with nothing about the false belief scripted.
- **2026-08-15** — Phase 4 complete. BFS navigation memoised on the map; a
  goal-conditioned planner over the *believed* world with an expected
  sequential-search heuristic; softmax-rational action distribution that shares
  the cost model with behaviour; `BeliefDrivenActor`. Two cost-model bugs found
  and fixed by the tests: an agent that would not open a box because looking can
  only disappoint (fixed by making the value of looking an expectation over
  finding), and a planner that never recognised goal completion (fixed by
  `believes_satisfied`). A false-belief actor now detours to the wrong box,
  finds it empty, and re-routes — 8 steps against 5 for a true belief, with
  nothing scripted.
- **2026-08-15** — Phase 5 complete. Perspective taking via **common ground**:
  an observation is attributed to the other agent only over
  `visible_from(them) ∩ visible_from(me)`, so the ego never credits knowledge it
  does not hold itself. When the other leaves, common ground empties, the
  modelled belief freezes, and the false-belief attribution appears on its own.
  `TheoryOfMind` tracks knows / wants / falsely-believes, the last of these
  derived rather than stored, and it verifiably matches the other agent's real
  internal belief on the Sally-Anne trace.
- **2026-08-15** — Phase 6 complete. `InversePlanner`: Bayesian posterior over
  (goal × **stance**), where a stance is *whose worldview they are acting on* —
  `tracked` (the belief perspective taking attributed to them) vs `informed`
  ("they know what I know"). Carrying both makes the false-belief conclusion
  empirical rather than merely deductive, and it recovers if the other turns out
  to have been informed after all. Likelihood is the Phase-4 softmax evaluated
  in the hypothesised belief, so behaviour and inference share one cost model.
  Ordered sync → predict → record cycle guarantees the distribution used to
  predict is the one used to score. On the staged trace P(stale) goes 0.50 →
  1.00 as Alice walks to the wrong box, and the MAP explanation lands on
  `fetch ball [tracked]` at 99.7%.
  A third cost-model bug fell out: picking up an irrelevant item scored as free,
  so agents cycled take/drop forever. Hands are now modelled as a resource.
- **2026-08-19** — Phase 7 complete. Four arms behind one `Predictor` protocol:
  `tom`, `no_tom` (the same `InversePlanner` with the `tracked` stance deleted —
  same planner, rationality, goal space and evidence rules), plus `frequency`
  and `uniform` floors that get the same geometry but no mind to attribute.
  Each arm carries its own `TheoryOfMind` so inference cannot leak between them.
  On the staged false-belief trace: log-loss 0.60 (tom) vs 1.05 (no_tom) vs 1.15
  / 1.31 (floors). **Top-1 action accuracy ties at 0.75** — box1 and box2 are
  both west of her, so for most of the walk every hypothesis says "go west" and
  the argmax cannot separate them. Log-loss, goal accuracy and belief accuracy
  are the metrics that bite; top-1 is reported but is blunt for both arms alike.
  The sharpest single finding: the baseline infers the **wrong goal with total
  confidence** (`fetch key`, p=1.0) because a wrong goal is the only explanation
  of anomalous behaviour it can represent — it cannot say "she is misinformed".
- **2026-08-19** — Phase 8 complete. Scenarios are built by *playing a prologue*,
  not by writing beliefs into heads: the partner walks to the box, opens it, and
  the simulator delivers the observation. 6 templates (cooperative/competitive ×
  control/ignorance/false-belief) × 2 layouts × N seeds = 96 episodes at 8 seeds.
  Every episode is asserted to match its condition label. Two things the build
  had to get right: the relocating agent must **shut the lids**, or the partner
  sees the empty box the moment the room comes into view and the false belief
  never drives any behaviour; and the false-belief slice is scoped to the **goal
  item**, since beliefs about where the other agent is standing go stale
  constantly and would otherwise put every episode in the false-belief bucket.
- **2026-08-26** — Phase 9 complete. `EgoAgent` reads the other mind *only*
  through the `Predictor` surface, so both arms run identical policy code and
  differ solely in what `predicted_belief()` / `most_likely_goal()` return.
  Cooperative: commit to the job you are nearest to, and repair a partner's
  belief when you think they lack it. Competitive: go if you know, otherwise
  borrow their lead. Plus `run_episode`, which enforces observe → predict → act →
  record so the distribution used to predict is the one used to score.

  **Headline result.** `coop_division_false_belief`: ToM **8/8**, control
  **0/8** — and in `coop_division_control` the two arms are step-for-step
  identical with **zero** tells from either. The ToM arm is not simply chattier;
  it speaks exactly when it perceives a gap.

  Five bugs found on the way, four of them real:
  1. `predicted_belief()` returned the MAP *hypothesis'* belief, so a merely-tied
     `located:` guess was reported as fact and the ego told people things on the
     strength of a tie-break. Now a posterior **marginal**, gated at 0.5 — with a
     looser 0.3 bar for choosing which way to walk, since being wrong out loud
     costs more than being wrong on your feet.
  2. The ego committed to a job at t=0 off a flat posterior, i.e. by the
     alphabetical order of the item names — half the time to its partner's job.
     Now gated on confidence, and ranked by the ego's own cost-to-go.
  3. The ego re-decided every tick and turned round in the corridor whenever the
     posterior wobbled. Now it commits until the job is done or clashes.
  4. The ToM model started each episode **blank**, discarding everything the two
     agents jointly witnessed in the prologue — so the ego opened by explaining
     something they had both just watched. The prologue now carries the model too.
  5. Competitive prologues left the mover standing on the prize, ending episodes
     in one move. Both racers now return to neutral ground.

  **Dropped:** a "follow the better-informed rival" scenario. Sight is
  room-scoped, so a tracking agent loses the rival at the doorway — exactly when
  their path stops being generic and starts naming a box. Not a tuning failure
  but a property of the world; a scenario no arm can solve is noise, not signal.

  **Stated plainly:** in the competitive races the two arms are identical. Where
  the ego already holds good information, modelling the other mind changes the
  prediction quality but not the outcome. That is a real finding, not a gap.
