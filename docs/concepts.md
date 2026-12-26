# Concepts

This page explains the five ideas that make `tommind` tick: how partial
observability produces false beliefs, how common ground models another mind
without omniscience, how inverse planning separates stale beliefs from wrong
goals, how the ego policy turns beliefs into action, and how the ablation stays
on one axis.

---

## 1. World, visibility, and negative evidence

A `GridMap` is a set of named rooms joined by doorway cells (`+`). Standing in
a room gives sight of every cell in that room; standing in a doorway gives
sight of every room adjacent to that doorway. Containers (`Container`) are
opaque: their contents appear in an `Observation` only when the container is in
a visible cell **and** `is_open` is `True`.

Every `Observation` carries two things:

- `facts` — positive evidence (`ItemLocFact`, `ContainerOpenFact`,
  `AgentPosFact`).
- `visible_cells` and `open_containers` — where the agent *looked*.

`WorldBelief` is a **last-observed-value store**. Nothing decays on its own.
When an agent looks at a cell or an open container and an item it previously
believed to be there is missing from `obs.facts`, `WorldBelief._falsified_by`
moves that value into `ruled_out`. Recording negative evidence as ruled-out
values (rather than simply deleting the fact) ensures a searching agent moves
on to the next unchecked box instead of re-opening the same empty box forever.

When `WorldBelief.imagine()` materialises a `WorldState` for the planner,
unknown items are simply absent. That is the exact difference between
**ignorance** (item absent → planner sweeps remaining boxes nearest-first) and
**false belief** (item present in the wrong box → planner walks straight there,
opens it, rules it out, and only then searches).

---

## 2. Softmax-rational planning (one cost model for behaviour and inference)

`Planner` (`tommind/agents/planner.py`) computes `cost_to_go` over a believed
`WorldState` using exact memoised BFS distances on `GridMap`. When the goal
item's location is unknown, `_search_cost` evaluates the expected length of a
nearest-first sweep of all non-ruled-out containers under a uniform prior, and
`_outcomes` splits `Open(box)` into a "found it" branch ($p = 1/k$) and a
"missed, rule it out" branch ($p = 1 - 1/k$) so looking has positive value of
information.

From `action_values` ($V(a) = -(1 + \mathbb{E}[\text{cost-to-go}])$), the
planner exposes two methods:

- `next_action(belief, agent_id, goal)` — greedy argmax (deterministic
  tie-break), used by `BeliefDrivenActor` and `EgoAgent`.
- `action_distribution(belief, agent_id, goal)` — Boltzmann softmax:

$$
P(a \mid b, g) = \frac{\exp(\beta \, V(a; b, g))}{\sum_{a'} \exp(\beta \, V(a'; b, g))}
$$

with default inverse temperature $\beta = 1.5$. Using the same cost model for
both behaviour and the inverse-planning likelihood means the inference is
fitting the actual agent rather than a straw model.

---

## 3. Perspective taking via common ground

The forward half of `TheoryOfMind` (`tommind/tom/perspective.py` and
`tommind/tom/model.py`) maintains a `WorldBelief` on the other agent's behalf.
The ego is **not omniscient**, so it only credits the other agent with
observations inside **common ground**:

$$
\text{common\_ground}(s_{\text{ego}}, p_{\text{other}}) = \text{visible\_from}(p_{\text{other}}) \cap \text{visible\_from}(p_{\text{ego}})
$$

- Inside common ground, the ego attributes positive facts, open-container
  negative evidence, and `Tell` messages it sent.
- Outside common ground — for example, when the other agent walks into another
  room — `attributed_observation` returns empty visibility and the modelled
  belief **freezes**.

`TheoryOfMind` tracks the folk-psychological triple:

- **Knows:** `self.model` (a `WorldBelief` owned by `other_id`).
- **Wants:** `self.goal_posterior` (populated by `InversePlanner`).
- **Falsely believes:** *derived, never stored.* `attributed_false_beliefs(ego_belief)`
  returns every key where both `ego_belief` and `self.model` hold a value and
  they disagree.

---

## 4. Inverse planning over goals and stances

Perspective taking is deductive ("what could they have seen?").
`InversePlanner` (`tommind/tom/inverse.py`) adds the inductive direction:
given the actions the ego actually witnessed, which explanation fits?

Each `Hypothesis(goal, stance)` pairs a candidate `Goal` with a **stance**
(whose worldview the other agent is acting on):

| Stance | Worldview used in $P(a \mid b, g)$ | Role |
| --- | --- | --- |
| `tracked` | `tom.model` (from common-ground perspective taking) | Explains behaviour driven by stale beliefs |
| `informed` | `ego_belief` projected onto `other_id` | Explains behaviour if the other knows what the ego knows |
| `located:<box>` | `tom.model` with the goal item placed in `<box>` | Lets the ego infer belief *content* from a trajectory |

On every witnessed step (`seen=True`), log-posterior weights update by
$\log \max(P(a_{\text{actual}} \mid b_h, g_h), 10^{-6})$. Unwitnessed steps are
never folded into the posterior.

Downstream readouts use posterior **marginals** rather than the single MAP
hypothesis:

- `believed_location(item)` sums posterior mass over where each hypothesis
  places `item`.
- `predicted_belief()` starts from `tracked` and overrides a goal item's
  location only when the marginal confidence exceeds `0.5`.

---

## 5. Single-axis ablation and ego policy

The comparison between `tom` and `no_tom` is kept on one axis by construction:

1. **`NoToMPredictor` is `InversePlanner` with `stances=(INFORMED,)`** — same
   planner, same $\beta$, same goal space, same visibility gating. It still
   infers goals by inverse planning; the only thing it cannot represent is a
   worldview different from its own.
2. **`EgoAgent` reads only the `Predictor` surface** (`predicted_belief()`,
   `goal_posterior()`, `believed_location()`). Both arms run identical policy
   code:
   - **Cooperative:** commit to the lowest-cost outstanding job (never on a
     flat posterior; `CONFIDENCE = 0.6`), stick to it unless it clashes with
     the partner, and issue `Tell(other, key, mine)` only if the partner is in
     earshot and `predicted_belief().get(key) != mine`.
   - **Competitive:** if the ego knows where the prize is, go straight there;
     otherwise borrow a lead from `believed_location()` if confidence $\ge 0.3$.

Because `NoToMPredictor.predicted_belief()` returns the ego's own projected
belief, `_worth_saying` naturally sees zero gap and stays silent — not because
talking was disabled, but because a mind that assumes everyone shares its
knowledge sees nothing worth saying.
