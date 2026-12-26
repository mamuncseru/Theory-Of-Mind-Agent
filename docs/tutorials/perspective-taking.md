# Tutorial 02 · Perspective taking and common ground

`TheoryOfMind` (`tommind/tom/model.py`) is the forward half of the agent's
model of another mind. It maintains a `WorldBelief` on the partner's behalf by
passing each observation through `attributed_observation`
(`tommind/tom/perspective.py`), which only credits facts inside **common
ground**:

$$
\text{common\_ground} = \text{visible\_from}(p_{\text{other}}) \cap \text{visible\_from}(p_{\text{ego}})
$$

When the partner steps into another room, common ground empties and the
modelled belief freezes. Anything the ego learns or changes after that updates
`ego_belief` without updating `tom.model`.

---

## Step 1: Inspect the attributed belief after a prologue

In `coop_division_false_belief`, both agents start by watching `ball` go into
`box1` (room A). The partner then walks to room C while `ego` moves `ball` into
`box5` (room B) and shuts both lids, before both return to the depot `(7,2)` in
room B. Because `_Stage` advances `TheoryOfMind` throughout the prologue, the
joint history is preserved in `setup.ego_tom_prior`.

```python
from tommind.eval.scenarios import build
from tommind.tom import TheoryOfMind

setup = build("coop_division_false_belief", seed=0)
tom = TheoryOfMind(
    setup.ego_id,
    setup.other_id,
    setup.env.state.grid,
    setup.container_positions,
    shared_prior=setup.ego_tom_prior,
)
ego_obs = setup.env.observe(setup.ego_id)
tom.update(setup.ego_belief, ego_obs)

print(tom.describe(setup.ego_belief))
print("knowledge gaps:", [k.describe() for k in tom.knowledge_gaps(setup.ego_belief)])
```

Output:

```text
ego's model of other:
  knows: 8 facts
    location of ball: in box1
    location of spanner: in box3
    open-state of box1: closed
    open-state of box2: closed
    open-state of box3: closed
    open-state of box5: closed
    position of ego: (7,2)
    position of other: (7,2)
  falsely believes:
    location of ball: thinks in box1, actually in box5
knowledge gaps: ['location of ball']
```

---

## What to notice

1. **False belief is derived, not stored.** `tom.attributed_false_beliefs(ego_belief)`
   compares `tom.model` against `ego_belief` on demand and returns
   `{ItemLocFact('ball'): (InContainer('box1'), InContainer('box5'))}`. It
   never reads ground truth from `env.state`.
2. **No false alarms on shared facts.** Both agents can see the closed boxes in
   room B and each other's positions at `(7,2)`, so those facts agree. Only
   `location of ball` appears in `knowledge_gaps(ego_belief)`.
3. **Why `shared_prior` matters.** If `TheoryOfMind` started blank at `t=0`,
   the ego would forget that both agents had watched the prologue together and
   would treat every known fact as a knowledge gap — even in the `control`
   condition. Carrying `ego_tom_prior` out of the prologue ensures the ego
   only sees a gap when their observation histories actually diverged.
