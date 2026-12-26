# Tutorial 03 · Inverse planning over goals and stances

Perspective taking tells the ego what the partner *could* have seen.
`InversePlanner` (`tommind/tom/inverse.py`) checks that deduction against what
the partner actually *does*: it maintains a Bayesian posterior over
`(goal, stance)` pairs using the Phase-4 planner's softmax distribution as the
likelihood.

In this tutorial you will run `ToMPredictor` and `NoToMPredictor` side by side
on the same false-belief detour from Tutorial 01, and watch what happens when
the control cannot represent a stale belief.

---

## Step 1: Run both predictors on the same witnessed trace

```python
from tommind.eval.scenarios import build
from tommind.agents import BeliefDrivenActor
from tommind.tom import TheoryOfMind, build_predictors

setup = build("coop_false_belief", seed=0, layout_name="two_room")
grid = setup.env.state.grid
boxes = setup.container_positions

arms = build_predictors(
    setup.ego_id,
    setup.other_id,
    lambda: TheoryOfMind(
        setup.ego_id, setup.other_id, grid, boxes, shared_prior=setup.ego_tom_prior
    ),
    setup.goal_space,
    containers=list(boxes),
)

other = BeliefDrivenActor(setup.other_id, setup.other_belief.copy(), setup.other_goal)
env = setup.env.copy()
ego_belief = setup.ego_belief.copy()

for t in range(8):
    ego_obs = env.observe(setup.ego_id)
    ego_belief.update(ego_obs)
    other.observe(env.observe(setup.other_id))
    seen = ego_obs.sees_agent(setup.other_id)

    for arm in (arms["tom"], arms["no_tom"]):
        arm.sync(ego_belief, ego_obs)
        arm.predict()

    other_act = other.act(t)
    env.step({setup.other_id: other_act})

    for arm in (arms["tom"], arms["no_tom"]):
        arm.record(other_act, seen)

    if seen:
        tom_g = arms["tom"].most_likely_goal().describe()
        notom_g = arms["no_tom"].most_likely_goal().describe()
        p_tracked = arms["tom"].stance_posterior().get("tracked", 0.0)
        print(f"t={t}  seen={other_act.describe():12s}  tom={tom_g} (P[tracked]={p_tracked:.2f})  no_tom={notom_g}")

print("\nFinal ToM posterior:")
print(arms["tom"].describe())
print("\nFinal NoToM posterior:")
print(arms["no_tom"].describe())
```

---

## Step 2: Read the real output

```text
t=1  seen=move west     tom=fetch gem to (7,3) (P[tracked]=0.22)  no_tom=fetch gem to (7,3)
t=2  seen=move south    tom=fetch coin to (7,3) (P[tracked]=0.37)  no_tom=fetch coin to (7,3)
t=3  seen=move west     tom=fetch coin to (7,3) (P[tracked]=0.37)  no_tom=fetch coin to (7,3)
t=4  seen=open box2     tom=fetch coin to (7,3) (P[tracked]=0.38)  no_tom=fetch coin to (7,3)
t=5  seen=move north    tom=fetch gem to (7,3) (P[tracked]=0.76)  no_tom=fetch coin to (7,3)
t=6  seen=move north    tom=fetch gem to (7,3) (P[tracked]=0.95)  no_tom=fetch coin to (7,3)
t=7  seen=move west     tom=fetch gem to (7,3) (P[tracked]=0.97)  no_tom=fetch coin to (7,3)

Final ToM posterior:
posterior over explanations of other (7 actions seen):
  95.7%  fetch gem to (7,3) [tracked]
   1.6%  fetch coin to (7,3) [informed]
   1.6%  fetch coin to (7,3) [tracked]
   0.3%  fetch coin to (7,3) [located:box1]
   0.3%  fetch gem to (7,3) [informed]
   0.3%  fetch gem to (7,3) [located:box1]
   0.0%  fetch coin to (7,3) [located:box2]
   0.0%  fetch gem to (7,3) [located:box2]
   0.0%  fetch coin to (7,3) [located:box3]
   0.0%  fetch gem to (7,3) [located:box3]

Final NoToM posterior:
posterior over explanations of other (7 actions seen):
  82.9%  fetch coin to (7,3) [informed]
  17.1%  fetch gem to (7,3) [informed]
```

---

## Why `no_tom` invents the wrong goal

Look at the two final posteriors after 7 witnessed actions:

- **`ToMPredictor`** sees `other` walk south-west to `box2`, open it, find it
  empty, and head north-west toward `box1`. That exact sequence is high
  likelihood under `fetch gem to (7,3) [tracked]`, so `P[tracked]` climbs from
  `0.22` to `0.97` and the true explanation lands at **95.7%**.
- **`NoToMPredictor`** only has the `[informed]` stance. Under `[informed]`,
  anyone who wants `gem` knows it is in `box1` and would never walk south to
  `box2`. Because it cannot say *"she is misinformed"*, the only explanation it
  can represent is *"she must not want `gem` — she must want `coin`"*
  (**82.9%** posterior mass on the wrong goal).

Also notice `t=0` is absent from the trace: at `t=0`, `other` is still in room
B (`(6,2)`) while `ego` is in room A (`(2,2)`). Because `seen` is `False`,
`record()` skips `t=0` so neither arm is ever fed unwitnessed evidence.
