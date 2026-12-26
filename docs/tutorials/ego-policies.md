# Tutorial 04 · Turning beliefs into action

A belief model only earns its keep when it changes what the ego does.
`EgoAgent` (`tommind/agents/ego.py`) reads the partner's mind **only** through
the `Predictor` interface (`predicted_belief()`, `goal_posterior()`,
`believed_location()`). Both `tom` and `no_tom` run the exact same policy
code.

In `coop_division_false_belief`, there are two items to deliver to the shared
depot `(7,2)` within a tight 13-step budget:

- The ego's item is in `box3`, two steps away.
- The partner's item is in `box5`, also nearby — **but** the partner falsely
  believes it is still in `box1` at the far west end of room A.

Neither agent can do both jobs within 13 steps. The ego can save the episode
only by spending its first turn on `Tell`, which is only sensible if it
believes the partner does not already know where their item is.

---

## Step 1: Compare `tom` and `no_tom` on false-belief vs control

```python
from tommind.eval.scenarios import build
from tommind.eval.runner import run_episode

for tpl in ("coop_division_false_belief", "coop_division_control"):
    for arm in ("tom", "no_tom"):
        res = [run_episode(build(tpl, seed=s), arm) for s in range(8)]
        succ = sum(r.success for r in res)
        tells = sum(r.told_anything for r in res)
        avg_steps = sum(r.steps for r in res) / len(res)
        print(f"{tpl:28s} {arm:6s}  success={succ}/8  told={tells}/8  mean_steps={avg_steps:.1f}")
```

Output:

```text
coop_division_false_belief   tom     success=8/8  told=8/8  mean_steps=11.0
coop_division_false_belief   no_tom  success=0/8  told=0/8  mean_steps=13.0
coop_division_control        tom     success=8/8  told=0/8  mean_steps=9.0
coop_division_control        no_tom  success=8/8  told=0/8  mean_steps=9.0
```

---

## Step 2: Why both rows matter

- **False-belief row (`8/8` vs `0/8`):** On turn 0, `tom` sees that
  `predicted_belief().get(ItemLocFact(theirs))` is `InContainer("box1")` while
  `ego.belief` says `InContainer("box5")`, and the partner is in earshot at
  `(7,2)`. `_worth_saying` returns `Tell("other", ItemLocFact(theirs), InContainer("box5"))`.
  The partner updates its belief via testimony, walks straight to `box5`, and
  both items reach the depot in 11.0 steps. `no_tom` projects its own belief
  onto the partner, sees zero gap, says nothing, and watches the partner walk
  all the way to `box1` and run out of time at step 13.
- **Control row (`8/8` vs `8/8`, `0/8` tells):** When the partner is already
  informed, `tom`'s `predicted_belief()` agrees with `ego.belief`. Both arms
  stay silent and finish in exactly 9.0 steps. This is the check that `tom` is
  winning by modelling another mind rather than by talking unconditionally.
