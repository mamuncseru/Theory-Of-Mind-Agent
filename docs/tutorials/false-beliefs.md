# Tutorial 01 · Emergent false beliefs

In `tommind`, no scenario ever sets `other.false_belief = True`. Instead, every
scenario plays a prologue in the real `Environment`: the partner walks to a
box, opens it, leaves the room, and the ego relocates the item and shuts the
lids. The partner's `WorldBelief` goes stale because no observation of the move
ever reached it.

In this tutorial you will build one false-belief scenario, inspect both agents'
beliefs, and step a `BeliefDrivenActor` so you can watch it walk to the empty
box, rule it out via negative evidence, and re-route to the true box.

---

## Step 1: Build the scenario and inspect the beliefs

```python
from tommind.eval.scenarios import build
from tommind.agents import BeliefDrivenActor
from tommind.world import ItemLocFact, world_facts, describe_value

setup = build("coop_false_belief", seed=0, layout_name="two_room")
print(setup.describe())

key = ItemLocFact(setup.other_goal.item)
print("true location :", describe_value(world_facts(setup.env.state)[key]))
print("ego believes  :", describe_value(setup.ego_belief.get(key)))
print("other believes:", describe_value(setup.other_belief.get(key)))
print("other has false belief:", setup.other_has_false_belief())
```

Output:

```text
coop_false_belief_0 [cooperative/false_belief] ego wants fetch gem to (7,3), other wants fetch gem to (7,3)
true location : in box1
ego believes  : in box1
other believes: in box2
other has false belief: True
```

The partner watched `gem` inside `box2` during the prologue, left room A for
room B, and never saw `ego` move `gem` to `box1` and close both lids.

---

## Step 2: Watch the partner act on its stale belief

Now wrap `setup.other_belief` in a `BeliefDrivenActor` and step the environment
for 12 ticks:

```python
actor = BeliefDrivenActor(setup.other_id, setup.other_belief.copy(), setup.other_goal)
env = setup.env.copy()

for t in range(12):
    obs = env.observe(setup.other_id)
    change = actor.observe(obs)
    act = actor.act(t)
    note = ""
    if change.eliminated:
        note = f"  <-- ruled out {[describe_value(v) for vs in change.eliminated.values() for v in vs]}"
    print(f"t={t:2d}  pos={env.state.agents[setup.other_id].pos}  act={act.describe()}{note}")
    env.step({setup.other_id: act})
    if actor.believes_done():
        break
```

Output:

```text
t= 0  pos=(6,2)  act=move west
t= 1  pos=(5,2)  act=move west
t= 2  pos=(4,2)  act=move south
t= 3  pos=(4,3)  act=move west
t= 4  pos=(3,3)  act=open box2
t= 5  pos=(3,3)  act=move north  <-- ruled out ['in box2']
t= 6  pos=(3,2)  act=move north
t= 7  pos=(3,1)  act=move west
t= 8  pos=(2,1)  act=move west
t= 9  pos=(1,1)  act=open box1
t=10  pos=(1,1)  act=take gem
t=11  pos=(1,1)  act=move east
```

Look at what happened between `t=4` and `t=5`:

1. From `t=0` to `t=4`, `other` walks straight to `box2` at `(3,3)` and opens
   it, fully expecting `gem` to be inside.
2. On the next observation (`t=5`), `box2` is in `obs.open_containers` while
   `ItemLocFact("gem")` is absent from `obs.facts`. `WorldBelief._falsified_by`
   fires and records `InContainer("box2")` in `ruled_out`.
3. With `gem` now absent from `belief.imagine()` and `box2` ruled out, the
   planner's sequential-search heuristic routes `other` to the next nearest
   unchecked container (`box1` at `(1,1)`), where it opens the lid (`t=9`) and
   takes `gem` (`t=10`).

Nothing about this detour was scripted — it is the same `Planner` running on a
stale `WorldBelief`.
