# Authoring a scenario

Scenarios live in `tommind/eval/scenarios.py`. The central rule is **never
write a belief directly into an agent's head** — every belief at `t=0` must
result from actions played through `_Stage`.

## Using `_Stage` to play a prologue

`_Stage` wraps a real `Environment`, a `WorldBelief` per agent, and a
`TheoryOfMind` for `"ego"` modelling `"other"`. Every helper executes real
actions and delivers real observations:

- `stage.goto(agent, pos)` — walks `agent` along the shortest path to `pos`,
  updating every agent's belief and `stage.tom` on every step.
- `stage.show(agent, container)` — walks `agent` to `container` and opens it.
- `stage.relocate(agent, item, source, target, tidy=True)` — moves `item` from
  `source` to `target`. Keep `tidy=True` so both lids are closed afterwards:
  leaving `source` open lets the partner see it is empty the moment they enter
  the room, erasing the false belief before it drives any detour.
- Always return agents to neutral starting cells at the end of the prologue so
  the mover does not begin the episode standing on top of the goal box.

## Returning a `Setup`

Your template function takes `(rng, seed, layout_name)` and returns a `Setup`:

- Set `condition` to `"control"`, `"ignorance"`, or `"false_belief"`.
- Pass `ego_tom_prior=stage.tom.model` so the ego retains the joint history
  witnessed during the prologue.
- Set `task_goals` to `[their_goal, my_goal]` for a division-of-labour task, or
  omit it to default to `[ego_goal]`.
- Register the template in `TEMPLATES`. If the geometry is pinned to a specific
  layout (as in `coop_division_*`), also add it to `TEMPLATE_LAYOUTS`.

## Verifying the condition label

`tests/test_scenarios.py` automatically tests every template in `TEMPLATES`:

- `false_belief` templates must satisfy `setup.other_has_false_belief() == True`
  on the goal item.
- `control` templates must have `other_belief` agreeing with ground truth on
  the goal item.
- `ignorance` templates must have `other_belief.get(ItemLocFact(goal.item)) is None`.

Run `.venv/bin/python -m pytest tests/test_scenarios.py` after adding a template
to confirm the prologue actually produced the intended epistemic state.
