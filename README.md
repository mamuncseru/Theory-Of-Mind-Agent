# theory_of_mind_agent

An agent that maintains an explicit belief model of **another** agent — what it
knows, what it wants, and what it *falsely* believes — updates that model from
observed actions, and uses it to decide what to do.

The claim under test: an explicit theory-of-mind model earns its keep. We measure
task success and belief-prediction accuracy against an otherwise identical agent
that has no ToM model and simply assumes the other agent knows what it knows.

> Status: **under construction.** See [ROADMAP.md](ROADMAP.md) for the phase plan
> and the design commitments that keep the result from being circular.

## Why false beliefs are the interesting case

If two agents always observe the same world, modelling the other is cheap: assume
they think what you think. That baseline is hard to beat — until information is
asymmetric. When Alice steps out of the room and Bob moves the ball, Alice will
walk to where the ball *was*. An agent that predicts her by projecting its own
knowledge predicts the wrong room; an agent that tracks *what Alice could have
seen* predicts the right one, and can then help her (say so) or exploit her (get
there first).

This repo builds that situation as a simulator, makes the false belief emerge
from the observation model rather than from a script, and scores both agents on
it.

## Layout

```
tommind/
  world/    partially observable gridworld: rooms, opaque containers, actions
  agents/   belief states, goal-conditioned planner, belief-driven actors
  tom/      the theory-of-mind model and the baselines it is measured against
  eval/     scenarios, metrics, experiment harness
tests/      offline test suite
examples/   runnable demos that need no API key
```

## Setup

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest
```

Everything runs offline. `ANTHROPIC_API_KEY` is optional and only enables the
additional LLM-based ToM arm (Phase 11).
