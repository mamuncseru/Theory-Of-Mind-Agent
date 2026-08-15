"""tommind — a theory-of-mind agent that models what another agent knows,
wants, and falsely believes, and acts on that model.

The package is layered:

* :mod:`tommind.world`   — a partially observable gridworld with opaque containers
* :mod:`tommind.agents`  — belief states, planners, and belief-driven actors
* :mod:`tommind.tom`     — the theory-of-mind model and the baselines it is measured against
* :mod:`tommind.eval`    — scenarios, metrics, and the experiment harness
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
