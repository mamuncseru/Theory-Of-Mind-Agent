"""Scoring an episode, and aggregating episodes into something readable.

Four things get measured, and they answer different questions:

* **Task success** — did the thing that needed doing get done? The bottom line,
  but a blunt one: it only moves where the prediction actually gates the outcome.
* **Next-action accuracy and log-loss** — could the arm say what the other agent
  would do next? Accuracy is reported because people expect it, but log-loss is
  the metric to read. This world is full of tied shortest paths, and when two
  boxes lie in the same direction every hypothesis says "go west" and the argmax
  cannot separate them. The probability mass can.
* **Belief accuracy** — did the arm correctly represent *what the other agent
  believes* about the item in play? This is the theory-of-mind question proper,
  and it is answerable only because the partner is simulated: the scorer reads
  its real internal belief, which no agent ever sees.
* **Goal inference** — did the arm work out what the other agent wanted, and how
  long did it take to settle on it?

Every one of these is computed **only over steps where the ego could actually see
the other agent**. Scoring a prediction about somebody in another room would be
marking an arm on evidence it never received.

Uncertainty is reported as a bootstrap interval over episodes. Arms are compared
with a *paired* bootstrap, resampling scenarios rather than episodes, because
every arm plays exactly the same scenarios and the pairing removes the variance
that comes from some scenarios simply being harder than others.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from statistics import mean
from typing import Callable, Iterable, Sequence

from ..agents import Goal
from .runner import EpisodeResult, StepRecord

FLOOR = 1e-9


@dataclass
class EpisodeScore:
    scenario: str
    template: str
    mode: str
    condition: str
    arm: str
    seed: int
    success: bool
    steps: int

    seen_steps: int = 0
    accuracy: float | None = None
    log_loss: float | None = None
    belief_accuracy: float | None = None

    false_belief_steps: int = 0
    fb_accuracy: float | None = None
    fb_log_loss: float | None = None
    fb_belief_accuracy: float | None = None

    goal_correct: bool = False
    goal_latency: int | None = None
    told: bool = False


def _accuracy(records: Sequence[StepRecord]) -> float | None:
    scored = [r for r in records if r.prediction and r.actual is not None]
    if not scored:
        return None
    hits = sum(1 for r in scored if max(r.prediction, key=r.prediction.get) == r.actual)
    return hits / len(scored)


def _log_loss(records: Sequence[StepRecord]) -> float | None:
    scored = [r for r in records if r.prediction and r.actual is not None]
    if not scored:
        return None
    return -mean(math.log(max(r.prediction.get(r.actual, FLOOR), FLOOR)) for r in scored)


def _belief_accuracy(records: Sequence[StepRecord]) -> float | None:
    """How often the arm's picture of the other agent's belief was right.

    Steps where the arm holds no opinion count as misses. Declining to model
    somebody is a way of being wrong about them, not a way of abstaining.
    """
    if not records:
        return None
    return sum(1 for r in records if r.modelled_location == r.true_location) / len(records)


def _goal_latency(records: Sequence[StepRecord], truth: Goal) -> int | None:
    """First step from which the inferred goal is right and stays right."""
    seen = [r for r in records if r.seen]
    if not seen:
        return None
    latency = None
    for index in range(len(seen) - 1, -1, -1):
        if seen[index].inferred_goal == truth:
            latency = index
        else:
            break
    return latency


def score_episode(result: EpisodeResult) -> EpisodeScore:
    visible = [r for r in result.records if r.seen]
    wrong = [r for r in visible if r.other_wrong]

    return EpisodeScore(
        scenario=result.scenario,
        template=result.template,
        mode=result.mode,
        condition=result.condition,
        arm=result.arm,
        seed=result.seed,
        success=result.success,
        steps=result.steps,
        seen_steps=len(visible),
        accuracy=_accuracy(visible),
        log_loss=_log_loss(visible),
        belief_accuracy=_belief_accuracy(visible),
        false_belief_steps=len(wrong),
        fb_accuracy=_accuracy(wrong),
        fb_log_loss=_log_loss(wrong),
        fb_belief_accuracy=_belief_accuracy(wrong),
        goal_correct=result.goal_correct,
        goal_latency=_goal_latency(result.records, result.true_goal),
        told=result.told_anything,
    )


def score_all(results: Iterable[EpisodeResult]) -> list[EpisodeScore]:
    return [score_episode(r) for r in results]


# --------------------------------------------------------------------------
# aggregation
# --------------------------------------------------------------------------


@dataclass
class Summary:
    """One arm's performance over some slice of the run matrix."""

    label: str
    episodes: int
    success: float
    steps: float
    accuracy: float | None
    log_loss: float | None
    belief_accuracy: float | None
    goal_accuracy: float
    goal_latency: float | None
    told: float
    intervals: dict[str, tuple[float, float]] = field(default_factory=dict)


def _mean_of(scores: Sequence[EpisodeScore], pick: Callable[[EpisodeScore], float | None]) -> float | None:
    values = [v for v in (pick(s) for s in scores) if v is not None]
    return mean(values) if values else None


def summarise(scores: Sequence[EpisodeScore], label: str, rng: random.Random | None = None) -> Summary:
    rng = rng or random.Random(0)
    summary = Summary(
        label=label,
        episodes=len(scores),
        success=_mean_of(scores, lambda s: float(s.success)) or 0.0,
        steps=_mean_of(scores, lambda s: float(s.steps)) or 0.0,
        accuracy=_mean_of(scores, lambda s: s.accuracy),
        log_loss=_mean_of(scores, lambda s: s.log_loss),
        belief_accuracy=_mean_of(scores, lambda s: s.belief_accuracy),
        goal_accuracy=_mean_of(scores, lambda s: float(s.goal_correct)) or 0.0,
        goal_latency=_mean_of(scores, lambda s: None if s.goal_latency is None else float(s.goal_latency)),
        told=_mean_of(scores, lambda s: float(s.told)) or 0.0,
    )
    for name, pick in (
        ("success", lambda s: float(s.success)),
        ("accuracy", lambda s: s.accuracy),
        ("log_loss", lambda s: s.log_loss),
        ("belief_accuracy", lambda s: s.belief_accuracy),
        ("goal_accuracy", lambda s: float(s.goal_correct)),
    ):
        values = [v for v in (pick(s) for s in scores) if v is not None]
        if values:
            summary.intervals[name] = bootstrap_ci(values, rng=rng)
    return summary


def by_arm(scores: Sequence[EpisodeScore], rng: random.Random | None = None) -> dict[str, Summary]:
    rng = rng or random.Random(0)
    arms = sorted({s.arm for s in scores})
    return {arm: summarise([s for s in scores if s.arm == arm], arm, rng) for arm in arms}


def by_condition(scores: Sequence[EpisodeScore], rng: random.Random | None = None) -> dict[tuple[str, str], Summary]:
    rng = rng or random.Random(0)
    keys = sorted({(s.condition, s.arm) for s in scores})
    return {
        key: summarise([s for s in scores if (s.condition, s.arm) == key], f"{key[0]}/{key[1]}", rng)
        for key in keys
    }


# --------------------------------------------------------------------------
# uncertainty
# --------------------------------------------------------------------------


def bootstrap_ci(
    values: Sequence[float],
    confidence: float = 0.95,
    samples: int = 2000,
    rng: random.Random | None = None,
) -> tuple[float, float]:
    """Percentile bootstrap interval for a mean."""
    if not values:
        return (float("nan"), float("nan"))
    if len(values) == 1:
        return (values[0], values[0])
    rng = rng or random.Random(0)
    n = len(values)
    means = sorted(mean(rng.choice(values) for _ in range(n)) for _ in range(samples))
    lo = means[int((1 - confidence) / 2 * samples)]
    hi = means[min(samples - 1, int((1 + confidence) / 2 * samples))]
    return (lo, hi)


def paired_difference(
    scores: Sequence[EpisodeScore],
    arm: str,
    baseline: str,
    pick: Callable[[EpisodeScore], float | None],
    samples: int = 2000,
    rng: random.Random | None = None,
) -> tuple[float, tuple[float, float]] | None:
    """Mean ``arm - baseline`` on the scenarios both played, with an interval.

    Resamples *scenarios*, not episodes. Every arm plays the identical matrix, so
    pairing strips out the variance that comes from some scenarios simply being
    harder than others and leaves the difference the arms are responsible for.
    """
    rng = rng or random.Random(0)
    left = {s.scenario: pick(s) for s in scores if s.arm == arm}
    right = {s.scenario: pick(s) for s in scores if s.arm == baseline}
    shared = [
        (left[k], right[k])
        for k in sorted(set(left) & set(right))
        if left[k] is not None and right[k] is not None
    ]
    if not shared:
        return None

    deltas = [a - b for a, b in shared]
    observed = mean(deltas)
    if len(deltas) == 1:
        return observed, (observed, observed)
    resampled = sorted(mean(rng.choice(deltas) for _ in deltas) for _ in range(samples))
    lo = resampled[int(0.025 * samples)]
    hi = resampled[min(samples - 1, int(0.975 * samples))]
    return observed, (lo, hi)
