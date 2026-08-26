"""The ego agent: turning a model of somebody else into something to do.

A prediction is worth nothing until it changes a decision, so this is where the
theory of mind has to earn its place. Two decisions depend on it:

* **What should I do, given what they are about to do?** In a cooperative task
  with more than one thing to fetch, duplicating your partner's work is the same
  as failing — so the ego takes whichever job it thinks the partner is *not*
  doing. Read the partner's goal wrong and both agents converge on one item while
  the other is never collected.
* **Should I say something?** Telling someone a fact is only sensible if you
  believe they do not already know it, which is a theory-of-mind judgement in the
  purest form. An agent that assumes everyone knows what it knows will never
  volunteer anything, and that falls out here rather than being stipulated.

Everything the policy learns about the other mind comes through the
:class:`~tommind.tom.predictors.Predictor` surface — ``predicted_belief()`` and
``most_likely_goal()`` — and never by reaching into a perspective tracker
directly. That is deliberate. It means the ToM arm and the control run *the same
policy code*, and differ only in what those two methods return. Any behavioural
gap is therefore attributable to the model, not to a policy written to flatter
it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..world import (
    Action,
    FactKey,
    ItemLocFact,
    Observation,
    Position,
    Tell,
    Wait,
)
from .belief import WorldBelief
from .planner import Goal, Planner

COOPERATIVE = "cooperative"
COMPETITIVE = "competitive"


@dataclass
class Task:
    """What the ego is on the hook for.

    In a cooperative task every goal in ``goals`` must be achieved by *somebody*;
    in a competitive one the ego is racing for ``goals[0]``.
    """

    goals: list[Goal]
    mode: str = COOPERATIVE

    @property
    def prize(self) -> Goal:
        return self.goals[0]


@dataclass
class Decision:
    """One step of the ego's reasoning, kept so the report can explain a run."""

    time: int
    action: Action
    chose_goal: Goal | None
    partner_goal: Goal | None
    reason: str


class EgoAgent:
    """Perceive, consult the model of the other agent, then act."""

    def __init__(
        self,
        agent_id: str,
        belief: WorldBelief,
        task: Task,
        predictor,
        planner: Planner | None = None,
        talk: bool = True,
    ):
        self.agent_id = agent_id
        self.belief = belief
        self.task = task
        self.predictor = predictor
        self.planner = planner or Planner()
        self.talk = talk
        self.log: list[Decision] = []
        self.told: set[FactKey] = set()
        self._last_obs: Observation | None = None
        #: Once the ego picks a job it sticks to it until the job is done or
        #: becomes impossible. Re-deciding every tick looks harmless but is not:
        #: the inferred partner goal moves around as evidence arrives, and an ego
        #: that follows it step for step turns round in the corridor every time
        #: the posterior wobbles, arriving nowhere.
        self._committed: Goal | None = None

    # -- the loop --------------------------------------------------------

    def observe(self, obs: Observation, last_action: Action | None = None) -> None:
        self.belief.update(obs)
        self._last_obs = obs
        self.predictor.sync(self.belief, obs, ego_action=last_action)

    def predict(self) -> dict[Action, float]:
        return self.predictor.predict()

    #: How much posterior mass the partner's apparent goal needs before the ego
    #: will plan around it.
    CONFIDENCE = 0.6
    #: A weaker bar, for choosing which way to walk. Being wrong about that
    #: costs a few steps and can be revised; being wrong out loud cannot.
    HUNCH = 0.3

    def _confident_partner_goal(self) -> Goal | None:
        """The partner's goal, but only once the evidence actually says so.

        Reading the argmax off a flat posterior is worse than having no opinion:
        the winner is decided by a tie-break, and at the opening tick — before
        anyone has moved — that tie-break would have the ego commit to a job on
        no evidence whatsoever, half the time the very job its partner is about
        to start. Below the threshold the ego treats the partner as unknown and
        simply takes the work it is nearest to.
        """
        posterior = self.predictor.goal_posterior()
        if not posterior:
            return None
        best = max(posterior, key=lambda g: (posterior[g], g.describe()))
        return best if posterior[best] >= self.CONFIDENCE else None

    def act(self, time: int = 0) -> Action:
        partner_goal = self._confident_partner_goal()
        if self.task.mode == COOPERATIVE:
            action, goal, reason = self._cooperate(partner_goal, time)
        else:
            action, goal, reason = self._compete(time)
        self.log.append(
            Decision(time=time, action=action, chose_goal=goal, partner_goal=partner_goal, reason=reason)
        )
        return action

    # -- cooperative -----------------------------------------------------

    def _cooperate(self, partner_goal: Goal | None, time: int):
        mine = self._complement(partner_goal)
        theirs = self._their_job(mine)

        correction = self._worth_saying(theirs)
        if correction is not None:
            self.told.add(correction.fact)
            return correction, mine, "repairing a belief I think they lack"

        return self.planner.next_action(self.belief, self.agent_id, mine), mine, "taking the other job"

    def _complement(self, partner_goal: Goal | None) -> Goal:
        """Take the job the partner is not doing.

        With no opinion about the partner, fall back to the first outstanding
        goal — which is what makes a *wrong* opinion worse than none: it sends
        the ego confidently to the item already being collected.
        """
        outstanding = [g for g in self.task.goals if not self._done(g)]
        if not outstanding:
            return self._committed or self.task.goals[0]
        if self._committed in outstanding:
            # Stick with the plan unless the partner has turned out to be doing
            # this very job, in which case there is no sense in both of us.
            clash = partner_goal is not None and self._committed.item == partner_goal.item
            alternatives = [g for g in outstanding if g.item != self._committed.item]
            if not (clash and alternatives):
                return self._committed

        free = [g for g in outstanding if partner_goal is None or g.item != partner_goal.item]
        pool = free or outstanding

        # Among the jobs still going begging, take the one this agent is best
        # placed for. Ranking by cost rather than by list order matters more than
        # it looks: at the opening tick the goal posterior is still flat, so an
        # ego that just took the first entry would be choosing its job by the
        # alphabetical order of the item names.
        state = self.belief.imagine()

        def cost(goal: Goal) -> float:
            return self.planner.cost_to_go(
                state, self.agent_id, goal, self.belief.ruled_out.get(ItemLocFact(goal.item), ())
            )

        self._committed = min(pool, key=lambda g: (cost(g), g.describe()))
        return self._committed

    def _their_job(self, mine: Goal) -> Goal | None:
        """The job the ego is leaving to the partner.

        Derived from the ego's own choice rather than from the goal posterior, so
        that *what* to talk about stays fixed even while the estimate of what the
        partner wants is still settling. Whether to say anything at all is still
        entirely a theory-of-mind judgement — see :meth:`_worth_saying`.
        """
        others = [g for g in self.task.goals if g.item != mine.item and not self._done(g)]
        return others[0] if others else None

    def _done(self, goal: Goal) -> bool:
        return self.planner.believes_satisfied(self.belief.imagine(), goal, self.agent_id)

    def _worth_saying(self, their_job: Goal | None) -> Tell | None:
        """Say something only if they are within earshot and I think they are wrong.

        The gap is measured against ``predicted_belief()``, so an arm that models
        the partner as a copy of itself finds no gap and stays silent — not
        because it was told to, but because it genuinely has nothing to add.
        """
        if not self.talk or their_job is None or self._last_obs is None:
            return None
        theirs = self.predictor.predicted_belief()
        if theirs is None:
            return None

        key = ItemLocFact(their_job.item)
        if key in self.told:
            return None
        mine = self.belief.get(key)
        if mine is None or theirs.get(key) == mine:
            return None
        if not self._in_earshot():
            return None
        return Tell(self._other_id(), key, mine)

    # -- competitive -----------------------------------------------------

    def _compete(self, time: int):
        prize = self.task.prize
        if self.belief.knows(ItemLocFact(prize.item)):
            return self.planner.next_action(self.belief, self.agent_id, prize), prize, "I know where it is"

        borrowed = self._borrow_their_lead(prize)
        if borrowed is not None:
            return (
                self.planner.next_action(borrowed, self.agent_id, prize),
                prize,
                "following what I think they know",
            )
        return self.planner.next_action(self.belief, self.agent_id, prize), prize, "searching blind"

    def _borrow_their_lead(self, prize: Goal) -> WorldBelief | None:
        """Act on the other agent's information when I have none of my own.

        If the model says they think the prize is in box2, the ego can go
        straight there. An arm that models them as knowing exactly what the ego
        knows has nothing to borrow — its picture of their mind is its own
        ignorance — and is left searching box by box.
        """
        lead, confidence = None, 0.0
        hunch = getattr(self.predictor, "believed_location", None)
        if hunch is not None:
            lead, confidence = hunch(prize.item)
        if lead is None or confidence < self.HUNCH:
            theirs = self.predictor.predicted_belief()
            lead = theirs.get(ItemLocFact(prize.item)) if theirs is not None else None
        if lead is None:
            return None
        borrowed = self.belief.copy()
        borrowed.believe(ItemLocFact(prize.item), lead, self.belief.last_update, source="inferred")
        return borrowed

    # -- helpers ---------------------------------------------------------

    def _other_id(self) -> str:
        return getattr(self.predictor, "other_id", None) or getattr(
            getattr(self.predictor, "tom", None), "other_id", ""
        )

    def _in_earshot(self) -> bool:
        from ..world import AgentPosFact

        if self._last_obs is None:
            return False
        return isinstance(self._last_obs.facts.get(AgentPosFact(self._other_id())), Position)

    def describe(self) -> str:
        if not self.log:
            return f"{self.agent_id}: no decisions yet"
        last = self.log[-1]
        partner = last.partner_goal.describe() if last.partner_goal else "unknown"
        return (
            f"{self.agent_id} t={last.time}: {last.action.describe()} "
            f"({last.reason}; partner appears to want {partner})"
        )
