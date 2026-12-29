"""Who chooses the next move.

Strategy pattern: `ModelDecider` (the language model) and `RuleDecider` (the hand-written rule) are
interchangeable. Decorator pattern: `ExploringDecider` and `SafeDecider` wrap any decider and change its
answer, so exploration and the ring-edge check are written once and know nothing about the model.
"""

import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import Optional

import brain
import policy

EXPLORE_TIME = 1.0             # s: each choice is kept this long while exploring


@dataclass(frozen=True)
class Decision:
    action: str                             # what the robot does
    choice: str                             # what was asked for, before the safety check
    probabilities: Optional[dict] = None    # the language model's, per action
    explored: bool = False                  # a random action of a training game
    turn: int = 0                           # training games: number of the EXPLORE_TIME turn

    @property
    def overridden(self):
        return self.action != self.choice


class Decider(ABC):
    name = ''

    @abstractmethod
    def decide(self, situation, t):
        """The Decision for a policy.Features at time t."""

    def restart(self):
        """The robot fell and got up: forget choices that were still in force."""


class RuleDecider(Decider):
    name = 'rules'

    def decide(self, situation, t):
        action = policy.rule_policy(situation)
        return Decision(action, action)


class ModelDecider(Decider):
    name = 'language model'

    def __init__(self, model):
        self.model = model

    def decide(self, situation, t):
        action, probabilities = self.model.decide(situation)
        return Decision(action, action, probabilities)


class DeciderDecorator(Decider):
    def __init__(self, inner):
        self.inner = inner
        self.name = inner.name

    def restart(self):
        self.inner.restart()


class ExploringDecider(DeciderDecorator):
    """Training games: once per EXPLORE_TIME, maybe replace the choice by a random action and keep it."""

    def __init__(self, inner, chance, rng):
        super().__init__(inner)
        self.chance, self.rng = chance, rng
        self.kept, self.kept_until, self.turn = None, 0.0, 0

    def decide(self, situation, t):
        decision = self.inner.decide(situation, t)
        if t >= self.kept_until:
            self.kept_until = t + EXPLORE_TIME
            self.turn += 1
            self.kept = self.rng.choice(policy.ACTIONS) if self.rng.random() < self.chance else None
        if self.kept is None:
            return replace(decision, turn=self.turn)
        return replace(decision, action=self.kept, choice=self.kept, explored=True, turn=self.turn)

    def restart(self):
        super().restart()
        self.kept_until = 0.0


class SafeDecider(DeciderDecorator):
    """Code has the last word on the ring edge: never walk forwards onto it, never back off the ring."""

    def decide(self, situation, t):
        decision = self.inner.decide(situation, t)
        return replace(decision, action=self.safe(decision.action, situation))

    @staticmethod
    def safe(action, f):
        at_edge = f.mat == 'edge at feet' or (f.mat == 'edge near' and not f.touching)
        if action in ('attack', 'search', 'patrol') and at_edge:
            return 'retreat' if f.room_behind else 'center'
        if action == 'retreat' and not f.room_behind:
            return 'center'
        return action


def make_decider(settings, robot_name):
    """The decider the settings ask for; the rule stands in when the model is not downloaded."""
    use_model = settings.decider == 'llm' and brain.available()
    decider = ModelDecider(brain.Brain()) if use_model else RuleDecider()
    if settings.explore:
        decider = ExploringDecider(decider, settings.explore, random.Random(settings.seed + robot_name))
    return SafeDecider(decider)
