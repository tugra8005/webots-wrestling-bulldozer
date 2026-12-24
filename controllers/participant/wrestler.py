"""The robot's control loop: sense, decide, act, and get up after a fall.

`Wrestler` only coordinates. What it works with is handed to it by participant.py, so every part can be
replaced or tested on its own.
"""

from actions import Walk

START_DELAY = 0.3              # s before the first step
DECIDE_EVERY = 4               # decide every N control steps (the world runs unsynchronised)
FIRST_ACTION = 'attack'        # at the start and after getting up
GETTING_UP = 'get up'


class Wrestler:
    def __init__(self, body, perception, odometry, getup, walker, actions, decider, observers, describe):
        self.body = body
        self.perception, self.odometry = perception, odometry
        self.getup, self.walker, self.actions = getup, walker, actions
        self.decider, self.observers = decider, observers
        self.describe = describe
        self.activity, self.since = FIRST_ACTION, 0.0
        self.walk = Walk()
        self.speed = 0.0          # m/s, current walking speed
        self.last_time = 0.0

    def switch_to(self, activity):
        if activity != self.activity:
            t = self.body.getTime()
            self.observers.activity_changed(t, self.activity, activity, self.odometry)
            self.activity, self.since = activity, t

    def run(self):
        steps = 0
        while self.body.step(self.body.time_step) != -1:
            t = self.body.getTime()
            self.odometry.advance(self.speed, t - self.last_time)
            self.last_time = t
            if t < START_DELAY:
                continue
            if self.getup.fallen():
                self.get_up()
                continue
            if steps % DECIDE_EVERY == 0:
                self.decide(t)
            steps += 1
            self.speed = self.walker.follow(self.walk)

    def get_up(self):
        """Blocks until the robot is back on its feet or gives up for now."""
        self.speed = 0.0
        self.switch_to(GETTING_UP)
        self.getup.run(lambda text: self.observers.message(self.body.getTime(), text))
        self.walker.restart()
        self.decider.restart()
        self.last_time = self.body.getTime()  # the get-up motion is not walking
        self.switch_to(FIRST_ACTION)

    def decide(self, t):
        percept = self.perception.look(t)
        situation = self.describe(percept, self.odometry, self.activity, t - self.since)
        decision = self.decider.decide(situation, t)
        self.observers.decided(percept, situation, decision, self.odometry)
        self.switch_to(decision.action)
        self.walk = self.actions[decision.action].order(percept, self.odometry)
