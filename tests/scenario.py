"""A scripted 30 s fight on the stub robot: the opponent moves, falls and disappears, the edge comes and goes,
and our robot falls on every side. Used to check that a refactoring does not change what the robot does."""

import random

import numpy as np

BLUE, MAT, STRIPE = (255, 85, 0, 255), (120, 150, 170, 255), (13, 51, 242, 255)   # BGRA
SECONDS = 30.0


class ScriptedFight:
    """Set as `robot.script`: changes what the robot senses every 0.2 s and records its joint targets."""

    def __init__(self, seed=3):
        self.rng = random.Random(seed)
        self.next_change = 0.0
        self.falling_until = 0.0
        self.trace = []

    def __call__(self, robot):
        if robot.time >= self.next_change:
            self.next_change += 0.2
            self.change(robot)
        self.trace.append({name: round(device.target, 6) for name, device in robot.devices.items() if device.target})

    def change(self, robot):
        rng = self.rng
        for camera in ('CameraTop', 'CameraBottom'):
            image = np.full((120, 160, 4), MAT, np.uint8)
            if rng.random() < 0.65:
                x, y, w, h = rng.randrange(0, 120), rng.randrange(0, 100), rng.randrange(5, 40), rng.randrange(5, 60)
                image[y:y + h, x:x + w] = BLUE
            if camera == 'CameraBottom' and rng.random() < 0.35:
                image[:rng.randrange(40, 119)] = STRIPE
            robot.images[camera] = image
        robot.values['gyro'] = [rng.gauss(0, 0.3) for _ in range(3)]
        robot.values['Sonar/Left'] = rng.choice([0.3, 1.0, 2.55])
        for foot in ('LFsr', 'RFsr'):
            robot.values[foot] = [0.0, 0.0, rng.uniform(0, 60)]
        if robot.time > self.falling_until + 2.0 and rng.random() < 0.08:
            self.falling_until = robot.time + rng.uniform(0.5, 4.0)
            self.lying = rng.choice([[9.8, 0, 0], [-9.8, 0, 0], [0, 9.8, 0], [0, -9.8, 0]])
        robot.values['accelerometer'] = self.lying if robot.time < self.falling_until else [0.0, 0.0, -9.81]
