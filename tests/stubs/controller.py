"""A stand-in for Webots' `controller` module, so the robot code runs in tests without a simulator."""

import math

import numpy as np


class Sensor:
    def __init__(self, robot, name):
        self.robot, self.name = robot, name
        self.target = 0.0

    def enable(self, time_step):
        pass

    def getValue(self):
        return self.robot.values.get(self.name, 2.55 if 'Sonar' in self.name else self.target)

    def getValues(self):
        return self.robot.values.get(self.name, [0.0, 0.0, 0.0])

    # motors
    def setPosition(self, angle):
        assert math.isfinite(angle), f'{self.name}: {angle}'
        self.target = angle
        self.robot.commands += 1

    def getPositionSensor(self):
        return self

    def getMinPosition(self):
        return -2.1

    def getMaxPosition(self):
        return 2.2

    # cameras
    def getWidth(self):
        return 160

    def getHeight(self):
        return 120

    def getImage(self):
        return self.robot.images[self.name].tobytes()

    getImageArray = getImage


class Robot:
    end = 5.0   # s of simulated time before step() returns -1

    def __init__(self):
        self.time = 0.0
        self.devices, self.commands = {}, 0
        self.values = {'accelerometer': [0.0, 0.0, -9.81]}
        self.images = {name: np.zeros((120, 160, 4), np.uint8) for name in ('CameraTop', 'CameraBottom')}
        self.script = None   # called with the robot at every step, to change what it senses

    def getBasicTimeStep(self):
        return 10.0

    def getName(self):
        return 'participant'

    def getTime(self):
        return self.time

    def getDevice(self, name):
        return self.devices.setdefault(name, Sensor(self, name))

    def step(self, time_step):
        self.time += time_step / 1000
        if self.script:
            self.script(self)
        return -1 if self.time >= self.end else 0
