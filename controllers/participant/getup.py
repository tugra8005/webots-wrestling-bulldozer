"""Detect a fall and get back up.

Replaces utils.fall_detection.FallDetection for this robot. Differences:
  - the get-up motions are keyframes in getup_motions.json, tuned on repeated falls in simulation
    (scripts/tune_getup.py) starting from the template's GetUpFront and GetUpBack;
  - the motion is cut short and started again as soon as it has clearly failed;
  - a fall on the side rolls the robot onto its back or front with the shoulder instead of
    waiting forever in a SIDE_FALL state;
  - it ends in the stance the gait starts from, with the body at rest, so that walking starts from a stable stand.
"""

import json
from pathlib import Path

from utils.accelerometer import Accelerometer

FALL_ACC = 7.0      # m/s^2 on the x or y axis: gravity is no longer along the body
SIDE_ROLL = 1.2     # rad on the shoulder roll to push the body off its side
MAX_ATTEMPTS = 4
MOTIONS = Path(__file__).resolve().parent / 'getup_motions.json'
ARMS = 0.0          # rad, shoulder pitch: arms straight ahead, the counterweight the gait needs (see walk.py)
SETTLE_TIME = 0.6   # s at most waiting for the body to come to rest after standing up
SETTLE_GYRO = 0.35  # rad/s, slower than this counts as at rest

LEG = ['HipYawPitch', 'HipRoll', 'HipPitch', 'KneePitch', 'AnklePitch', 'AnkleRoll']
ARM = ['ShoulderPitch', 'ShoulderRoll', 'ElbowRoll', 'ElbowYaw']
JOINTS = [side + joint for side in 'LR' for joint in LEG + ARM]
STAND = {'HipYawPitch': 0.0, 'HipRoll': 0.0, 'HipPitch': -0.524, 'KneePitch': 1.047, 'AnklePitch': -0.524,
         'AnkleRoll': 0.0}


def load_motions(path=MOTIONS):
    """{'front': [frame, ...], 'back': [...]}; a frame is {'move': s, 'hold': s, 'pose': {joint: rad}}."""
    return json.loads(Path(path).read_text())


class GetUp:
    def __init__(self, robot, time_step, motions=None, arms=ARMS, settle=SETTLE_TIME):
        self.robot = robot
        self.time_step = time_step
        self.accelerometer = Accelerometer(robot, time_step, history_steps=5)
        self.gyro = robot.getDevice('gyro')
        self.gyro.enable(time_step)
        self.motors = {name: robot.getDevice(name) for name in JOINTS}
        self.sensors = {name: motor.getPositionSensor() for name, motor in self.motors.items()}
        for sensor in self.sensors.values():
            sensor.enable(time_step)
        self.limits = {name: (m.getMinPosition(), m.getMaxPosition()) for name, m in self.motors.items()}
        self.motions = motions or load_motions()
        self.arms = arms
        self.targets = {}     # last commanded joint angles of the running motion
        self.settle = settle

    def orientation(self):
        """'front', 'back', 'left', 'right' (side the robot lies on) or None if upright."""
        acc_x, acc_y, _ = self.accelerometer.get_new_average()
        if acc_x < -FALL_ACC:
            return 'front'
        if acc_x > FALL_ACC:
            return 'back'
        if acc_y < -FALL_ACC:
            return 'right'
        if acc_y > FALL_ACC:
            return 'left'
        return None

    def fallen(self):
        return self.orientation() is not None

    def step(self):
        if self.robot.step(self.time_step) == -1:
            return False
        self.accelerometer.update_average()
        return True

    def wait(self, seconds):
        end = self.robot.getTime() + seconds
        while self.robot.getTime() < end:
            if not self.step():
                return False
        return True

    def set_joint(self, name, angle):
        low, high = self.limits[name]
        self.motors[name].setPosition(max(low, min(high, angle)))

    def move(self, pose, seconds, hold=0.0):
        """Move the joints in `pose` linearly to their targets within `seconds`, then hold."""
        # from the last targets, not from where the joints are: a joint that carries weight lags behind its
        # target, and starting from its position would let go of the push
        start = {name: self.targets.get(name, self.sensors[name].getValue()) for name in pose}
        begin = self.robot.getTime()
        while True:
            part = 1.0 if seconds <= 0 else min(1.0, (self.robot.getTime() - begin + self.time_step / 1000) / seconds)
            for name, target in pose.items():
                self.targets[name] = start[name] + (target - start[name]) * part
                self.set_joint(name, self.targets[name])
            if not self.step():
                return False
            if part >= 1.0:
                return self.wait(hold)

    def stand_pose(self):
        pose = {side + joint: angle for side in 'LR' for joint, angle in STAND.items()}
        for side, sign in (('L', 1), ('R', -1)):
            pose.update({side + 'ShoulderPitch': self.arms, side + 'ShoulderRoll': sign * 0.15,
                         side + 'ElbowRoll': sign * -0.05, side + 'ElbowYaw': 0.0})
        return pose

    def settled(self):
        """Wait until the body is at rest, SETTLE_TIME at most."""
        end = self.robot.getTime() + self.settle
        quiet = 0
        while self.robot.getTime() < end and quiet < 10:
            if not self.step():
                return False
            quiet = quiet + 1 if max(abs(v) for v in self.gyro.getValues()) < SETTLE_GYRO else 0
        return True

    def play(self, side):
        self.targets = {}
        for frame in self.motions[side]:
            if not self.move(frame['pose'], frame['move'], frame['hold']):
                return False
        return self.move(self.stand_pose(), 0.2) and self.settled()

    def roll(self, side):
        """Lying on a side: push with the arm underneath to roll onto the back or front."""
        self.set_joint('RShoulderRoll' if side == 'right' else 'LShoulderRoll', -SIDE_ROLL if side == 'right' else SIDE_ROLL)
        return self.wait(0.8)

    def run(self, log=None):
        """Block until the robot stands again. Returns the number of attempts used."""
        attempts = 0
        while attempts < MAX_ATTEMPTS:
            side = self.orientation()
            if side is None:
                break
            attempts += 1
            if log:
                log(f'fallen on {side}, attempt {attempts}')
            if side in ('left', 'right'):
                if not self.roll(side):
                    return attempts
                continue
            if not self.play(side):
                return attempts
        return attempts
