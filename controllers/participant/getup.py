"""Detect a fall and get back up.

Replaces utils.fall_detection.FallDetection for this robot. Differences:
  - waits for the Stand motion to finish before handing the legs back to the gait
    (FallDetection returns as soon as Stand starts, and the gait then fights it);
  - a fall on the side rolls the robot onto its back or front with the shoulder instead of
    waiting forever in a SIDE_FALL state;
  - retries a get-up that did not work, up to a limit.
"""

from utils.accelerometer import Accelerometer
from utils.motion_library import MotionLibrary

FALL_ACC = 7.0      # m/s^2 on the x or y axis: gravity is no longer along the body
SIDE_ROLL = 1.2     # rad on the shoulder roll to push the body off its side
MAX_ATTEMPTS = 4


class GetUp:
    def __init__(self, robot, time_step):
        self.robot = robot
        self.time_step = time_step
        self.accelerometer = Accelerometer(robot, time_step, history_steps=5)
        self.library = MotionLibrary()
        self.shoulder_roll = {'L': robot.getDevice('LShoulderRoll'), 'R': robot.getDevice('RShoulderRoll')}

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

    def wait(self, seconds):
        end = self.robot.getTime() + seconds
        while self.robot.getTime() < end:
            if self.robot.step(self.time_step) == -1:
                return False
            self.accelerometer.update_average()
        return True

    def play(self, name):
        motion = self.library.get(name)
        motion.setTime(0)
        motion.play()
        while not motion.isOver():
            if self.robot.step(self.time_step) == -1:
                return False
            self.accelerometer.update_average()
        return True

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
                # lying on a side: push with the arm underneath to roll onto the back
                if side == 'right':
                    self.shoulder_roll['R'].setPosition(-SIDE_ROLL)
                else:
                    self.shoulder_roll['L'].setPosition(SIDE_ROLL)
                if not self.wait(0.8):
                    return attempts
                continue
            if not self.play('GetUpFront' if side == 'front' else 'GetUpBack'):
                return attempts
            if not self.play('Stand'):
                return attempts
        return attempts
