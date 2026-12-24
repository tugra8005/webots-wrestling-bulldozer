"""Where the robot is on the ring, by dead reckoning: heading from the gyro, distance from the walking speed."""

import math

import numpy as np

RING_HALF = 0.95               # m, half the side of the ring (mat 0.96, stripe to 1.0)
START = (-0.88, 0.0)           # m, in a frame where the robot starts facing +x, towards the opponent


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


class Odometry:
    def __init__(self):
        self.x, self.y = START
        self.yaw = 0.0
        self.attitude = np.array([1.0, 0.0, 0.0, 0.0])  # body orientation as a quaternion [w, x, y, z]

    def turn(self, rates, seconds):
        """Follow the body's turning (gyro, rad/s). Called at every step, also while falling and getting up."""
        a, b, c = 0.5 * seconds * np.nan_to_num(np.array(rates))
        w, x, y, z = self.attitude
        q = np.array([w - x * a - y * b - z * c, x + w * a + y * c - z * b,
                      y + w * b + z * a - x * c, z + w * c + x * b - y * a])
        w, x, y, z = self.attitude = q / np.linalg.norm(q)
        self.yaw = float(math.atan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z)))

    def advance(self, speed, seconds):
        """Walk `seconds` at `speed` (m/s, negative is backwards) along the heading."""
        # the ring is 2 m x 2 m: clamp the estimate so drift cannot run away
        self.x = max(-RING_HALF, min(RING_HALF, self.x + speed * math.cos(self.yaw) * seconds))
        self.y = max(-RING_HALF, min(RING_HALF, self.y + speed * math.sin(self.yaw) * seconds))

    def off_ring(self, ahead):
        """True if the point `ahead` metres in front of us (negative: behind) is off the ring."""
        return (abs(self.x + ahead * math.cos(self.yaw)) > RING_HALF
                or abs(self.y + ahead * math.sin(self.yaw)) > RING_HALF)

    def bearing_to(self, x, y):
        return wrap(math.atan2(y - self.y, x - self.x) - self.yaw)

    def distance_to(self, x, y):
        return math.hypot(x - self.x, y - self.y)

    def __str__(self):
        return f'({self.x:+.2f},{self.y:+.2f},{math.degrees(self.yaw):+.0f})'
