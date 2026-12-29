"""Camera processing for the wrestler: find the opponent and the edge of the ring."""

import cv2
import numpy as np

# HSV hue ranges (OpenCV hue is 0-179) for the coloured plastic of each robot.
# Blue wrestler: customColor (0, 0.33, 1). Red wrestler: Nao V6 red (0.88, 0.01, 0.14).
HUE_RANGES = {
    'blue': [(100, 130)],
    'red': [(165, 179), (0, 4)],
}
MIN_SATURATION = 110
MIN_VALUE = 50
DOWN_ROW, DOWN_AREA = 0.6, 0.03   # upper camera: a small blob that starts below this row is a fallen robot
# fraction of the image. The opponent covers 0.015 or more from across the ring, and about 0.005 when only a
# part of it shows. The concert hall behind the ring has specks of the same colours, up to 0.004.
MIN_BLOB_AREA = 0.0045


class Sighting:
    """Where the opponent is in one camera image."""

    def __init__(self, x, top, bottom, area):
        self.x = x            # horizontal position, -1 (left edge) .. 1 (right edge)
        self.top = top        # highest row of the blob, 0 (top) .. 1 (bottom of the image)
        self.bottom = bottom  # lowest row of the blob, 0 (top) .. 1 (bottom of the image)
        self.area = area      # blob area as a fraction of the image


def colour_mask(img, colour):
    hsv = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in HUE_RANGES[colour]:
        mask |= cv2.inRange(hsv, (lo, MIN_SATURATION, MIN_VALUE), (hi, 255, 255))
    return mask


def find_opponent(img, colour, ignore_bottom_rows=0):
    """Return a Sighting of the opponent's coloured parts, or None."""
    mask = colour_mask(img, colour)
    if ignore_bottom_rows:
        mask[-ignore_bottom_rows:, :] = 0  # our own arms show in the lower corners
    # merge the separate coloured parts (head, shoulders, shins) into one blob
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 15)))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return None
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, area = (int(v) for v in stats[best])
    height, width = mask.shape
    if area < MIN_BLOB_AREA * width * height:
        return None
    centre = (x + w / 2) * 2 / width - 1
    return Sighting(centre, y / height, (y + h) / height, area / (width * height))


def looks_down(top_view, bottom_view):
    """True if the opponent lies on the floor, False if it stands, None if it is not in view.

    A standing robot shows in the upper camera, at any distance. A fallen one shows only in the lower
    camera, or small and low in the upper one. In test games this was right for 94 % of the sightings of
    a fallen opponent and 94 % of those of a standing one.
    """
    if top_view is not None:
        return top_view.top > DOWN_ROW and top_view.area < DOWN_AREA
    return None if bottom_view is None else True


def outside_mask(img):
    """Pixels that belong to what lies past the mat: the orange edge stripe and the parquet floor.

    Measured in simulation (OpenCV HSV): mat H 20 S 65, stripe H 4-8 S 190, parquet H 11-17
    S 115-130. Robots (white, grey, blue, crimson H ~174) are not matched, so an opponent
    standing in front does not look like the edge.
    """
    hsv = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (0, 95, 40), (25, 255, 255))


def edge_rows(img):
    """How far the mat reaches ahead, seen by the bottom camera.

    Returns the fraction of the image height (from the bottom) before the centre columns
    show the edge stripe or the floor outside. 1.0 means no edge in view; about 0.2 means
    the edge is roughly 0.4 m ahead.
    """
    mask = outside_mask(img)
    height, width = mask.shape
    centre = mask[:, width // 4: 3 * width // 4]
    row_is_outside = (centre > 0).mean(axis=1) > 0.35
    run = 0
    for outside in row_is_outside[::-1]:  # from the bottom row upwards
        if outside:
            break
        run += 1
    return run / height
