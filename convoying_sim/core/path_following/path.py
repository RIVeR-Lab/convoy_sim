# Made by Mack La Rosa
# Reference path generator for the leader's path following.
import numpy as np


def generatePath(length: float, A: float, lam: float, ds: float, start_y: float) -> np.ndarray:
    """S-curve reference path of `length` m along x: amplitude A (m), wavelength lam (m), point spacing ds (m).
    It starts at `start_y` (m) so it begins at the leader's start line.  Returns (N, 2) waypoints (x, y)"""
    s = np.arange(0, length + ds, ds)  # m, distance along x
    x = s
    y = start_y + A*(1 - np.cos((2*np.pi*s)/lam))

    return np.column_stack([x, y])
