import numpy as np
from numpy.linalg import norm


class Orbit:
    def __init__(self, r0, v0, mu) -> None:
        self.energy = norm(v0) ** 2 / 2 - mu / norm(r0)
        self.r0 = r0
        self.v0 = v0
        self.mu = mu
        h0 = np.cross(r0, v0)
        self.e = np.cross(v0, h0) / mu - r0 / (norm(r0))
        self.pe = norm(h0) ** 2 / (mu * (1 + norm(self.e)))
        self.normal_plane = norm(h0)
        if self.energy > 0:
            self.ap = np.inf
            self.a = np.inf
            self.period = np.inf
        else:
            self.ap = norm(h0) ** 2 / (mu * (1 - norm(self.e)))
            self.a = norm(h0) ** 2 / (mu * (1 - norm(self.e) ** 2))
            self.period = 2 * np.pi * np.sqrt(self.a**3 / mu)

    def r(self, theta):
        return self.a * (1 - norm(self.e) ** 2) / (1 + norm(self.e) * np.cos(theta))

    def r_parabolic(self, theta):
        return np.cross(self.r0, self.v0) * (1 + np.cos(theta)) ** -1
