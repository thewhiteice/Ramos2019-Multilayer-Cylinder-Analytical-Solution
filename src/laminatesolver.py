import jax.numpy as np

class LaminateSolver:
    def __init__(self, layers, p0, pn, Pz):
        self.layers = layers
        self.p0 = p0
        self.pn = pn
        self.Pz = Pz
        