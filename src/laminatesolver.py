import jax.numpy as np

from src.assemble_k_f import assemble_K_f

class LaminateSolver:
    def __init__(self, layers, p0, pn, Pz):
        self.layers = layers
        self.p0 = p0
        self.pn = pn
        self.Pz = Pz
        
    def assemble_system(self):
        K, f = assemble_K_f(self.layers, self.p0, self.pn, self.Pz)
        return K, f