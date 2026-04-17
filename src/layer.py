import jax.numpy as np

class Layer:
    def __init__(self, r_in, r_out, alpha, material):
        self.r_in = r_in
        self.r_out = r_out
        self.alpha = alpha
        self.material = material