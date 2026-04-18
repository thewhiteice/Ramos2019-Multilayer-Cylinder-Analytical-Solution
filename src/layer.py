import jax.numpy as np

from src.compliance import compute_compliance
from src.beta import compute_beta

class Layer:
    def __init__(self, r_in, r_out, alpha, material):
        self.r_in = r_in
        self.r_out = r_out
        self.alpha = alpha
        self.material = material
        self.compliance = compute_compliance(alpha, material)
        self.beta = compute_beta(self.compliance)