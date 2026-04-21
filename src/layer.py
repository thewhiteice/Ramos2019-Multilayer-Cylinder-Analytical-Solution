import jax.numpy as np

from src.compliance import compute_compliance
from src.beta import compute_beta
from src.f import compute_f
from src.k_and_g import compute_k_and_g
from src.ksai import compute_ksai
from src.kappa import compute_kappa
from src.Delta import compute_Delta
from src.W import compute_W
from src.lam import compute_lam

class Layer:
    def __init__(self, r_in, r_out, alpha, material):
        self.r_in = r_in
        self.r_out = r_out
        self.alpha = alpha
        self.material = material
        self.compliance = compute_compliance(alpha, material)
        self.beta = compute_beta(self.compliance)
        self.c = r_in/r_out
        self.k, self.g1, self.gk, self.gnk = compute_k_and_g(self.beta)
        self.f_interface = compute_f(self.c, self.k, self.gk, 
                                    self.gnk, self.c)
        self.ksai = compute_ksai(self.compliance, self.beta)
        self.kappa = compute_kappa(r_in, r_out, self.k, self.f_interface)
        self.W_interface = compute_W(self.c, self.c, self.k, 
                                    self.ksai, self.gk, self.gnk)
        self.Delta = compute_Delta(r_in, self.compliance, self.beta, 
                                self.f_interface, self.ksai, self.W_interface)
        self.lam = compute_lam(r_in, r_out, self.compliance, self.k, 
                                self.kappa, self.f_interface, self.ksai, 
                                self.gk, self.gnk)