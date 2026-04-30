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

    def compute_sigma_at_r(self, r, p_l, p_r, C):
        """
        计算在半径r处的应力分布
        返回参数顺序: s_rr, s_tt, s_tz, s_zz, s_VM 
        """
        q = r/self.r_out
        f = compute_f(self.c, self.k, self.gk, self.gnk, q)
        W = compute_W(q, self.c, self.k, self.ksai, self.gk, self.gnk)

        s_rr = (((p_l*f[0]-p_r)/f[8])*f[2] + ((p_r*f[1]-p_l)/f[8])*f[3] 
                    + C*self.ksai[0]*W[0])
        s_tt = (((p_l*f[0]-p_r)/f[8])*f[4] - ((p_r*f[1]-p_l)/f[8])*f[5] 
                    + C*self.ksai[0]*W[1])
        s_tz = (-((p_l*f[0]-p_r)/f[8])*f[6] - ((p_r*f[1]-p_l)/f[8])*f[7] 
                    + C*W[2])
        s_zz = (C - (self.compliance[0,2]*s_rr + self.compliance[1,2]*s_tt 
                    + self.compliance[2,3]*s_tz)/self.compliance[2,2]) 

        s_VM = np.sqrt(s_rr**2 + s_tt**2 + s_zz**2 - s_rr*s_tt - s_tt*s_zz 
                        - s_zz*s_rr + 3*s_tz**2)

        return s_rr, s_tt, s_tz, s_zz, s_VM