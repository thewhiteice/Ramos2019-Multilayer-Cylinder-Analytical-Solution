import jax.numpy as np

def compute_k_and_g(beta):
    k = np.sqrt((beta[0,0]*beta[3,3]-beta[0,3]**2)
                /(beta[1,1]*beta[3,3]-beta[1,3]**2))
    g1 = (beta[0,3] + beta[1,3])/beta[3,3]
    gk = (beta[0,3] + k*beta[1,3])/beta[3,3]
    gnk = (beta[0,3] - k*beta[1,3])/beta[3,3]
    return k, g1, gk, gnk
