import jax.numpy as np

def compute_beta(a):
    beta = a - np.outer(a[:,2], a[:,2]) / a[2,2]
    return beta