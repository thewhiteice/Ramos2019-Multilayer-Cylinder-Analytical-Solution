import jax.numpy as np

def compute_f(c, k, gk, gnk, rho):
    f = [[0.0]*9 for _ in range(9)]
    
    f[0] = c**(k+1.)
    f[1] = c**(k-1.)
    f[2] = rho**(k-1.)
    f[3] = c**(k+1.)*rho**(-k-1.)
    f[4] = k*rho**(k-1.)
    f[5] = k*c**(k+1.)*rho**(-k-1.)
    f[6] = gk*rho**(k-1.)
    f[7] = gnk*c**(k+1.)*rho**(-k-1.)
    f[8] = 1-c**(2.*k)

    f = np.array(f)
    return f
