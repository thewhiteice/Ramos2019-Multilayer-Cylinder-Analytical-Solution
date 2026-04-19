import jax.numpy as np

def compute_W(rho, c, k, ksai, gk, gnk):
    W = [[0,0]*3  for _ in range(3)]

    W[0] = (1.-(1.-c**(k+1.))/(1.-c**(2.*k))*rho**(k-1.)
             - (1.-c**(k-1.))/(1.-c**(2.*k))*c**(k+1.)*rho**(-k-1.))
    W[1] = (1.-(1.-c**(k+1.))/(1.-c**(2.*k))*rho**(k-1.)
             - (1.-c**(k-1.))/(1.-c**(2.*k))*c**(k+1.)*rho**(-k-1.))
    W[2] = (-ksai[1] + ksai[0]*((1.-c**(k+1.))/(1.-c**(2.*k))*gk*rho**(k-1.) 
             - (1.-c**(k-1.))/(1.-c**(2.*k))*c**(k+1.)*gnk*rho**(-k-1.)))

    W = np.array(W)

    return W