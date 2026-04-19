import jax.numpy as np

def compute_kappa(r_in, r_out, k, f):
    kappa = [[0.0]*8 for _ in range(8)]

    kappa[0] = k**2 - 1.
    kappa[1] = k - 1.
    kappa[2] = k + 1.
    kappa[3] = (r_in/r_out)**k*r_in
    kappa[4] = (r_in/r_out)**(2.*k)*r_out
    kappa[5] = (r_in/r_out)**(-1.*k)*r_in
    kappa[6] = (1.-f[0]) / f[8]
    kappa[7] = (1.-f[1]) / f[8]

    kappa = np.array(kappa)

    return kappa