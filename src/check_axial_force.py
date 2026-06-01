import jax.numpy as np

def check_axial_force(layers, p, C, load):
    p0 = load["internal_pressure"]
    pn = load["external_pressure"]  
    pz = load["axial_force"]

    r0 = layers[0].r_in
    rn = layers[-1].r_out

    lam1 = np.array([layer.lam[0] for layer in layers])   # lambda1
    lam2 = np.array([layer.lam[1] for layer in layers])   # lambda2
    lam3 = np.array([layer.lam[2] for layer in layers])   # lambda3

    p_prev = p[:-1]     # p0, p1, ..., pn-1
    p_curr = p[1:]      # p1, p2, ..., pn

    lhs = np.sum(lam1*p_prev + lam2*p_curr + lam3*C)
    rhs = np.pi*(r0**2*p0-rn**2*pn)+pz

    return lhs, rhs