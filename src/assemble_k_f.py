import jax.numpy as np

def assemble_K_f(layers, p0, pn, Pz):
    """
    Assemble the K matrix and f vector for the multilayer cylinder problem.
    """
    n = len(layers)
    K = [[0.0]*n for _ in range(n)]
    f = [0.0]*n

    for m in range(n):
        if 1 <= m <= n-2:
            K[m][m-1] = layers[m].Delta[0]
            K[m][m] = layers[m].Delta[1] - layers[m+1].Delta[0]
            K[m][m+1] = -layers[m+1].Delta[1]
            K[m][n-1] = layers[m].Delta[2] - layers[m+1].Delta[2]
        elif m == 0:
            K[m][m] = layers[m].Delta[1] - layers[m+1].Delta[0]
            K[m][m+1] = -layers[m+1].Delta[1]
            K[m][n-1] = layers[m].Delta[2] - layers[m+1].Delta[2]
        else:
            lam1 = np.array([layer.lam[0] for layer in layers])
            lam2 = np.array([layer.lam[1] for layer in layers])
            lam3 = np.array([layer.lam[2] for layer in layers])
            K[n-1][0:n-1] = lam1[1:n] + lam2[0:n-1] 
            K[n-1][n-1] = np.sum(lam3)

    f[0] = -layers[0].Delta[0]*p0
    f[n-2] = layers[n-1].Delta[1]*pn
    f[n-1] = (np.pi*(p0*layers[0].r_in**2-pn*layers[n-1].r_out**2) + Pz 
             - layers[0].lam[0]*p0 - layers[n-1].lam[1]*pn)

    K = np.array(K)
    f = np.array(f)

    return K, f