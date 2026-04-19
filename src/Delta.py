import jax.numpy as np

def compute_Delta(r, a, b, f, ksai, W):
    Delta = [[0.0]*3 for _ in range(3)]

    Delta[0] = (r*(b[0,1]*(f[0]*f[2]-f[3])/f[8] 
                + b[1,1]*(f[0]*f[4]+f[5])/f[8] 
                - b[1,3]*(f[0]*f[6]-f[7])/f[8]))

    Delta[1] = (r*(b[0,1]*(f[1]*f[3]-f[2])/f[8] 
                - b[1,1]*(f[1]*f[5]+f[4])/f[8] 
                - b[1,3]*(f[1]*f[7]-f[6])/f[8]))

    Delta[2] = (r*(a[1,2]+b[0,1*ksai[0]*W[0]] 
                + b[1,1]*ksai[0]*W[1] + b[1,3]*W[2]))

    Delta = np.array(Delta)

    return Delta