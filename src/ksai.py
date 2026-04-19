import jax.numpy as np

def compute_ksai(a,b):
    ksai = [[0.0]*2 for _ in range(2)]
    ksai[0] = ((a[0,2]*b[3,3]-a[1,2]*b[3,3] 
            + a[2,3]*b[1,3]-a[2,3]*b[0,3])
            / (b[1,1]*b[3,3]-b[1,3]**2 
            - (b[0,0]*b[3,3]-b[0,3]**2)))
    ksai[1] = ((a[2,3]*(b[1,1]-b[0,0])
            - (a[0,2]-a[1,2])*(b[0,3]+b[1,3]))
            / (b[1,1]*b[3,3]-b[1,3]**2 
            - (b[0,0]*b[3,3]-b[0,3]**2)))

    ksai = np.array(ksai)
    return ksai
