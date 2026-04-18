import numpy as np
import jax.random as jr

from src.beta import compute_beta

key = jr.PRNGKey(0)
a = jr.uniform(key,(6,6))

beta = compute_beta(a)
beta_calc = np.zeros_like(beta) 
flag = 0

rows, cols = a.shape   
for i in range(rows):
    for j in range(cols):
        beta_calc[i,j] = a[i,j] - a[i,2]*a[j,2]/a[2,2]
        error = beta_calc[i,j] - beta[i,j]
        if error > 1e-10:
            flag = 1
            print(f"出现错误！\n")

if flag == 0:
    print(f"验证成功!\n")