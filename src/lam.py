import jax.numpy as np

def compute_lam(r_in, r_out, a, k, ka, f, ks, gk, gnk):
    lam = [[0.0]*3 for _ in range(3)]

    # λ₁ 第一行
    lam[0] = (-2 * np.pi / a[2][2]) * (r_out * f[0] / (f[1] * ka[0])) * (
        a[0][2] * (2*k*r_out - ka[1]*ka[3] - ka[2]*ka[5])
        + k * a[1][2] * (-2*r_out - ka[1]*ka[3] + ka[2]*ka[5])
        + a[2][3] * (-gk*ka[1]*r_out + gk*ka[1]*ka[3] - gnk*ka[2]*r_out + gnk*ka[2]*ka[5])
    )

    # λ₂ 第二行
    lam[1] = (-2 * np.pi / a[2][2]) * (r_out / (f[1] * ka[0])) * (
        a[0][2] * (-ka[1]*r_out + 2*k*ka[3] - ka[2]*ka[4])
        + k * a[1][2] * (-ka[1]*r_out - 2*ka[3] + ka[2]*ka[4])
        + a[2][3] * (gk*ka[1]*r_out - gk*ka[1]*ka[3] + gnk*ka[2]*ka[4] - gnk*ka[2]*ka[3])
    )

    # λ₃ 第三行
    lam[2] = (2 * np.pi / a[2][2]) * (
        (a[2][2] - a[0][2]*ks[0] - a[1][2]*ks[0] + a[2][3]*ks[1]) * (r_out**2 - r_in**2) / 2
        + (ks[0] * r_out / ka[0]) * (
            a[0][2] * (ka[6]*ka[1]*r_out - ka[6]*ka[1]*ka[3] 
                    - ka[7]*f[0]*ka[2]*r_out + ka[7]*f[0]*ka[2]*ka[5])
            + a[1][2] * k * (ka[6]*ka[1]*r_out - ka[6]*ka[1]*ka[3] 
                            + ka[7]*ka[2]*f[0]*r_out - ka[7]*ka[2]*f[0]*ka[5])
            - a[2][3] * (ka[6]*gk*ka[1]*r_out - ka[6]*gk*ka[1]*ka[3] 
                        - ka[7]*f[0]*gnk*ka[2]*r_out + ka[7]*f[0]*gnk*ka[2]*ka[5])
        )
    )

    lam = np.array(lam)
    return lam