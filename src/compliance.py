import jax.numpy as np

def compute_compliance(alpha, mat):
    alpha = np.deg2rad(alpha)
    c, s = np.cos(alpha), np.sin(alpha)
    c2,s2,cs = c**2,s**2,c*s
    c4,s4,c2s2 = c**4,s**4,c2*s2

    a = [[0.0]*6 for _ in range(6)]  # 此时a是python list，避免jax数组不可变   
    a[0][0] = 1./mat['E33']                                              # a11
    a[0][1] = -(mat['nu13']/mat['E11'])*s2 - (mat['nu23']/mat['E22'])*c2 # a12
    a[0][2] = -(mat['nu13']/mat['E11'])*c2 - (mat['nu23']/mat['E22'])*s2 # a13
    a[0][3] = 2*cs*(-mat['nu13']/mat['E11'] + mat['nu23']/mat['E22'])    # a14
    a[1][1] = (s4/mat['E11'] + c2s2*(2*(-mat['nu12']/mat['E11'])
             + 1./mat['G12']) + c4/mat['E22'])                           # a22
    a[1][2] = (c2s2*(1./mat['E11']+1./mat['E22'] 
             - 1./mat['G12']) - mat['nu12']/mat['E11']*(s4+c4))          # a23
    a[1][3] = (c2*cs*(-2.*mat['nu12']/mat['E11'] - 2./mat['E22'] + 1./mat['G12'])
             - s2*cs*(-2.*mat['nu12']/mat['E11'] - 2./mat['E11'] + 1./mat['G12']))  # a24
    a[2][2] = (c4/mat['E11'] + c2s2*(2*(-mat['nu12']/mat['E11'])
             + 1./mat['G12']) + s4/mat['E22'])                           # a33
    a[2][3] = (c2*cs*(2./mat['E11'] + 2.*mat['nu12']/mat['E11'] - 1./mat['G12'])
             + s2*cs*(-2.*mat['nu12']/mat['E11'] - 2./mat['E22'] + 1./mat['G12']))  # a34
    a[3][3] = (4*c2s2*(1./mat['E11']+2.*mat['nu12']/mat['E11']
             + 1./mat['E22']) + (1./mat['G12'])*(c2-s2)**2)              # a44
    a[4][4] = s2/mat['G23'] + c2/mat['G13']                              # a55
    a[4][5] = cs*(1./mat['G13'] - 1./mat['G23'])                         # a56
    a[5][5] = c2/mat['G23'] + s2/mat['G13']                              # a66

    a = np.array(a)
    a = a + a.T - np.diag(np.diag(a))

    return a