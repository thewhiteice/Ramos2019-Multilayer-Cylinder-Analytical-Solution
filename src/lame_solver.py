def compute_sigma_lame(r, p_in, p_out, r_in, r_out):
    '''
    本函数给出厚壁均匀圆管(闭口状态)在受内外压力下的lame应力分布解析解
    解遵循 A ± B/r**2 的简洁形式
    '''

    p1 = p_in
    p2 = p_out
    r1 = r_in
    r2 = r_out

    A = (r1**2*p1-r2**2*p2) / (r2**2-r1**2)
    B = (r1**2*r2**2*(p1-p2)) / (r2**2-r1**2)

    s_r = A - B/(r**2)
    s_t = A + B/(r**2)
    s_z = A

    return s_r, s_t, s_z