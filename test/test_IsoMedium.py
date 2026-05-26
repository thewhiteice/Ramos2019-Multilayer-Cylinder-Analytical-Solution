import jax.numpy as np
import time

from src.config_loader import enrich_config, read_config
from src.geometry import find_layer_index
from src.layer import Layer
from src.laminatesolver import LaminateSolver
from src.lame_solver import compute_sigma_lame

def main():
    # ===========================================
    # 1. 加载材料参数
    # ===========================================

    config = enrich_config(read_config("homo_medium.yaml"))

    r_in = config["Structure"]["inner_diameter"] /2.
    r_out = config["Structure"]["outer_diameter"] /2.
    num = config["Structure"]["layers_number"]
    r_seq = np.linspace(r_in, r_out, num+1)

    if config["Structure"]["layers_direction"] == "inner_to_outer":
        alpha = config["Structure"]["layers_angle"]
    else:
        alpha = config["Structure"]["layers_angle"][::-1]
    
    material = config["Material"]

    # ===========================================
    # 2. 开始求解
    # ===========================================

    start_time = time.time()

    layers = []
    for i in range(len(r_seq)-1):
        layers.append(Layer(r_seq[i], r_seq[i+1], alpha[i], material))

    load = config["Loads"]
    p0 = load["internal_pressure"]
    pn = load["external_pressure"]  
    Solver = LaminateSolver(layers, p0, pn, load["axial_force"])
    p, C = Solver.solve()
    p = np.concatenate([np.array([p0]), p, np.array([pn])])

    end_time = time.time()
    print(f"Time cost: {end_time - start_time:.4f} s")
    print(f"p= {[f'{x:.4f}' for x in p]}\nC= {C}")

    # ===========================================
    # 3. Ramos 解析解输出
    # ===========================================

    s_rr_seq, s_tt_seq, s_tz_seq, s_zz_seq, s_VM_seq = [], [], [], [], []
    print(f"r= {r_seq}")
    idx_seq = [find_layer_index(r, r_seq) for r in r_seq]
    print(f"idx= {idx_seq}")

    for r in r_seq:
        idx = find_layer_index(r, r_seq)
        if not (layers[idx].r_in <= r <= layers[idx].r_out):
            raise ValueError("idx not match r")
        s_rr, s_tt, s_tz, s_zz, s_VM = layers[idx].compute_sigma_at_r(r, p[idx], p[idx+1], C)
        s_rr_seq.append(s_rr)
        s_tt_seq.append(s_tt)
        s_tz_seq.append(s_tz)
        s_zz_seq.append(s_zz)
        s_VM_seq.append(s_VM)

    print(f"="*50)
    print(f"Ramos解析解:")
    print(f"s_rr= {[f'{x:.4f}' for x in s_rr_seq]}\n"
      f"s_tt= {[f'{x:.4f}' for x in s_tt_seq]}\n"
      f"s_tz= {[f'{x:.4f}' for x in s_tz_seq]}\n"
      f"s_zz= {[f'{x:.4f}' for x in s_zz_seq]}\n"
      f"s_VM= {[f'{x:.4f}' for x in s_VM_seq]}")
    

    # ===========================================
    # 4. Lame 解析解输出
    # ===========================================

    s_r_lame, s_t_lame, s_z_lame = [], [], []

    for r in r_seq:
        idx = find_layer_index(r, r_seq)
        if not (layers[idx].r_in <= r <= layers[idx].r_out):
            raise ValueError("idx not match r")
        
        s_r, s_t, s_z = compute_sigma_lame(r,p0, pn, r_in, r_out)
        s_r_lame.append(s_r)
        s_t_lame.append(s_t)
        s_z_lame.append(s_z) 

    print(f"="*50)
    print(f"Lame解析解:")
    print(f"s_r= {[f'{x:.4f}' for x in s_r_lame]}\n"
      f"s_t= {[f'{x:.4f}' for x in s_t_lame]}\n"
      f"s_z= {[f'{x:.4f}' for x in s_z_lame]}")


if __name__ == "__main__":
    main()