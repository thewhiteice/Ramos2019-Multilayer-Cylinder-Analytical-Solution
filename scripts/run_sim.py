import jax.numpy as np
import time

from src.config_loader import enrich_config, read_config
from src.geometry import find_layer_index
from src.layer import Layer
from src.laminatesolver import LaminateSolver

def main():
    config = enrich_config(read_config("default.yaml"))

    r_in = config["Structure"]["inner_diameter"] /2.
    r_out = config["Structure"]["outer_diameter"] /2.
    num = config["Structure"]["layers_number"]
    r_seq = np.linspace(r_in, r_out, num+1)

    if config["Structure"]["layers_direction"] == "inner_to_outer":
        alpha = config["Structure"]["layers_angle"]
    else:
        alpha = config["Structure"]["layers_angle"][::-1]
    
    material = config["Material"]

    start_time = time.time()

    layers = []
    for i in range(len(r_seq)-1):
        layers.append(Layer(r_seq[i], r_seq[i+1], alpha[i], material))

    load = config["Loads"]  
    Solver = LaminateSolver(layers, load["internal_pressure"], load["external_pressure"], load["axial_force"])
    p, C = Solver.solve()

    end_time = time.time()
    print(f"Time cost: {end_time - start_time:.4f} s")
    print(f"p= {p}\nC= {C}")

    s_rr_seq, s_tt_seq, s_tz_seq, s_zz_seq, s_VM_seq = [], [], [], [], []

    for r in r_seq:
        idx = find_layer_index(r, r_seq)
        s_rr, s_tt, s_tz, s_zz, s_VM = layers[idx].compute_sigma_at_r(r, p[i], p[i+1], C)
        s_rr_seq.append(s_rr)
        s_tt_seq.append(s_tt)
        s_tz_seq.append(s_tz)
        s_zz_seq.append(s_zz)
        s_VM_seq.append(s_VM)

    print(f"s_rr= {s_rr_seq}\ns_tt= {s_tt_seq}\ns_tz= {s_tz_seq}\ns_zz= {s_zz_seq}\ns_VM= {s_VM_seq}")

if __name__ == "__main__":
    main()