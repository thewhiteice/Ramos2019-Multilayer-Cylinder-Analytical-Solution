from src.config_loader import enrich_config, read_config
from src.layer import Layer
from src.laminatesolver import LaminateSolver

import time

def main():
    config = enrich_config(read_config("default.yaml"))

    r_in = config["Structure"]["inner_diameter"] /2.
    r_out = config["Structure"]["outer_diameter"] /2.

    dr = ((r_out - r_in)/config["Structure"]["layers_number"])

    if config["Structure"]["layers_direction"] == "inner_to_outer":
        alpha = config["Structure"]["layers_angle"]
    else:
        alpha = config["Structure"]["layers_angle"][::-1]
    
    material = config["Material"]
    load = config["Loads"]    
    layers = []
    start_time = time.time()

    for i in range(config["Structure"]["layers_number"]):
        layers.append(Layer(r_in, r_in+dr, alpha[i], material))
        r_in += dr

    Solver = LaminateSolver(layers, load["internal_pressure"], load["external_pressure"], load["axial_force"])
    p, C = Solver.solve()

    end_time = time.time()
    print(f"Time cost: {end_time - start_time:.4f} s")

    print(f"p= {p}")
    print(f"C= {C}")

if __name__ == "__main__":
    main()