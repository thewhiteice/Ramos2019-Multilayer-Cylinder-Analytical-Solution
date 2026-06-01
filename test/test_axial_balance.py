"""
验证公式(33)轴向力是否平衡
使用方式: pytest test/test_axial_balance.py -v
验证已通过
"""
import jax.numpy as np
import pytest

from src.config_loader import enrich_config, read_config
from src.check_axial_force import check_axial_force
from src.layer import Layer
from src.laminatesolver import LaminateSolver

def test_axial_force_balance():
    # ===========================================
    # 1. 加载材料参数
    # ===========================================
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

    # ===========================================
    # 2. 开始求解
    # ===========================================
    layers = []
    for i in range(len(r_seq)-1):
        layers.append(Layer(r_seq[i], r_seq[i+1], alpha[i], material))

    load = config["Loads"]
    p0 = load["internal_pressure"]
    pn = load["external_pressure"]  
    Solver = LaminateSolver(layers, p0, pn, load["axial_force"])
    p, C = Solver.solve()
    p = np.concatenate([np.array([p0]), p, np.array([pn])])
    print(f"p= {[f'{x:.4f}' for x in p]}\nC= {C}")

    # ===========================================
    # 3. 验证
    # ===========================================
    left, right = check_axial_force(layers, p, C, load)
    assert np.allclose(left, right), f"轴向力不平衡\n左边 = {left}\n右边 = {right}"

