# 本文件用于储存与几何计算相关的辅助函数
import jax.numpy as np

def find_layer_index(r, r_seq):
    '''
    给出r所属递增半径序列r_seq的层数索引, 取左索引。
    '''
    for i in range(len(r_seq)):
        if r_seq[i] <= r <= r_seq[i+1]:
                return i
        raise ValueError("r out of range")