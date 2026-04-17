# 04_ramos2019_multilayer_cylinder

## 项目介绍
本项目实现厚壁各向异性多层纤维增强复合材料压力容器在多种载荷下的机械性能的三维闭式解析解代码，并使用Tsai-Wu失效准则预测结构损伤和失效情况，计算最大爆破压力。

## 参考文献
[1] I. Ramos, Y. Ho Park, and J. Ulibarri-Sanchez, “Analytical and Numerical Studies of a Thick Anisotropic Multilayered Fiber-Reinforced Composite Pressure Vessel,” Journal of Pressure Vessel Technology, vol. 141, no. 1, p. 011203, Feb. 2019, doi: 10.1115/1.4041887.

## 项目结构
- `config/`: 配置文件目录, 包含模型参数配置文件。
- `data/`: 数据目录, 包含应力计算结果数据。
- `docs/`: 文档目录, 包含项目计算方法说明。
- `scripts/`: 脚本目录, 包含项目运行脚本、数据处理脚本。
- `src/`: 核心源代码目录, 包含铺层类定义、解析解计算函数、失效准则计算函数等。

## 计算步骤
1. 实例铺层类对象，计算Bond变换下的柔度矩阵
2. 