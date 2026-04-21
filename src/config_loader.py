from ruamel.yaml import YAML, YAMLError
from typing import Any
from pathlib import Path

def read_config(filename: str) -> dict[str, Any]:
    """
    从项目根目录下的 config/ 文件夹读取 YAML 配置文件。

    参数:
        filename: 配置文件名（如 "config.yaml"）

    返回:
        配置数据字典

    示例:
        config = read_config("config.yaml")
        inner_d = config["Structure"]["inner_diameter"]
    """
    project_root = Path(__file__).resolve().parent.parent
    config_path = project_root / "config" / filename

    yaml = YAML(typ='safe')

    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    except YAMLError as e:
        raise ValueError(f"YAML 解析错误: {e}")

# 维持mm‑N‑MPa单位制
def enrich_config(config: dict) -> dict:
    config["Material"]["E11"] = config["Material"]["E11"]*1e3
    config["Material"]["E22"] = config["Material"]["E22"]*1e3
    config["Material"]["E33"] = config["Material"]["E33"]*1e3
    config["Material"]["G12"] = config["Material"]["G12"]*1e3
    config["Material"]["G13"] = config["Material"]["G12"]
    config["Material"]["G23"] = config["Material"]["E22"]/(2.*(1.+config["Material"]["nu23"]))

    return config   # 返回同一个字典，方便链式调用