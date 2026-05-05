from src.config_loader import enrich_config, read_config
from src.layer import Layer

def main():
    config = enrich_config(read_config("default.yaml"))
    alpha = 0
    material = config["Material"]
    layer = Layer(1, 2, alpha, material)
    compliance = layer.compliance
    print(compliance)

if __name__ == "__main__":
    main()