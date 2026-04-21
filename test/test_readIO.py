from src.config_loader import enrich_config, read_config

def main():
    config = enrich_config(read_config("default.yaml"))
    load = config["Loads"]

    print("=== Loads YAML 的类型 ===")
    for k, v in load.items():
        print(f"{k}: {repr(v)} (type: {type(v).__name__})")

if __name__ == "__main__":
    main()