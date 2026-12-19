"""Common entry point; each method implements its own independent pipeline.

Only 2 CLI flags: --config and --mode. All method settings live in YAML.
"""
import argparse
import importlib
from src.common.config import load_config

METHODS = {
    "method_1": "src.models.method_1.pipeline",  
    "method_2": "src.models.method_2.pipeline",  
    "cnn_spe": "src.models.cnn_spe.pipeline",    
    "textcnn": "src.models.textcnn.pipeline",
    "phobert": "src.models.phobert.pipeline",
}


def main():
    parser = argparse.ArgumentParser(description="Vietnamese News Classification")
    parser.add_argument("--config", default="configs/cnn_spe.yaml")
    parser.add_argument("--mode", choices=["prepare", "train", "evaluate", "predict"], default="train")
    args = parser.parse_args()
    config = load_config(args.config)
    method = config["method"]
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; supported: {list(METHODS)}")
    module = importlib.import_module(METHODS[method])
    getattr(module, args.mode)(config)


if __name__ == "__main__":
    main()
