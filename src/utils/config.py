"""Carga de configuración desde params.yaml"""

import yaml


def load_params(path: str = "params.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


PARAMS = load_params()
