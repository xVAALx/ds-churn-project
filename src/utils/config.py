"""Carga de configuración desde params.yaml"""

from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_params(path: str | Path | None = None) -> dict:
    if path is None:
        cwd_path = Path("params.yaml")
        path = cwd_path if cwd_path.exists() else PROJECT_ROOT / "params.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


PARAMS = load_params()
