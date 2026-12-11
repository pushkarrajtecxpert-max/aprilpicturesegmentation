from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config.yaml"

def load_config():
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def ensure_output(config):
    output = Path(config["paths"]["output_root"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "inventory").mkdir(exist_ok=True)
    (output / "evaluation").mkdir(exist_ok=True)
    (output / "predictions").mkdir(exist_ok=True)
    return output
