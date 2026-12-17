import yaml
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CONFIG_PATH = PROJECT_ROOT / 'configs' / 'config.yaml'


def load_config():

    with open(CONFIG_PATH, 'r') as file:
        config = yaml.safe_load(file)

    return config


#config = load_config()