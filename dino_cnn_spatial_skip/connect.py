"""Load a complete YAML configuration (paths are relative to the working folder)."""
from pathlib import Path
import yaml


def load_config(path):
    with Path(path).open(encoding='utf-8') as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError('Configuration must be a YAML mapping')
    if config.get('architecture') == 'skip':
        if config.get('unfreeze_last_n') != 4:
            raise ValueError('This experiment uses unfreeze_last_n: 4 for both stages')
        if type(config.get('skip_stages')) is not int or config['skip_stages'] not in (1, 2):
            raise ValueError('Set skip_stages to 1 or 2')
    return config
