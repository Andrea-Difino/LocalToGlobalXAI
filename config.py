import configparser
from typing import Any

import torch


class ConfigManager:

    @staticmethod
    def generate_config() -> None:
        config = configparser.ConfigParser()

        config['General'] = {
            "seed": '45',
        }

        config["Torch"] = {
            "device": str(torch.device("cuda" if torch.cuda.is_available() else "cpu")),
        }

        with open('config.ini', 'w') as confgfile:
            config.write(confgfile)

    @staticmethod
    def read_config() -> dict[str, Any]:
        config = configparser.ConfigParser()

        config.read('config.ini')

        seed = config.getint('General', 'seed')
        device = config.get('Torch', 'device')

        config_values = {
            'seed': seed,
            'device': device
        }

        return config_values