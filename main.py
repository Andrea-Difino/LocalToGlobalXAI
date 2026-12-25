import numpy as np
import torch

from config import ConfigManager
from preprocessing.prepare_data import pre_processing


def main():
    ConfigManager.generate_config()
    config = ConfigManager.read_config()

    seed = config['seed']
    device = config['device']

    torch.manual_seed(seed)
    np.random.seed(seed)
    if device == 'cuda':
        torch.cuda.manual_seed_all(seed)

    pre_processing(config=config)

if __name__ == "__main__":
    main()
