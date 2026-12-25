from local_to_global_xai.config import AppConfig, seed_everything
from scripts.prepare_data import pre_processing


def main():
    config = AppConfig()
    device = config.resolve_device()

    seed_everything(config.seed, device)

    pre_processing(config=config)

if __name__ == "__main__":
    main()
