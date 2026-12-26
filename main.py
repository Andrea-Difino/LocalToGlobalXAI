from local_to_global_xai.config import AppConfig
from scripts.a_prepare_data import pre_processing
from scripts.b_train_model import train_model
from scripts.c_compute_attributions import compute_att


def main():
    config = AppConfig()
    config.resolve_device()

    #pre_processing(config=config, needs_cleaning=True)
    #train_model(config=config)
    compute_att(config=config)



if __name__ == "__main__":
    main()
