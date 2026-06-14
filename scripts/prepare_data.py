from scripts.config import Config
from scripts.dataset import prepare_dataframes


def main():
    config = Config()
    prepare_dataframes(config)


if __name__ == "__main__":
    main()