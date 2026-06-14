from pathlib import Path

import torch


def get_device():
    if torch.cuda.is_available():
        return "cuda"

    if torch.backends.mps.is_available():
        return "mps"

    return "cpu"


class Config:
    BASE_DIR = Path(__file__).resolve().parent.parent

    TEXT_MODEL_NAME = "bert-base-uncased"
    IMAGE_MODEL_NAME = "resnet50"

    TEXT_MODEL_UNFREEZE = "encoder.layer.11|pooler"
    IMAGE_MODEL_UNFREEZE = "layer4"

    BATCH_SIZE = 8
    TEXT_LR = 3e-5
    IMAGE_LR = 1e-4
    CLASSIFIER_LR = 5e-4
    EPOCHS = 25

    DROPOUT = 0.3
    HIDDEN_DIM = 256
    OUTPUT_DIM = 1
    MAX_TEXT_LENGTH = 128
    IMAGE_SIZE = 224
    SEED = 42

    DATA_DIR = BASE_DIR / "data"
    DISH_CSV_PATH = DATA_DIR / "dish.csv"
    INGREDIENTS_CSV_PATH = DATA_DIR / "ingredients.csv"
    IMAGES_DIR = DATA_DIR / "images"

    TRAIN_DF_PATH = DATA_DIR / "train.csv"
    VAL_DF_PATH = DATA_DIR / "val.csv"
    TEST_DF_PATH = DATA_DIR / "test.csv"

    SAVE_PATH = BASE_DIR / "best_calorie_model.pth"

    DEVICE = get_device()