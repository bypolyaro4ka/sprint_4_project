import re
from functools import partial

import albumentations as A
from albumentations.pytorch import ToTensorV2

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

import timm
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from transformers import AutoTokenizer

from scripts.dataset import TarelochkaDataset, collate_fn
from scripts.model import TarelochkaModel


def set_requires_grad(module, unfreeze_pattern="", verbose=False):
    if len(unfreeze_pattern) == 0:
        for _, param in module.named_parameters():
            param.requires_grad = False
        return

    pattern = re.compile(unfreeze_pattern)

    for name, param in module.named_parameters():
        if pattern.search(name):
            param.requires_grad = True
            if verbose:
                print(f"Разморожен слой: {name}")
        else:
            param.requires_grad = False


def get_transforms(config, ds_type="train"):
    cfg = timm.get_pretrained_cfg(config.IMAGE_MODEL_NAME)
    image_height = cfg.input_size[1]
    image_width = cfg.input_size[2]
    if ds_type == "train":
        transforms = A.Compose(
            [
                A.SmallestMaxSize(max_size=max(image_height, image_width), p=1.0),
                A.RandomCrop(height=image_height, width=image_width, p=1.0),
                A.HorizontalFlip(p=0.5),
                A.Affine(scale=(0.9, 1.1), rotate=(-10, 10), translate_percent=(-0.05, 0.05), shear=(-3, 3), fill=0, p=0.5),
                A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03, p=0.5),
                A.CoarseDropout(
                    num_holes_range=(1, 3),
                    hole_height_range=(int(0.03 * image_height), int(0.08 * image_height)),
                    hole_width_range=(int(0.03 * image_width), int(0.08 * image_width)),
                    fill=0,
                    p=0.25
                ),
                A.Normalize(mean=cfg.mean, std=cfg.std),
                ToTensorV2(p=1.0)
            ],
            seed=config.SEED,
        )
    else:
        transforms = A.Compose(
            [
                A.SmallestMaxSize(max_size=max(image_height, image_width), p=1.0),
                A.CenterCrop(height=image_height, width=image_width, p=1.0),
                A.Normalize(mean=cfg.mean, std=cfg.std),
                ToTensorV2(p=1.0)
            ]
        )

    return transforms

def train(config):
    DEVICE = config.DEVICE

    model = TarelochkaModel(config).to(DEVICE)

    set_requires_grad(
        module=model.text_model,
        unfreeze_pattern=config.TEXT_MODEL_UNFREEZE,
        verbose=True
    )

    set_requires_grad(
        module=model.image_model,
        unfreeze_pattern=config.IMAGE_MODEL_UNFREEZE,
        verbose=True
    )

    tokenizer = AutoTokenizer.from_pretrained(config.TEXT_MODEL_NAME)

    optimizer = AdamW([
        {"params": model.text_model.parameters(),"lr": config.TEXT_LR},
        {"params": model.image_model.parameters(),"lr": config.IMAGE_LR},
        {"params": model.text_proj.parameters(),"lr": config.CLASSIFIER_LR},
        {"params": model.image_proj.parameters(),"lr": config.CLASSIFIER_LR},
        {"params": model.mass_proj.parameters(),"lr": config.CLASSIFIER_LR},
        {"params": model.classifier.parameters(),"lr": config.CLASSIFIER_LR}
    ])

    criterion = nn.L1Loss()

    transforms = get_transforms(config)
    val_transforms = get_transforms(config, ds_type="val")

    train_df = pd.read_csv(config.TRAIN_DF_PATH)
    val_df = pd.read_csv(config.VAL_DF_PATH)

    train_dataset = TarelochkaDataset(
        df=train_df,
        text_model=config.TEXT_MODEL_NAME,
        image_model=config.IMAGE_MODEL_NAME,
        transforms=transforms,
        images_dir=config.IMAGES_DIR
    )

    val_dataset = TarelochkaDataset(
        df=val_df,
        text_model=config.TEXT_MODEL_NAME,
        image_model=config.IMAGE_MODEL_NAME,
        transforms=val_transforms,
        images_dir=config.IMAGES_DIR
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        collate_fn=partial(collate_fn, tokenizer=tokenizer)
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        collate_fn=partial(collate_fn, tokenizer=tokenizer)
    )

    best_mae = float("inf")

    for epoch in range(config.EPOCHS):
        model.train()
        total_loss = 0.0
        total_mae = 0.0

        for batch in train_loader:
            inputs = {
                "input_ids": batch["input_ids"].to(DEVICE),
                "attention_mask": batch["attention_mask"].to(DEVICE),
                "image": batch["image"].to(DEVICE),
                "mass": batch["mass"].to(DEVICE)
            }

            targets = batch["target"].to(DEVICE)
            optimizer.zero_grad()
            predictions = model(**inputs)
            loss = criterion(predictions, targets)

            loss.backward()
            optimizer.step()

            mae = torch.mean(torch.abs(predictions.detach() - targets))

            total_loss += loss.item()
            total_mae += mae.item()

        val_mae = validate(model, val_loader, DEVICE, criterion)

        print(
            f"Epoch {epoch + 1}/{config.EPOCHS} | "
            f"avg_Loss: {total_loss / len(train_loader):.4f} | "
            f"Train MAE: {total_mae / len(train_loader):.4f} | "
            f"Val MAE: {val_mae:.4f}"
        )

        if val_mae < best_mae:
            best_mae = val_mae

            torch.save(
                model.state_dict(),
                config.SAVE_PATH
            )

            print(f"Сохранена лучшая модель: Val MAE = {best_mae:.4f}")


def validate(model, val_loader, device, criterion):
    model.eval()

    total_mae = 0.0

    with torch.no_grad():
        for batch in val_loader:
            inputs = {
                "input_ids": batch["input_ids"].to(device),
                "attention_mask": batch["attention_mask"].to(device),
                "image": batch["image"].to(device),
                "mass": batch["mass"].to(device)
            }

            targets = batch["target"].to(device)
            predictions = model(**inputs)
            mae = criterion(predictions, targets)
            total_mae += mae.item()

    return total_mae / len(val_loader)


def show_augmented_examples(df, config, n=5):
    sample_df = df.sample(n, random_state=config.SEED)

    train_transforms = get_transforms(config, ds_type="train")

    plt.figure(figsize=(16, 8))

    for idx, (_, row) in enumerate(sample_df.iterrows(), 1):
        img_path = config.IMAGES_DIR / row["image_path"]

        image = Image.open(img_path).convert("RGB")
        image = np.array(image)

        augmented = train_transforms(image=image)["image"]

        augmented_image = augmented.permute(1, 2, 0).numpy()

        augmented_image = augmented_image - augmented_image.min()
        augmented_image = augmented_image / augmented_image.max()

        plt.subplot(1, n, idx)
        plt.imshow(augmented_image)
        plt.axis("off")
        plt.title(
            f"Calories: {row['target']:.0f}\nMass: {row['mass']:.0f}",
            fontsize=10
        )

    plt.tight_layout()
    plt.show()