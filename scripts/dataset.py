from functools import partial

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image

import timm
from transformers import AutoTokenizer

from sklearn.model_selection import train_test_split


def convert_ingredient_id(ingredient_id):
    return int(str(ingredient_id).replace("ingr_", ""))


def decode_ingredients(ingredients_string, ingredients_dict):

    if pd.isna(ingredients_string):
        return ""

    ingredient_names = []

    for ingredient_id in str(ingredients_string).split(";"):
        ingredient_id = ingredient_id.strip()

        if ingredient_id == "":
            continue

        try:
            clean_id = convert_ingredient_id(ingredient_id)
            ingredient_name = ingredients_dict.get(clean_id)

            if ingredient_name is not None:
                ingredient_names.append(ingredient_name)

        except Exception:
            continue

    return ", ".join(ingredient_names)


def prepare_dataframes(config):
    dish_df = pd.read_csv(config.DISH_CSV_PATH)
    ingredients_df = pd.read_csv(config.INGREDIENTS_CSV_PATH)

    ingredients_dict = dict(
        zip(
            ingredients_df["id"].astype(int),
            ingredients_df["ingr"].astype(str)
        )
    )

    dish_df["text"] = dish_df["ingredients"].apply(
        lambda x: decode_ingredients(x, ingredients_dict)
    )

    dish_df["image_path"] = dish_df["dish_id"].astype(str) + "/rgb.png"
    dish_df["target"] = dish_df["total_calories"].astype(float)
    dish_df["mass"] = dish_df["total_mass"].astype(float)

    work_df = dish_df[
        [
            "dish_id",
            "image_path",
            "text",
            "mass",
            "target",
            "split",
        ]
    ].copy()

    train_source_df = work_df[
        work_df["split"] == "train"
    ].reset_index(drop=True)

    test_df = work_df[
        work_df["split"] == "test"
    ].reset_index(drop=True)

    train_df, val_df = train_test_split(
        train_source_df,
        test_size=0.15,
        random_state=config.SEED,
        shuffle=True
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    train_df.to_csv(config.TRAIN_DF_PATH, index=False)
    val_df.to_csv(config.VAL_DF_PATH, index=False)
    test_df.to_csv(config.TEST_DF_PATH, index=False)

    print(f"train.csv: {train_df.shape}")
    print(f"val.csv:   {val_df.shape}")
    print(f"test.csv:  {test_df.shape}")

    print()
    print("Пример строки train.csv:")
    print(train_df.head(1).T)

    return train_df, val_df, test_df


class TarelochkaDataset(Dataset):

    def __init__(self, df, text_model, image_model, transforms, images_dir):
        self.df = df.reset_index(drop=True)
        self.image_cfg = timm.get_pretrained_cfg(image_model)
        self.tokenizer = AutoTokenizer.from_pretrained(text_model)
        self.transforms = transforms
        self.images_dir = images_dir

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        text = self.df.loc[idx, "text"]
        target = float(self.df.loc[idx, "target"])
        mass = float(self.df.loc[idx, "mass"]) / 1000.0

        img_path = self.df.loc[idx, "image_path"]

        image = Image.open(self.images_dir / img_path).convert("RGB")
        image = self.transforms(image=np.array(image))["image"]

        return {
            "target": target,
            "mass": mass,
            "image": image,
            "text": text,
        }


def collate_fn(batch, tokenizer):

    texts = [item["text"] for item in batch]
    images = torch.stack([item["image"] for item in batch])
    targets = torch.FloatTensor([item["target"] for item in batch]).unsqueeze(1)
    masses = torch.FloatTensor([item["mass"] for item in batch]).unsqueeze(1)

    tokenized_input = tokenizer(
        texts,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=128
    )

    return {
        "target": targets,
        "mass": masses,
        "image": images,
        "input_ids": tokenized_input["input_ids"],
        "attention_mask": tokenized_input["attention_mask"],
    }