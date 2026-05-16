import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer
from PIL import Image
import open_clip
import pandas as pd
import os
from config import MAX_TEXT_LEN

class MemeDataset(Dataset):
    def __init__(self, csv_path, image_dir):
        self.df = pd.read_csv(csv_path)
        self.image_dir = image_dir

        self.tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        _, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="openai"
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # Text
        encoding = self.tokenizer(
            row["caption"],
            padding="max_length",
            truncation=True,
            max_length=MAX_TEXT_LEN,
            return_tensors="pt"
        )

        # Image
        image_path = os.path.join(self.image_dir, row["image_name"])
        if not os.path.exists(image_path):
            return None

        image = self.preprocess(Image.open(image_path).convert("RGB"))

        engagement = torch.tensor(
            [row["likes_1h"], row["shares_1h"], row["comments_1h"]],
            dtype=torch.float
        )

        label = torch.tensor(row["viral"], dtype=torch.float)

        return (
            encoding["input_ids"].squeeze(0),
            encoding["attention_mask"].squeeze(0),
            image,
            engagement,
            label
        )