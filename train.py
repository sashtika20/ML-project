import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import MemeDataset
from models.multimodal_model import MultimodalModel
from config import *
from tqdm import tqdm

def collate_fn(batch):
    batch = [b for b in batch if b is not None]
    return torch.utils.data.default_collate(batch)

def train():
    dataset = MemeDataset("data/memes.csv", "data/images")
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn
    )

    model = MultimodalModel().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    criterion = nn.BCEWithLogitsLoss()

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0

        for input_ids, attention_mask, images, engagement, labels in tqdm(loader):
            input_ids = input_ids.to(DEVICE)
            attention_mask = attention_mask.to(DEVICE)
            images = images.to(DEVICE)
            engagement = engagement.to(DEVICE)
            labels = labels.to(DEVICE).unsqueeze(1)

            optimizer.zero_grad()
            outputs = model(input_ids, attention_mask, images, engagement)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {total_loss:.4f}")

    torch.save(model.state_dict(), "meme_model.pt")
    print("✅ Model saved as meme_model.pt")

if __name__ == "__main__":
    train()