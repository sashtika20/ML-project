import torch
from transformers import AutoTokenizer
from PIL import Image
import open_clip
from models.multimodal_model import MultimodalModel
from config import *

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
model = MultimodalModel().to(DEVICE)
model.load_state_dict(torch.load("meme_model.pt", map_location=DEVICE))
model.eval()

_, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32", pretrained="openai"
)

def predict(image_path, caption):
    image = preprocess(Image.open(image_path).convert("RGB"))
    image = image.unsqueeze(0).to(DEVICE)

    encoding = tokenizer(
        caption,
        padding="max_length",
        truncation=True,
        max_length=MAX_TEXT_LEN,
        return_tensors="pt"
    )

    input_ids = encoding["input_ids"].to(DEVICE)
    attention_mask = encoding["attention_mask"].to(DEVICE)

    engagement = torch.zeros((1, 3)).to(DEVICE)

    with torch.no_grad():
        output = model(input_ids, attention_mask, image, engagement)
        probability = torch.sigmoid(output).item()

    return probability

if __name__ == "__main__":
    caption = "When exams are tomorrow and you haven't studied"
    image_path = "data/images/meme_1.jpg.png"

    prob = predict(image_path, caption)
    print("Input Caption:", caption)
    print("Viral Probability:", round(prob, 2))