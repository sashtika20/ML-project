import torch
import torch.nn as nn
from transformers import AutoModel
import open_clip
from config import NUM_CLASSES

class MultimodalModel(nn.Module):
    def __init__(self):
        super().__init__()

        # Text encoder (BERT)
        self.text_model = AutoModel.from_pretrained("bert-base-uncased")

        # Image encoder (CLIP)
        self.clip_model, _, _ = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="openai"
        )

        # Engagement feature encoder
        self.engagement_fc = nn.Sequential(
            nn.Linear(3, 32),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        # Fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(768 + 512 + 32, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, NUM_CLASSES)
        )

    def forward(self, input_ids, attention_mask, image, engagement):
        # Text
        text_outputs = self.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        text_embedding = text_outputs.pooler_output

        # Image
        image_embedding = self.clip_model.encode_image(image)

        # Engagement
        engagement_embedding = self.engagement_fc(engagement)

        # Concatenate
        combined = torch.cat(
            (text_embedding, image_embedding, engagement_embedding),
            dim=1
        )

        output = self.fusion(combined)
        return output
