# ==== class ====
# Embedder: Conv3D (3D CNN)
# FoundationModel: GPT-2
# Generator: MLP
# ===============

import torch
import torch.nn as nn
from transformers import GPT2Model

# Embedder Shape [B, T, C, H, W] -> [B, T * D]
### [TODO]: use Conv3D as the embedder ###
class Embedder(nn.Module):
    def __init__(self, C, device='cuda'):
        super().__init__()
        self.output_dim = 512
        self.conv = nn.Sequential(
            nn.Conv3d(in_channels=C, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv3d(64, self.output_dim, kernel_size=3, padding=1),
            nn.ReLU()
        )
        self.pool = nn.AdaptiveAvgPool3d((None, 1, 1)) # explain pool usage

    def forward(self, x):  # x: (B, T, C, H, W)
        B, T, C, H, W = x.size()
        x = x.transpose(1,2) # Conv3D expects (B, C, T, H, W)
        x = self.conv(x)
        x = self.pool(x)
        x = x.squeeze(-1).squeeze(-1)
        x = x.transpose(1,2)
        return x.reshape(B, T * self.output_dim) # x: (B, T * D)

# GPT-2, Shape [B, T * D] -> [B, F]
class FoundationModel(nn.Module):
    def __init__(self, input_dim, F=768, T=4):
        super().__init__()
        self.T = T
        self.F = F
        self.project = nn.Linear(input_dim // self.T, F)
        self.gpt2 = GPT2Model.from_pretrained("openai-community/gpt2")

        for param in self.gpt2.parameters():
            param.requires_grad = False  # freeze GPT-2

    def forward(self, x):  # x: (B, T * D)
        B = x.size(0)
        x = x.view(B, self.T, -1)               # (B, T, D)
        x = self.project(x)                     # (B, T, F)
        x = self.gpt2(inputs_embeds=x).last_hidden_state  # (B, T, F)
        x = x.mean(dim=1)
        return x


# Generator (Neural Network), Shape [B, F] -> [B, T, 1, H, W]
### [TODO]: modify the generator ###
class Generator(nn.Module):
    def __init__(self, input_dim, hidden_dim=512, T=4, H=32, W=32, C=3): # Multimodal Change
        super().__init__()
        self.linear = nn.Linear(input_dim, T*H*W)
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, T*C*H*W) # Multimodal Change
        )
        self.T = T
        self.H = H
        self.W = W
        self.C = C # Multimodal Change

    def forward(self, x):  # x: (B, F)
        B = x.size(0)
        x = self.mlp(x)                               # (B , T * H * W)
        return x.reshape(B, self.T, self.C, self.H, self.W)    # (B, T, 3, H, W) Multimodal Change
    
class AnomalyGenerator(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.classifier = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(), nn.Linear(hidden_dim // 2, 1))

    def forward(self, x):
        if x.dim == 3:
            x = x.mean(dim=1)

        logits = self.classifier(x)
        return logits

    
class Model(nn.Module):
    def __init__(self, H, W, C, T, device='cuda'):
        super().__init__()
        self.H = H
        self.W = W
        self.C = C
        self.T = T

        self.embed = Embedder(C=self.C, device=device)
        self.D = self.embed.output_dim

        self.llm = FoundationModel(input_dim=self.T*self.D, T=self.T)
        self.generator = Generator(input_dim=768, T=self.T, H=self.H, W=self.W, C=self.C)
        self.anomaly_generator = AnomalyGenerator(hidden_dim=768)

    def forward(self, x):  # x: (B, T, C, H, W)
        x = self.embed(x)       # (B, T * D)
        x = self.llm(x)               # (B, F)
        output = self.generator(x)    # (B, T, 1, H, W)
        return output
    
    def forward_anomaly(self, x):
        x = self.embed(x)
        x = self.llm(x)
        logits = self.anomaly_generator(x)
        return logits