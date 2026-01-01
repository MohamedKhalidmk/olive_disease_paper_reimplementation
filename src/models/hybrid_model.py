import torch
from torch import nn
from torchvision import models
import timm

class HybridOliveModel(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()

        vgg = models.vgg16(pretrained=True)
        self.vgg_features = vgg.features
        self.vgg_avgpool = vgg.avgpool
        self.vgg_fc = nn.Sequential(
            nn.Linear(512 * 7 * 7, 512),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.vit = timm.create_model("vit_base_patch16_224", pretrained=True)
        self.vit.heads = nn.Identity()
        self.vit_fc = nn.Sequential(
            nn.Linear(768, 512),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.classifier = nn.Sequential(
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        cnn = self.vgg_features(x)
        cnn = self.vgg_avgpool(cnn)
        cnn = torch.flatten(cnn, 1)
        cnn = self.vgg_fc(cnn)

        vit = self.vit.forward_features(x)
        vit = vit[:, 0]
        vit = self.vit_fc(vit)

        return self.classifier(torch.cat([cnn, vit], dim=1))
