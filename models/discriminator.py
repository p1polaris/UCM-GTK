import torch
import torch.nn as nn


class VGGDiscriminator(nn.Module):
    """
    discriminator with auxiliary classifier for rule consistency
    """

    def __init__(self, in_channels=3, n_rules=8, n_classes=10):
        super().__init__()
        self.n_rules = n_rules

        # Feature extractor (VGG-style)
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(in_channels, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 2
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 3
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 4
            nn.Conv2d(256, 512, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1)
        )

        # Real/fake classifier
        self.classifier = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 1)
        )

        # Auxiliary classifier for rule compliance
        self.aux_classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, n_rules)
        )

        # Label embedding for conditional GAN
        self.label_embed = nn.Embedding(n_classes, 32)

    def forward(self, x, category_label=None, return_rules=False):
        """
        Returns:
            validity: real/fake probability (B, 1)
            v_rule: rule compliance vector (B, n_rules) if return_rules=True
        """
        # Conditional embedding
        if category_label is not None:
            label_emb = self.label_embed(category_label)
            label_emb = label_emb.unsqueeze(-1).unsqueeze(-1)
            label_emb = label_emb.expand(-1, -1, x.size(2), x.size(3))
            x = torch.cat([x, label_emb], dim=1)
            # Note: in_channels would need adjustment in practice

        features = self.features(x)
        features = features.view(features.size(0), -1)

        validity = torch.sigmoid(self.classifier(features))

        if return_rules:
            v_rule = torch.sigmoid(self.aux_classifier(features))
            return validity, v_rule

        return validity


def get_discriminator(in_channels=3):
    """Return discriminator instance"""
    return VGGDiscriminator(in_channels)