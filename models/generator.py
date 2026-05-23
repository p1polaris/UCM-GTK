import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Convolution block with BN and ReLU"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class NestedUNet(nn.Module):
    """
    U-Net++ with nested skip connections
    """

    def __init__(self, in_channels=3, out_channels=3, depth=4, n_classes=10):
        super().__init__()
        self.depth = depth

        # Channel progression
        filters = [32, 64, 128, 256, 512]

        # Encoder
        self.encoder = nn.ModuleList()
        self.pool = nn.MaxPool2d(2, 2)

        for i in range(depth):
            in_ch = in_channels + 32 if i == 0 else filters[i - 1]
            self.encoder.append(ConvBlock(in_ch, filters[i]))

        # Label embedding for conditional generation
        self.label_embed = nn.Embedding(n_classes, 32)

        # Decoder blocks (nested skip connections)
        self.decoder_blocks = nn.ModuleDict()
        self.upsample = nn.ModuleDict()

        for i in range(1, depth):
            for j in range(1, depth - i + 1):
                in_ch = filters[i - 1] + filters[i]
                if j > 1:
                    in_ch += filters[i]
                self.decoder_blocks[f"block_{i}_{j}"] = ConvBlock(in_ch, filters[i])
                self.upsample[f"up_{i}_{j}"] = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        # Final convolution
        self.final_conv = nn.Sequential(
            nn.Conv2d(filters[0] + filters[1], 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, out_channels, 1)
        )

    def forward(self, x, category_label=None):
        """
        Returns:
            generated image (B, out_channels, H, W)
        """
        # Embed category label if provided
        if category_label is not None:
            label_emb = self.label_embed(category_label)
            label_emb = label_emb.unsqueeze(-1).unsqueeze(-1)
            label_emb = label_emb.expand(-1, -1, x.size(2), x.size(3))
            x = torch.cat([x, label_emb], dim=1)

        # Encoder outputs
        encoder_outputs = []
        x_enc = x
        for i, encoder in enumerate(self.encoder):
            x_enc = encoder(x_enc)
            encoder_outputs.append(x_enc)
            if i < self.depth - 1:
                x_enc = self.pool(x_enc)

        # Skip connections storage: x[i][j]
        skip = {}
        for i in range(self.depth):
            skip[f"x_{i}_0"] = encoder_outputs[i]

        for i in range(1, self.depth):
            for j in range(1, self.depth - i + 1):
                x_prev = skip[f"x_{i - 1}_{j}"]
                x_up = self.upsample[f"up_{i}_{j}"](skip[f"x_{i}_{j - 1}"])

                # Handle size mismatch
                if x_prev.shape[2:] != x_up.shape[2:]:
                    x_up = F.interpolate(x_up, size=x_prev.shape[2:], mode='bilinear', align_corners=True)

                x_concat = torch.cat([x_prev, x_up], dim=1)
                x_out = self.decoder_blocks[f"block_{i}_{j}"](x_concat)
                skip[f"x_{i}_{j}"] = x_out

        # Combine skip connections
        x_final = torch.cat([skip["x_0_0"], skip["x_0_1"]], dim=1)
        output = self.final_conv(x_final)

        return output


def get_generator(in_channels=3, out_channels=3, n_classes=10):
    """Return generator instance"""
    return NestedUNet(in_channels, out_channels, n_classes=n_classes)