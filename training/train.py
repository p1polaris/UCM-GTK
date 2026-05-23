import os
import sys
import yaml
import argparse
import torch
import torch.optim as optim
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.generator import get_generator
from models.discriminator import get_discriminator
from models.losses import get_losses
from data.dataset import create_dataloaders


def set_seed(seed):
    """Set random seeds for reproducibility"""
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def train_epoch(generator, discriminator, dataloader, opt_G, opt_D, losses, device, config, rule_maps_dir=None):
    """Train one epoch"""
    generator.train()
    discriminator.train()

    total_loss_G = 0.0
    total_loss_D = 0.0

    for batch in tqdm(dataloader, desc="Training"):
        t1 = batch["t1"].to(device)  # T1 image (B, 3, H, W)
        t2 = batch["t2"].to(device)  # T2 image (B, 3, H, W)
        has_mask = batch["has_mask"]  # whether this sample has label
        filenames = batch.get("filename", None)  # filenames for loading rule maps

        # ============================================================
        # 1. Load rule feature maps Fr
        # ============================================================
        # Fr ∈ R^{B × Cr × H × W}, where Cr = 8 constraint types
        if rule_maps_dir and filenames is not None:
            # Load precomputed rule feature maps for this batch
            rule_maps_list = []
            rule_ref_list = []
            for fname in filenames:

                Fr = torch.load(os.path.join(rule_maps_dir, f"{fname}_Fr.pt"))

                ref = torch.load(os.path.join(rule_maps_dir, f"{fname}_ref.pt"))
                rule_maps_list.append(Fr)
                rule_ref_list.append(ref)
            rule_maps = torch.stack(rule_maps_list).to(device)  # (B, 8, H, W)
            rule_ref = torch.stack(rule_ref_list).to(device)  # (B, 1, H, W)
        else:
            # If rule maps not provided, use dummy tensors (not recommended)
            B = t1.size(0)
            rule_maps = torch.rand(B, 8, 512, 512).to(device)
            rule_ref = torch.rand(B, 1, 512, 512).to(device)

        # ============================================================
        # 2. Generate fake image (T1')
        # ============================================================
        fake = generator(t1)  # T1' (B, 3, H, W)

        # ============================================================
        # 3. Train Discriminator
        # ============================================================

        n_critic = config["wgan"]["n_critic"]
        for _ in range(n_critic):
            real_validity = discriminator(t2)  # D(T2)
            fake_validity = discriminator(fake.detach())  # D(T1')
            loss_D = losses["L_D"](real_validity, fake_validity)

            opt_D.zero_grad()
            loss_D.backward()
            opt_D.step()
            total_loss_D += loss_D.item()

        # ============================================================
        # 4. Train Generator
        # ============================================================
        fake_validity = discriminator(fake)

        loss_adv, _ = losses["L_adv"](t2, fake, discriminator)

        loss_geo = losses["L_geo"](fake, rule_maps, rule_ref)

        loss_pe = losses["L_pe"](fake, t2)

        loss_G = loss_adv + 0.3 * loss_geo + 0.2 * loss_pe

        opt_G.zero_grad()
        loss_G.backward()
        opt_G.step()
        total_loss_G += loss_G.item()

    return total_loss_G / len(dataloader), total_loss_D / len(dataloader)


def validate(generator, dataloader, device):
    """Validate model"""
    generator.eval()
    iou_scores = []

    with torch.no_grad():
        for batch in dataloader:
            t1 = batch["t1"].to(device)
            t2 = batch["t2"].to(device)
            mask = batch["mask"].to(device)

            fake = generator(t1)
            change_map = torch.abs(t2 - fake).mean(dim=1)
            pred = (change_map > 0.5).float()

            intersection = (pred * mask).sum()
            union = pred.sum() + mask.sum() - intersection
            iou = (intersection / (union + 1e-8)).item()
            iou_scores.append(iou)

    return sum(iou_scores) / len(iou_scores)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="SECOND")
    parser.add_argument("--labeled_ratio", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--output_dir", type=str, default="./checkpoints")
    parser.add_argument("--rule_maps_dir", type=str, default=None, help="Directory containing rule feature maps")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)

    # Create dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(
        config, args.seed, args.labeled_ratio
    )

    # Initialize models
    generator = get_generator().to(device)
    discriminator = get_discriminator().to(device)

    # Optimizers
    opt_G = optim.Adam(generator.parameters(), lr=config["training"]["learning_rate"],
                       betas=(config["training"]["beta1"], config["training"]["beta2"]))
    opt_D = optim.Adam(discriminator.parameters(), lr=config["training"]["learning_rate"],
                       betas=(config["training"]["beta1"], config["training"]["beta2"]))

    losses = get_losses()

    os.makedirs(args.output_dir, exist_ok=True)
    best_iou = 0.0

    for epoch in range(1, args.epochs + 1):
        train_loss_G, train_loss_D = train_epoch(
            generator, discriminator, train_loader, opt_G, opt_D, losses, device, config, args.rule_maps_dir
        )

        if epoch % 10 == 0:
            val_iou = validate(generator, val_loader, device)
            print(f"Epoch {epoch}: G_loss={train_loss_G:.4f}, D_loss={train_loss_D:.4f}, Val_IoU={val_iou:.4f}")

            if val_iou > best_iou:
                best_iou = val_iou
                torch.save(generator.state_dict(), os.path.join(args.output_dir, f"best_model_{args.seed}.pth"))

    test_iou = validate(generator, test_loader, device)
    print(f"Test IoU: {test_iou:.4f}")


if __name__ == "__main__":
    main()