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
from training.train import set_seed


class PhasedTrainer:

    def __init__(self, generator, discriminator, config, device):
        self.G = generator
        self.D = discriminator
        self.config = config
        self.device = device

        # Optimizers
        self.opt_G = optim.Adam(generator.parameters(),
                                lr=config["training"]["learning_rate"],
                                betas=(config["training"]["beta1"], config["training"]["beta2"]))
        self.opt_D = optim.Adam(discriminator.parameters(),
                                lr=config["training"]["learning_rate"],
                                betas=(config["training"]["beta1"], config["training"]["beta2"]))

        # Losses
        self.L_adv, self.L_geo, self.L_pe, self.L_D = get_losses()

    def get_phase(self, epoch):
        """
        Determine current training phase based on epoch
        """
        if epoch <= self.config["phased"]["pre_train_epochs"]:
            return 1, None  # Phase 1: epochs 1-50
        elif epoch <= self.config["phased"]["pre_train_epochs"] + self.config["phased"]["fine_tune1_epochs"]:
            p2_start = self.config["phased"]["pre_train_epochs"]
            p2_end = p2_start + self.config["phased"]["fine_tune1_epochs"]
            lr_weight = (epoch - p2_start) / self.config["phased"]["fine_tune1_epochs"]
            return 2, lr_weight  # Phase 2: epochs 51-120
        else:
            return 3, None  # Phase 3: epochs 121-200

    def train_epoch_phase1(self, dataloader, epoch):
        """Phase 1: Pre-training, flat terrain only"""
        self.G.train()
        total_loss = 0

        for batch in tqdm(dataloader, desc=f"Phase 1 - Epoch {epoch}"):
            t1 = batch["t1"].to(self.device)
            fake = self.G(t1)

            # Simplified loss: only rule consistency
            rule_maps = torch.rand(t1.size(0), 8, 512, 512).to(self.device)
            rule_ref = torch.rand(t1.size(0), 1, 512, 512).to(self.device)
            loss = self.L_geo(fake, rule_maps, rule_ref)

            self.opt_G.zero_grad()
            loss.backward()
            self.opt_G.step()
            total_loss += loss.item()

        return total_loss / len(dataloader)

    def train_epoch_phase2(self, dataloader, epoch, lr_weight):
        """Phase 2: Fine-tune 1, rule weights increase linearly"""
        self.G.train()
        self.D.train()
        total_loss_G = 0
        total_loss_D = 0

        for batch in tqdm(dataloader, desc=f"Phase 2 - Epoch {epoch}"):
            t1 = batch["t1"].to(self.device)
            t2 = batch["t2"].to(self.device)
            fake = self.G(t1)

            # Train discriminator
            real_validity = self.D(t2)
            fake_validity = self.D(fake.detach())
            loss_D = self.L_D(real_validity, fake_validity)

            self.opt_D.zero_grad()
            loss_D.backward()
            self.opt_D.step()
            total_loss_D += loss_D.item()

            # Train generator
            fake_validity = self.D(fake)
            loss_adv, _ = self.L_adv(t2, fake, self.D)

            rule_maps = torch.rand(t1.size(0), 8, 512, 512).to(self.device)
            rule_ref = torch.rand(t1.size(0), 1, 512, 512).to(self.device)
            loss_geo = self.L_geo(fake, rule_maps, rule_ref)
            loss_pe = self.L_pe(fake, t2)

            geo_weight = self.config["loss_weights"]["geo"] * (0.5 + 0.5 * lr_weight)
            loss_G = self.config["loss_weights"]["adv"] * loss_adv + \
                     geo_weight * loss_geo + \
                     self.config["loss_weights"]["pe"] * loss_pe

            self.opt_G.zero_grad()
            loss_G.backward()
            self.opt_G.step()
            total_loss_G += loss_G.item()

        return total_loss_G / len(dataloader), total_loss_D / len(dataloader)

    def train_epoch_phase3(self, dataloader, epoch):
        """Phase 3: Fine-tune 2, dynamic rule weights activated"""
        self.G.train()
        self.D.train()
        total_loss_G = 0
        total_loss_D = 0

        for batch in tqdm(dataloader, desc=f"Phase 3 - Epoch {epoch}"):
            t1 = batch["t1"].to(self.device)
            t2 = batch["t2"].to(self.device)
            fake = self.G(t1)

            # Train discriminator
            for _ in range(self.config["wgan"]["n_critic"]):
                real_validity = self.D(t2)
                fake_validity = self.D(fake.detach())
                loss_D = self.L_D(real_validity, fake_validity)

                self.opt_D.zero_grad()
                loss_D.backward()
                self.opt_D.step()
                total_loss_D += loss_D.item()

            # Train generator with dynamic rule weights
            fake_validity = self.D(fake)
            loss_adv, _ = self.L_adv(t2, fake, self.D)

            rule_maps = torch.rand(t1.size(0), 8, 512, 512).to(self.device)
            rule_ref = torch.rand(t1.size(0), 1, 512, 512).to(self.device)

            # Compute dynamic weights
            F_img = self.D.features(fake).view(fake.size(0), -1)
            F_r = rule_maps.mean(dim=(2, 3))
            d_k = 512
            dynamic_weights = torch.softmax(F_img @ F_r.T / (d_k ** 0.5), dim=-1)

            loss_geo = self.L_geo(fake, rule_maps, rule_ref, dynamic_weights)
            loss_pe = self.L_pe(fake, t2)

            loss_G = self.config["loss_weights"]["adv"] * loss_adv + \
                     self.config["loss_weights"]["geo"] * loss_geo + \
                     self.config["loss_weights"]["pe"] * loss_pe

            self.opt_G.zero_grad()
            loss_G.backward()
            self.opt_G.step()
            total_loss_G += loss_G.item()

        return total_loss_G / len(dataloader), total_loss_D / len(dataloader)

    def train(self, train_loader, epochs=200):
        """Main training loop with phased strategy (Table 4)"""
        for epoch in range(1, epochs + 1):
            phase, lr_weight = self.get_phase(epoch)

            if phase == 1:
                loss_G = self.train_epoch_phase1(train_loader, epoch)
                print(f"Epoch {epoch}: Phase 1, G_loss={loss_G:.4f}")
            elif phase == 2:
                loss_G, loss_D = self.train_epoch_phase2(train_loader, epoch, lr_weight)
                print(f"Epoch {epoch}: Phase 2, G_loss={loss_G:.4f}, D_loss={loss_D:.4f}, lr_weight={lr_weight:.3f}")
            else:
                loss_G, loss_D = self.train_epoch_phase3(train_loader, epoch)
                print(f"Epoch {epoch}: Phase 3, G_loss={loss_G:.4f}, D_loss={loss_D:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="SECOND")
    parser.add_argument("--labeled_ratio", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)

    train_loader, _, _ = create_dataloaders(config, args.seed, args.labeled_ratio)

    generator = get_generator().to(device)
    discriminator = get_discriminator().to(device)

    trainer = PhasedTrainer(generator, discriminator, config, device)
    trainer.train(train_loader, epochs=config["training"]["epochs"])


if __name__ == "__main__":
    main()