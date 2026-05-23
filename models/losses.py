import torch
import torch.nn as nn
import torch.nn.functional as F


class GeospatialConsistencyLoss(nn.Module):

    def __init__(self, lambda1=0.5, lambda2=0.5):
        super().__init__()
        self.lambda1 = lambda1
        self.lambda2 = lambda2

    def _hard_constraint_loss(self, rule_maps, threshold=0.5):
        """L_hard = (1/N) * Σ 1[v_i > 0] * v_i"""
        violation = torch.relu(rule_maps - threshold)
        mask = (violation > 0).float()
        return (mask * violation).mean()

    def _soft_constraint_loss(self, rule_maps, dynamic_weights=None):
        """L_soft = -Σ w_i * log(p_i)"""
        p_i = rule_maps.mean(dim=(2, 3))
        if dynamic_weights is not None:
            return -torch.sum(dynamic_weights * torch.log(p_i + 1e-8), dim=1).mean()
        else:
            return -torch.sum(torch.log(p_i + 1e-8), dim=1).mean()

    def _topology_loss(self, pred_change, rule_ref):
        moran_pred = self._compute_moran(pred_change)
        moran_ref = self._compute_moran(rule_ref)
        return ((moran_pred - moran_ref) ** 2).mean()

    def _compute_moran(self, x):
        B = x.size(0)
        x_flat = x.view(B, -1)
        mu = x_flat.mean(dim=1, keepdim=True)
        H, W = x.size(2), x.size(3)
        N = H * W
        W_sum = 4 * N - 2 * (H + W)

        x_centered = x_flat - mu
        x_centered_2d = x_centered.view(B, H, W)

        kernel = torch.tensor([[0, 1, 0], [1, 0, 1], [0, 1, 0]], device=x.device, dtype=x.dtype)
        kernel = kernel.view(1, 1, 3, 3)
        neighbor_sum = F.conv2d(x_centered_2d.unsqueeze(1), kernel, padding=1).squeeze(1)
        neighbor_sum_flat = neighbor_sum.view(B, -1)

        numerator = (x_centered * neighbor_sum_flat).sum(dim=1)
        denominator = (x_centered ** 2).sum(dim=1) + 1e-8
        I = (N / W_sum) * numerator / denominator
        return I

    def forward(self, pred_change, rule_maps, rule_ref, dynamic_weights=None, lambda_rule=1.0, lambda_topo=1.0):
        L_rule = self._hard_constraint_loss(rule_maps) + self._soft_constraint_loss(rule_maps, dynamic_weights)
        L_topo = self._topology_loss(pred_change, rule_ref)
        return self.lambda1 * L_rule + self.lambda2 * L_topo


class WGAN_GPLoss(nn.Module):

    def __init__(self, lambda_gp=10):
        super().__init__()
        self.lambda_gp = lambda_gp

    def forward(self, real_imgs, fake_imgs, discriminator, category_labels=None):
        real_validity = discriminator(real_imgs, category_labels)
        fake_validity = discriminator(fake_imgs, category_labels)

        gp = self._gradient_penalty(real_imgs, fake_imgs, discriminator, category_labels)

        return fake_validity.mean() - real_validity.mean() + self.lambda_gp * gp

    def _gradient_penalty(self, real, fake, discriminator, labels):
        B = real.size(0)
        alpha = torch.rand(B, 1, 1, 1, device=real.device)
        interpolated = alpha * real + (1 - alpha) * fake
        interpolated.requires_grad_(True)

        d_interpolated = discriminator(interpolated, labels)

        grad = torch.autograd.grad(
            outputs=d_interpolated,
            inputs=interpolated,
            grad_outputs=torch.ones_like(d_interpolated),
            create_graph=True,
            retain_graph=True
        )[0]

        grad_norm = grad.view(B, -1).norm(2, dim=1)
        return ((grad_norm - 1) ** 2).mean()


class PerceptualLoss(nn.Module):

    def __init__(self, layer_weights=None):
        super().__init__()
        import torchvision.models as models
        vgg = models.vgg16(pretrained=True).features.eval()
        for param in vgg.parameters():
            param.requires_grad = False

        self.layers = nn.ModuleList([
            vgg[:4],  # 64 channels
            vgg[4:9],  # 128 channels
            vgg[9:16],  # 256 channels
            vgg[16:23]  # 512 channels
        ])
        self.layer_weights = layer_weights if layer_weights else [1.0, 1.0, 1.0, 1.0]

    def forward(self, fake, real):
        loss = 0
        fake_feat = fake
        real_feat = real

        for layer, weight in zip(self.layers, self.layer_weights):
            fake_feat = layer(fake_feat)
            real_feat = layer(real_feat)
            C, H, W = fake_feat.shape[1], fake_feat.shape[2], fake_feat.shape[3]
            loss += weight * F.mse_loss(fake_feat, real_feat) / (C * H * W)

        return loss


class DiscriminatorLoss(nn.Module):

    def forward(self, real_validity, fake_validity):
        return -0.5 * (torch.log(real_validity + 1e-8).mean() +
                       torch.log(1 - fake_validity + 1e-8).mean())


def get_losses():
    """Return all loss components"""
    return {
        "L_adv": WGAN_GPLoss(lambda_gp=10),
        "L_geo": GeospatialConsistencyLoss(),
        "L_pe": PerceptualLoss(),
        "L_D": DiscriminatorLoss()
    }