import os
import sys
import argparse
import torch
import numpy as np
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.generator import get_generator
from data.dataset import create_dataloaders


def compute_metrics(pred, target):
    pred_flat = pred.flatten()
    target_flat = target.flatten()

    TP = np.sum((pred_flat == 1) & (target_flat == 1))
    FP = np.sum((pred_flat == 1) & (target_flat == 0))
    FN = np.sum((pred_flat == 0) & (target_flat == 1))
    TN = np.sum((pred_flat == 0) & (target_flat == 0))

    P = TP / (TP + FP + 1e-8) * 100
    R = TP / (TP + FN + 1e-8) * 100
    OA = (TP + TN) / (TP + FN + FP + TN + 1e-8) * 100
    F1 = 2 * P * R / (P + R + 1e-8)
    IoU = TP / (TP + FN + FP + 1e-8) * 100

    return {"P": P, "R": R, "OA": OA, "F1": F1, "IoU": IoU}


def evaluate(generator, dataloader, device):
    """Evaluate model on dataset"""
    generator.eval()

    all_metrics = {"P": [], "R": [], "OA": [], "F1": [], "IoU": []}

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            t1 = batch["t1"].to(device)
            t2 = batch["t2"].to(device)
            mask = batch["mask"].to(device).cpu().numpy()

            fake = generator(t1)
            change_map = torch.abs(t2 - fake).mean(dim=1)
            pred = (change_map > 0.5).float().cpu().numpy()

            for i in range(pred.shape[0]):
                metrics = compute_metrics(pred[i], mask[i])
                for k, v in metrics.items():
                    all_metrics[k].append(v)

    results = {k: (np.mean(v), np.std(v)) for k, v in all_metrics.items()}
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="SECOND")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    import yaml
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_loader = create_dataloaders(config, args.seed, labeled_ratio=1.0)

    generator = get_generator().to(device)
    generator.load_state_dict(torch.load(args.checkpoint, map_location=device))

    results = evaluate(generator, test_loader, device)

    print("\n" + "=" * 50)
    print(f"Evaluation Results on {args.dataset}")
    print("=" * 50)
    for metric, (mean, std) in results.items():
        print(f"{metric}: {mean:.2f} ± {std:.2f}%")


if __name__ == "__main__":
    main()