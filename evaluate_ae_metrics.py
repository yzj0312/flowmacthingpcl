import argparse
import json
from pathlib import Path

import torch

from models.latent_completion import MissingRegionAutoencoder


def main():
    parser = argparse.ArgumentParser(description='Evaluate missing-region autoencoder metrics')
    parser.add_argument('--data', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--emd-samples', type=int, default=32)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if args.batch_size < 1 or args.emd_samples < 0:
        parser.error('batch-size must be positive and emd-samples must be nonnegative')

    device = torch.device(args.device)
    data = torch.load(args.data, map_location='cpu', weights_only=True, mmap=True)
    if 'missing' not in data or not torch.is_tensor(data['missing']):
        parser.error('data must contain a missing tensor')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model = MissingRegionAutoencoder().to(device)
    model.load_state_dict(checkpoint['model'])
    model.eval()

    count = data['missing'].shape[0]
    if args.limit is not None:
        count = min(count, args.limit)
    if count < 1:
        parser.error('no samples to evaluate')

    names = ('cd_l2', 'cd_root', 'cd_t', 'dcd', 'precision', 'recall', 'f_score')
    sums = torch.zeros(len(names), dtype=torch.float64, device=device)
    emd_predictions = []
    emd_targets = []

    with torch.inference_mode():
        for start in range(0, count, args.batch_size):
            target = data['missing'][start:start + args.batch_size].to(device)
            prediction = model(target)
            distances = torch.cdist(prediction, target).square()
            pred_dist, pred_idx = distances.min(dim=2)
            target_dist, target_idx = distances.min(dim=1)

            precision = (pred_dist < 0.001).float().mean(dim=1)
            recall = (target_dist < 0.001).float().mean(dim=1)
            f_score = 2 * precision * recall / (precision + recall).clamp_min(1e-12)

            assigned_to_target = torch.zeros_like(target_dist)
            assigned_to_target.scatter_add_(1, pred_idx, torch.ones_like(pred_idx, dtype=torch.float32))
            pred_weight = assigned_to_target.gather(1, pred_idx).clamp_min(1e-6).reciprocal()
            assigned_to_pred = torch.zeros_like(pred_dist)
            assigned_to_pred.scatter_add_(1, target_idx, torch.ones_like(target_idx, dtype=torch.float32))
            target_weight = assigned_to_pred.gather(1, target_idx).clamp_min(1e-6).reciprocal()
            dcd = ((1 - torch.exp(-target_dist * 1000) * target_weight).mean(dim=1)
                   + (1 - torch.exp(-pred_dist * 1000) * pred_weight).mean(dim=1)) / 2

            values = torch.stack((
                (pred_dist.mean(dim=1) + target_dist.mean(dim=1)) / 2,
                (pred_dist.sqrt().mean(dim=1) + target_dist.sqrt().mean(dim=1)) / 2,
                pred_dist.mean(dim=1) + target_dist.mean(dim=1),
                dcd,
                precision,
                recall,
                f_score,
            ), dim=1)
            sums += values.sum(dim=0).double()

            remaining_emd = max(0, args.emd_samples - len(emd_predictions))
            if remaining_emd:
                take = min(remaining_emd, target.shape[0])
                emd_predictions.append(prediction[:take].cpu())
                emd_targets.append(target[:take].cpu())

            completed = min(start + target.shape[0], count)
            if completed % 1000 < args.batch_size or completed == count:
                print(f'progress={completed}/{count}', flush=True)

    report = {
        'stage': checkpoint.get('stage'),
        'checkpoint_epoch': checkpoint.get('epoch'),
        'dataset': str(Path(args.data)),
        'samples': count,
        'device': str(device),
        'fscore_squared_distance_threshold': 0.001,
        'metrics': {name: float(value) for name, value in zip(names, (sums / count).cpu())},
        'emd_samples': 0,
    }

    emd_count = min(args.emd_samples, count)
    if emd_count:
        try:
            from metrics.EMD.emd_module import emdModule

            torch.cuda.set_device(device)
            emd_metric = emdModule().to(device)
            predictions = torch.cat(emd_predictions).to(device)
            targets = torch.cat(emd_targets).to(device)
            emd_values = []
            with torch.inference_mode():
                for index in range(emd_count):
                    distance, _ = emd_metric(predictions[index:index + 1], targets[index:index + 1], 0.05, 3000)
                    emd_values.append(distance.sqrt().mean().item())
            report['emd_samples'] = emd_count
            report['metrics']['emd'] = sum(emd_values) / len(emd_values)
        except Exception as error:
            report['emd_error'] = f'{type(error).__name__}: {error}'

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()