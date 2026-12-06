import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch


def select_samples(rows):
    metric = 'partial_plus_flow_missing_vs_gt'
    ordered = sorted(rows, key=lambda row: row['metrics'][metric]['recall'])
    lowest = ordered[:10]
    excluded = {row['sample_id'] for row in lowest}
    middle = []
    for quantile in (0.40, 0.45, 0.50, 0.55, 0.60):
        candidate = ordered[round(quantile * (len(ordered) - 1))]
        if candidate['sample_id'] not in excluded:
            middle.append(candidate)
            excluded.add(candidate['sample_id'])
    return lowest, middle


def render_group(name, rows, row_lookup, data, predictions, device, threshold, output):
    projections = ((0, 1, 'X-Y'), (0, 2, 'X-Z'), (1, 2, 'Y-Z'))
    figure, axes = plt.subplots(len(rows), 3, figsize=(11, max(3, len(rows) * 2.7)), squeeze=False)
    details = []
    with torch.inference_mode():
        for row_index, report_row in enumerate(rows):
            sample_id = report_row['sample_id']
            index = row_lookup[sample_id]
            gt = data['gt'][index:index + 1].to(device)
            complete = predictions['complete'][index:index + 1].to(device)
            distances = torch.cdist(gt, complete).square().amin(dim=2)[0]
            uncovered = distances >= threshold
            recall = float((~uncovered).float().mean().item())
            expected_recall = report_row['metrics']['partial_plus_flow_missing_vs_gt']['recall']
            if abs(recall - expected_recall) > 1e-6:
                raise ValueError(f'Recall mismatch for sample ID {sample_id}')
            points = gt[0].cpu().numpy()
            mask = uncovered.cpu().numpy()
            uncovered_count = int(mask.sum())
            details.append({
                'sample_id': sample_id,
                'full_completion_recall': recall,
                'uncovered_gt_points': uncovered_count,
                'gt_points': int(points.shape[0]),
            })

            for column, (x_axis, y_axis, label) in enumerate(projections):
                axis = axes[row_index, column]
                axis.scatter(points[~mask, x_axis], points[~mask, y_axis],
                             s=1.2, c='#aeb8bf', alpha=0.55, linewidths=0)
                axis.scatter(points[mask, x_axis], points[mask, y_axis],
                             s=4.0, c='#d83b36', alpha=0.9, linewidths=0)
                axis.set_aspect('equal', adjustable='datalim')
                axis.axis('off')
                if row_index == 0:
                    axis.set_title(label, fontsize=10)
            axes[row_index, 0].text(
                -0.02, 0.5,
                f"ID {sample_id}\nR {recall:.3f}\nmiss {uncovered_count}",
                transform=axes[row_index, 0].transAxes,
                ha='right', va='center', fontsize=8,
            )

    figure.suptitle(f'{name}: uncovered GT points in red', fontsize=13)
    figure.tight_layout(rect=(0.06, 0, 1, 0.99))
    figure.savefig(output, dpi=160, bbox_inches='tight')
    plt.close(figure)
    return details


def main():
    parser = argparse.ArgumentParser(description='Visualize uncovered GT points for selected completion samples')
    parser.add_argument('--data', required=True)
    parser.add_argument('--predictions', required=True)
    parser.add_argument('--diagnostic', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        parser.error('visualization mask calculation requires CUDA')
    torch.cuda.set_device(device)
    data = torch.load(args.data, map_location='cpu', weights_only=True, mmap=True)
    predictions = torch.load(args.predictions, map_location='cpu', weights_only=True, mmap=True)
    diagnostic = json.loads(Path(args.diagnostic).read_text())
    if diagnostic['samples'] != 512 or len(data['indices']) != 512:
        parser.error('expected the fixed 512-sample diagnostic and dataset')
    if not torch.equal(predictions['complete'][:, :data['partial'].shape[1]], data['partial']):
        parser.error('prediction cache does not match the dataset order')

    ids = [int(value) for value in data['indices'].tolist()]
    row_lookup = {sample_id: index for index, sample_id in enumerate(ids)}
    if len(row_lookup) != 512:
        parser.error('dataset sample IDs are not unique')
    lowest, middle = select_samples(diagnostic['per_sample'])
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    threshold = diagnostic['fscore_squared_distance_threshold']
    selected = {
        'lowest_recall_10': render_group(
            'Lowest Recall 10', lowest, row_lookup, data, predictions, device,
            threshold, output_dir / 'plane_uncovered_lowest10.png'),
        'middle_recall_5': render_group(
            'Middle Recall 5', middle, row_lookup, data, predictions, device,
            threshold, output_dir / 'plane_uncovered_middle5.png'),
    }
    report_path = output_dir / 'plane_uncovered_visual_samples.json'
    report_path.write_text(json.dumps({
        'device': str(device),
        'uncovered_rule': 'squared nearest-neighbor distance >= threshold',
        'fscore_squared_distance_threshold': threshold,
        'selected': selected,
    }, indent=2) + '\n')
    print(json.dumps({
        'selected': selected,
        'images': [
            str(output_dir / 'plane_uncovered_lowest10.png'),
            str(output_dir / 'plane_uncovered_middle5.png'),
        ],
        'sample_report': str(report_path),
    }, indent=2), flush=True)


if __name__ == '__main__':
    main()