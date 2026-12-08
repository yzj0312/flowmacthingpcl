import argparse
import json
from pathlib import Path

import torch

from metrics.vipc import FSCORE_THRESHOLD, metrics_from_distances, squared_distances
from models.latent_completion import MissingRegionAutoencoder, extract_missing_region


def pair_metrics(prediction, target, threshold, batch_size):
    values = []
    with torch.inference_mode():
        for start in range(0, prediction.shape[0], batch_size):
            pred = prediction[start:start + batch_size]
            truth = target[start:start + batch_size]
            distances = squared_distances(pred, truth)
            metrics = metrics_from_distances(distances.amin(dim=2), distances.amin(dim=1), threshold)
            values.extend(dict(zip(metrics, row))
                          for row in torch.stack(tuple(metrics.values()), dim=1).tolist())
    return values


def main():
    parser = argparse.ArgumentParser(description='Compare point-cloud completion stages on a fixed test subset')
    parser.add_argument('--data', required=True)
    parser.add_argument('--predictions', required=True)
    parser.add_argument('--ae-checkpoint', required=True)
    parser.add_argument('--flow-report', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--fscore-threshold', type=float, default=FSCORE_THRESHOLD)
    parser.add_argument('--missing-threshold', type=float, default=0.03)
    parser.add_argument('--missing-points', type=int, default=1024)
    args = parser.parse_args()
    if args.batch_size < 1 or args.limit is not None and args.limit < 1:
        parser.error('batch-size and limit must be positive')
    device = torch.device(args.device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        parser.error('this diagnostic requires a CUDA device')
    torch.cuda.set_device(device)

    data = torch.load(args.data, map_location='cpu', weights_only=True, mmap=True)
    predictions = torch.load(args.predictions, map_location='cpu', weights_only=True, mmap=True)
    flow_report = json.loads(Path(args.flow_report).read_text())
    if len(data['indices']) != 512 or len(predictions['missing']) != 512:
        parser.error('expected the fixed 512-sample evaluation set and prediction cache')
    if (flow_report.get('stage') != 'flow' or flow_report.get('checkpoint') != 'plane_flow.pt'
            or flow_report.get('checkpoint_epoch') != 100
            or flow_report.get('sampling_steps') != 32
            or flow_report.get('samples') != 512
            or Path(flow_report.get('dataset', '')).name != Path(args.data).name):
        parser.error('flow report does not match the expected checkpoint, dataset, and 32-step run')
    ids = data['indices'].tolist()
    if len(set(ids)) != 512:
        parser.error('sample IDs are not unique')

    partial_points = data['partial'].shape[1]
    if not torch.equal(predictions['complete'][:, :partial_points], data['partial']):
        parser.error('prediction cache partial prefix does not exactly match the dataset order')
    if not torch.equal(predictions['complete'][:, partial_points:], predictions['missing']):
        parser.error('prediction cache complete suffix does not match its missing cloud')

    count = min(args.limit or 512, 512)
    partial = data['partial'][:count]
    gt = data['gt'][:count]
    flow_missing = predictions['missing'][:count]
    flow_complete = predictions['complete'][:count]
    true_missing = extract_missing_region(
        gt, partial, threshold=args.missing_threshold,
        count=args.missing_points)

    ae_checkpoint = torch.load(args.ae_checkpoint, map_location='cpu', weights_only=True)
    if ae_checkpoint.get('stage') != 'ae' or ae_checkpoint.get('epoch') != 99:
        parser.error('expected the plane_ae.pt epoch-99 checkpoint')
    autoencoder = MissingRegionAutoencoder().to(device)
    autoencoder.load_state_dict(ae_checkpoint['model'])
    autoencoder.eval()
    target_on_device = true_missing.to(device)
    with torch.inference_mode():
        ae_missing = torch.cat([
            autoencoder(target_on_device[start:start + args.batch_size])
            for start in range(0, count, args.batch_size)
        ])

    partial = partial.to(device)
    gt = gt.to(device)
    flow_missing = flow_missing.to(device)
    flow_complete = flow_complete.to(device)
    true_missing = target_on_device
    comparisons = {
        'partial_only_vs_gt': (partial, gt),
        'partial_plus_true_missing_vs_gt': (torch.cat((partial, true_missing), dim=1), gt),
        'ae_reconstruction_vs_true_missing': (ae_missing, true_missing),
        'flow_missing_vs_true_missing': (flow_missing, true_missing),
        'flow_missing_vs_full_gt': (flow_missing, gt),
        'partial_plus_ae_reconstruction_vs_gt': (torch.cat((partial, ae_missing), dim=1), gt),
        'partial_plus_flow_missing_vs_gt': (flow_complete, gt),
    }
    per_sample = {
        name: pair_metrics(prediction, target, args.fscore_threshold, args.batch_size)
        for name, (prediction, target) in comparisons.items()
    }
    metric_names = ('cd_l2', 'precision', 'recall', 'f_score')
    overall_means = {
        name: {metric: sum(row[metric] for row in rows) / count for metric in metric_names}
        for name, rows in per_sample.items()
    }

    if count == 512:
        expected = flow_report['metrics']
        observed = overall_means['partial_plus_flow_missing_vs_gt']
        # The fixed historical flow report stored the two-direction average.
        cached_threshold = flow_report.get('fscore_squared_distance_threshold', FSCORE_THRESHOLD)
        if args.fscore_threshold != cached_threshold:
            parser.error('F-score threshold differs from the cached flow report')
        for metric in metric_names:
            value = observed[metric] / 2 if metric == 'cd_l2' else observed[metric]
            if abs(value - expected[metric]) > 1e-5:
                parser.error(f'cached predictions do not reproduce the flow report metric: {metric}')

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        'protocol': 'completion diagnostic on fixed airplane subset',
        'cd_l2_reduction': 'sum of directional means, unscaled',
        'device': str(device),
        'samples': count,
        'sample_ids': ids[:count],
        'flow_checkpoint': flow_report['checkpoint'],
        'flow_checkpoint_epoch': flow_report['checkpoint_epoch'],
        'sampling_steps': flow_report['sampling_steps'],
        'ae_checkpoint': Path(args.ae_checkpoint).name,
        'ae_checkpoint_epoch': ae_checkpoint['epoch'],
        'fscore_squared_distance_threshold': args.fscore_threshold,
        'missing_region_threshold': args.missing_threshold,
        'missing_region_points': args.missing_points,
        'partial_points': partial_points,
        'complete_prediction_points': flow_complete.shape[1],
        'gt_points': gt.shape[1],
        'prediction_cache_order_verified': True,
        'overall_means': overall_means,
        'per_sample': [
            {
                'sample_id': ids[index],
                'metrics': {name: rows[index] for name, rows in per_sample.items()},
            }
            for index in range(count)
        ],
    }
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({
        'samples': count,
        'device': str(device),
        'prediction_cache_order_verified': True,
        'overall_means': overall_means,
        'output': str(output),
    }, indent=2), flush=True)


if __name__ == '__main__':
    main()
