"""Evaluate full-cloud completion on the eight seen ShapeNet-ViPC categories."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re


SEEN = {
    '02691156': 'Airplane',
    '02933112': 'Cabinet',
    '02958343': 'Car',
    '03001627': 'Chair',
    '03636649': 'Lamp',
    '04256520': 'Sofa',
    '04379243': 'Table',
    '04530566': 'Watercraft',
}
SAMPLE_ID = re.compile(r'[0-9]{8}/[a-zA-Z0-9-]+/(?:0[0-9]|1[0-9]|2[0-3])')


def read_split(path):
    contents = path.read_bytes()
    samples = contents.decode().splitlines()
    for line, sample in enumerate(samples, 1):
        if not SAMPLE_ID.fullmatch(sample):
            raise ValueError(f'{path}:{line}: invalid category/object/view ID')
    if len(samples) != len(set(samples)):
        raise ValueError(f'{path}: duplicate category/object/view IDs')
    return samples, hashlib.sha256(contents).hexdigest()


def audit_split(train_list, test_list):
    train, train_hash = read_split(train_list)
    test, test_hash = read_split(test_list)
    seen_test = [sample for sample in test if sample.split('/')[0] in SEEN]
    test_counts = Counter(sample.split('/')[0] for sample in seen_test)
    train_objects = {sample.rsplit('/', 1)[0] for sample in train}
    test_objects = {sample.rsplit('/', 1)[0] for sample in seen_test}
    train_counts = Counter(obj.split('/')[0] for obj in train_objects)
    object_counts = Counter(obj.split('/')[0] for obj in test_objects)
    return seen_test, {
        'train_list_sha256': train_hash,
        'test_list_sha256': test_hash,
        'overlapping_test_samples': len(set(train).intersection(seen_test)),
        'overlapping_test_objects': len(train_objects & test_objects),
        'categories': {
            name: {
                'train_objects': train_counts[category],
                'test_objects': object_counts[category],
                'test_samples': test_counts[category],
            }
            for category, name in SEEN.items()
        },
    }


def evaluate(args, samples):
    import torch
    from torch.utils.data import DataLoader
    from tqdm import tqdm

    from metrics.vipc import CD_TABLE_SCALE, FSCORE_THRESHOLD, POINTS
    from metrics.vipc import metrics_from_distances, squared_distances
    from models.condition_encoders import MultimodalConditionEncoder, fps_indices, index_points
    from models.latent_completion import LatentCompletion, MissingRegionAutoencoder
    from utils.ViPCdataloader import ViPCDataLoader

    def resample(points):
        if points.ndim != 3 or points.shape[1] < POINTS or points.shape[2] != 3:
            raise ValueError(f'Expected [B,N,3] clouds with N >= {POINTS}')
        if not torch.isfinite(points).all():
            raise ValueError('Point cloud contains non-finite coordinates')
        if points.shape[1] == POINTS:
            return points
        return index_points(points, fps_indices(points, POINTS, start_at_first=True))

    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if checkpoint.get('stage') != 'flow':
        raise ValueError('Expected a trained flow checkpoint')
    dino_repo = str(args.dino_repo) if args.dino_repo else 'facebookresearch/dinov2'
    dino_source = 'local' if args.dino_repo else 'github'
    backbone = torch.hub.load(dino_repo, 'dinov2_vits14', source=dino_source, pretrained=False)
    model = LatentCompletion(MissingRegionAutoencoder(),
                             condition_encoder=MultimodalConditionEncoder(image_backbone=backbone))
    model.load_state_dict(checkpoint['model'])
    model.to(device).eval()

    dataset = ViPCDataLoader(samples, args.dataset_root, 'test', view_seed=args.view_seed,
                             return_sample_id=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers,
                        drop_last=False)
    totals = {name: Counter() for name in SEEN.values()}
    noise_generator = torch.Generator()
    noise_shape = (model.autoencoder.encoder.latent_tokens, model.autoencoder.encoder.dim)
    with torch.inference_mode():
        for image, gt, partial, sample_ids in tqdm(loader, desc='Task 1'):
            partial = resample(partial.to(device))
            gt = resample(gt.to(device))
            noise_rows = []
            for sample in sample_ids:
                digest = hashlib.sha256(f'{args.noise_seed}:{sample}'.encode()).digest()
                noise_generator.manual_seed(int.from_bytes(digest[:8], 'big'))
                noise_rows.append(torch.randn(noise_shape, generator=noise_generator))
            noise = torch.stack(noise_rows).to(device)
            completion = model.sample(partial, image.to(device), steps=args.steps, noise=noise)
            prediction = resample(completion['complete'])
            distances = squared_distances(prediction, gt)
            metrics = metrics_from_distances(distances.amin(dim=2), distances.amin(dim=1))
            values = torch.stack(tuple(metrics.values()), dim=1).tolist()
            for sample, row in zip(sample_ids, values):
                total = totals[SEEN[sample.split('/')[0]]]
                total['samples'] += 1
                total.update(dict(zip(metrics, row)))

    per_category = {}
    for name, total in totals.items():
        count = total['samples']
        per_category[name] = {
            'samples': count,
            'cd_l2_x1000': total['cd_l2'] / count * CD_TABLE_SCALE,
            'f_score': total['f_score'] / count,
            'precision': total['precision'] / count,
            'recall': total['recall'] / count,
        }
    average = {
        metric: sum(row[metric] for row in per_category.values()) / len(SEEN)
        for metric in ('cd_l2_x1000', 'f_score', 'precision', 'recall')
    }
    return {
        'protocol': 'ShapeNet-ViPC seen completion',
        'points': POINTS,
        'normalization': 'GT centroid and unit radius, shared by partial and GT',
        'fps_start_index': 0,
        'aggregation': 'sample mean per category, unweighted mean of eight categories',
        'fscore_squared_distance_threshold': FSCORE_THRESHOLD,
        'samples': len(samples),
        'view_seed': args.view_seed,
        'noise_seed': args.noise_seed,
        'sampling_steps': args.steps,
        'checkpoint': str(args.checkpoint),
        'checkpoint_epoch': checkpoint.get('epoch'),
        'device': str(device),
        'avg': average,
        'per_category': per_category,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    repo = Path(__file__).resolve().parent
    parser.add_argument('--train-list', type=Path, default=repo / 'train_list.txt')
    parser.add_argument('--test-list', type=Path, default=repo / 'test_list.txt')
    parser.add_argument('--audit-split', action='store_true', help='Inspect split without loading data')
    # EGIInet's public evaluation uses the original view-pair test list.
    # GAPM describes an object-disjoint split, which requires separate manifests.
    parser.add_argument('--split-kind', choices=('object', 'view-pair'), default='view-pair')
    parser.add_argument('--dataset-root', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--dino-repo', type=Path, help='Use a local DINOv2 checkout')
    parser.add_argument('--output', type=Path, help='Write the benchmark report as JSON')
    parser.add_argument('--device')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--steps', type=int, default=32)
    parser.add_argument('--view-seed', type=int, default=0)
    parser.add_argument('--noise-seed', type=int, default=0)
    args = parser.parse_args()
    try:
        samples, split = audit_split(args.train_list, args.test_list)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.audit_split:
        print(json.dumps(split, indent=2))
        return
    if split['overlapping_test_samples']:
        parser.error('train and test contain identical sample IDs')
    if args.split_kind == 'object' and split['overlapping_test_objects']:
        parser.error(f"{split['overlapping_test_objects']} seen test objects also appear in training. "
                     'Supply object-disjoint manifests or explicitly select --split-kind view-pair.')
    if any(not row['train_objects'] or not row['test_samples'] for row in split['categories'].values()):
        parser.error('train and test lists must both cover all eight seen categories')
    if not args.dataset_root or not args.checkpoint or not args.output:
        parser.error('evaluation requires --dataset-root, --checkpoint and --output')
    if not args.dataset_root.is_dir() or not args.checkpoint.is_file():
        parser.error('dataset root or checkpoint is missing')
    if min(args.batch_size, args.steps) < 1 or args.workers < 0:
        parser.error('batch size and steps must be positive and workers must be non-negative')

    report = evaluate(args, samples)
    report['split_kind'] = args.split_kind
    report['split_audit'] = split
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print('Metric | Avg. | ' + ' | '.join(SEEN.values()))
    summary = [report['avg'], *report['per_category'].values()]
    for label, key in (('CD-L2 × 10³ ↓', 'cd_l2_x1000'), ('F-Score @ 0.001 ↑', 'f_score')):
        print(label + ' | ' + ' | '.join(f'{row[key]:.3f}' for row in summary))


if __name__ == '__main__':
    main()
