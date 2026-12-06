import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.latent_completion import extract_missing_region
from utils.ViPCdataloader import ViPCDataLoader


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--status', choices=('train', 'test'), default='train')
    parser.add_argument('--limit', type=int, default=None)
    args = parser.parse_args()

    dataset_root = '/data16t/yzj/datasets/ShapeNetViPC-extract/ShapeNetViPC-Dataset'
    list_file = f'{args.status}_list.txt'
    dataset = ViPCDataLoader(list_file, data_path=dataset_root, status=args.status,
                             pc_input_num=3500, view_align=False, category='plane')

    loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=4,
                        prefetch_factor=2)
    images, gts, partials = [], [], []
    count = 0
    for image, gt, partial in tqdm(loader):
        take = len(image) if args.limit is None else min(len(image), args.limit - count)
        if take <= 0:
            break
        images.append(image[:take].cpu())
        gts.append(gt[:take].cpu())
        partials.append(partial[:take].cpu())
        count += take
        if args.limit is not None and count >= args.limit:
            break

    output = Path('/data16t/yzj/outputs/latent_completion')
    output.mkdir(parents=True, exist_ok=True)
    image = torch.cat(images)
    gt = torch.cat(gts)
    partial = torch.cat(partials)
    missing = extract_missing_region(gt, partial, threshold=0.03, count=1024, batch_size=8)

    path = output / f'plane_{args.status}.pt'
    torch.save({'image': image, 'gt': gt, 'partial': partial, 'missing': missing}, path)
    print(path)


if __name__ == '__main__':
    main()
