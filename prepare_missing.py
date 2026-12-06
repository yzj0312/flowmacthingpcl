import argparse
from pathlib import Path

import torch

from models.latent_completion import extract_missing_region


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input')
    parser.add_argument('output')
    parser.add_argument('--batch-size', type=int, default=8)
    args = parser.parse_args()

    data = torch.load(args.input, map_location='cpu', weights_only=True)
    if 'missing' not in data:
        print('extracting missing regions', flush=True)
        data['missing'] = extract_missing_region(
            data['gt'], data['partial'], threshold=0.03, count=1024,
            batch_size=args.batch_size)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, output)
    print(output, flush=True)


if __name__ == '__main__':
    main()
