"""Model/data connection only. No training or evaluation loop."""
import argparse
from pathlib import Path
import torch
import yaml
from torch.utils.data import DataLoader
from data import CasiaDataset
from models import build_model


def make_loaders(config):
    return {split: DataLoader(CasiaDataset(config, split),
                             batch_size=config['batch_size'], shuffle=split == 'train',
                             num_workers=config['num_workers'])
            for split in ('train', 'val', 'test')}


def load_config(path='configs/dino_base.yaml'):
    with open(path, encoding='utf-8') as f:
        config = yaml.safe_load(f)
    assert config['batch_size'] > 0 and config['num_workers'] >= 0
    assert config['image_size'] > 0 and config['image_size'] % 14 == 0
    assert len(config['mean']) == len(config['std']) == 3 and min(config['std']) > 0
    assert 0 <= config['train_jpeg_probability'] <= 1
    assert 1 <= config['train_jpeg_min'] <= config['train_jpeg_max'] <= 100
    return config


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default=str(Path(__file__).parent/'configs/dino_base.yaml'))
    p.add_argument('--forward', action='store_true', help='Load pretrained DINOv2 and run one batch')
    args = p.parse_args()
    config = load_config(args.config)
    loaders = make_loaders(config)
    for split, loader in loaders.items():
        images, gt, valid, types, filenames = next(iter(loader))
        print(f'{split}: {len(loader.dataset)} samples, RGB={tuple(images.shape)}, '
              f'GT={tuple(gt.shape)}, valid={tuple(valid.shape)}')
    if args.forward:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = build_model(config).to(device).eval()
        images, gt, valid, _, _ = next(iter(loaders['val']))
        with torch.no_grad():
            logits = model(images.to(device))
        print('logits:', tuple(logits.shape), 'trainable parameters:',
              sum(p.numel() for p in model.parameters() if p.requires_grad))
        assert logits.shape == gt.shape == valid.shape


if __name__ == '__main__':
    main()
