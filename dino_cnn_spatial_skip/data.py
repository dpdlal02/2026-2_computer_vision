import csv
import io
import random
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def read_rows(root, split):
    with (Path(root) / f'{split}.csv').open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def jpeg(image, quality):
    if quality is None:
        return image
    with io.BytesIO() as buf:
        image.save(buf, 'JPEG', quality=int(quality), subsampling=2)
        buf.seek(0)
        return Image.open(buf).convert('RGB').copy()


class CasiaDataset(Dataset):
    def __init__(self, config, split, quality=None):
        self.c, self.root, self.split, self.quality = config, Path(config['data_root']), split, quality
        self.rows = [r for r in read_rows(self.root, split) if r['manipulation_type'] in config['types']]
        if not self.rows:
            raise ValueError(f'Empty split: {split}')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        with Image.open(self.root / row['processed_image']) as im:
            image = im.convert('RGB')
        arrays = []
        for key in ('processed_mask', 'processed_valid'):
            with Image.open(self.root / row[key]) as im:
                arr = np.array(im)
            if arr.ndim != 2 or not np.isin(arr, [0, 1]).all():
                raise ValueError(f'{key} must be single-channel 0/1: {row[key]}')
            arrays.append(arr.astype(np.float32))
        mask, valid = arrays
        size = self.c['image_size']
        if image.size != (size, size) or mask.shape != (size, size) or valid.shape != mask.shape:
            raise ValueError('Use matching preprocessed resolution; do not resize masks independently')
        if not valid.any() or (mask > valid).any():
            raise ValueError('Invalid valid mask or positive GT in padding')
        q = self.quality
        if self.split == 'train' and random.random() < self.c['train_jpeg_probability']:
            q = random.randint(self.c['train_jpeg_min'], self.c['train_jpeg_max'])
        image = np.asarray(jpeg(image, q), dtype=np.float32) / 255.0
        if self.split == 'train' and self.c['augment']:
            image, mask, valid = train_geometry(image, mask, valid)
        image = (image - np.array(self.c['mean'])) / np.array(self.c['std'])
        return (torch.from_numpy(image.transpose(2, 0, 1).copy()).float(),
                torch.from_numpy(mask.copy())[None], torch.from_numpy(valid.copy())[None],
                row['manipulation_type'], row['filename'])


def train_geometry(image, mask, valid):
    k = random.randrange(4)
    arrays = [np.rot90(a, k, axes=(0, 1)) for a in (image, mask, valid)]
    if random.random() < .5:
        arrays = [np.flip(a, axis=1) for a in arrays]
    return arrays

