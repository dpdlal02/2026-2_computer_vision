"""Offline structural/gradient tests; no DINO download and no real training data."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from torch import nn
import yaml
import csv
import numpy as np
from PIL import Image
from models import build_model
from metrics import masked_loss


class FakeBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.01))

    def forward(self, x):
        return x * self.scale


class FakeBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, 384, 14, stride=14)
        self.blocks = nn.ModuleList([FakeBlock() for _ in range(12)])

    def get_intermediate_layers(self, x, n, reshape=False, norm=True):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        outputs = []
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i in n:
                outputs.append(x)
        return outputs


def model_for(config):
    with patch('torch.hub.load', side_effect=lambda *a, **kw: FakeBackbone()):
        return build_model(config, pretrained=False)


class SkipTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.c = yaml.safe_load((Path(__file__).parent / 'configs/dino_skip_single.yaml').read_text())

    def test_single_matches_original_detail(self):
        original = model_for(dict(self.c, architecture='detail')).eval()
        single = model_for(self.c).eval()
        single.load_state_dict(original.state_dict(), strict=True)
        x = torch.randn(1, 3, 280, 280)
        with torch.no_grad():
            torch.testing.assert_close(single(x), original(x), rtol=0, atol=0)

    def test_shapes_gradients_and_round_trip(self):
        for stages in (1, 2):
            with self.subTest(stages=stages):
                c = dict(self.c, skip_stages=stages)
                model = model_for(c).train()
                self.assertFalse(model.backbone.training)
                self.assertTrue(all(not b.training for b in model.backbone.blocks[:8]))
                self.assertTrue(all(b.training for b in model.backbone.blocks[8:]))
                shapes = {}
                handles = [model.detail[i].register_forward_hook(
                    lambda m, a, o, i=i: shapes.update({i: tuple(o.shape)})) for i in (0, 1)]
                x = torch.randn(1, 3, 280, 280)
                y = torch.zeros(1, 1, 280, 280); y[:, :, 50:80, 60:90] = 1
                valid = torch.ones_like(y); valid[:, :, :14] = 0
                out = model(x)
                self.assertEqual(tuple(out.shape), (1, 1, 280, 280))
                self.assertEqual(shapes[0], (1, 32, 140, 140))
                self.assertEqual(shapes[1], (1, 64, 70, 70))
                masked_loss(out, y, valid, c).backward()
                self.assertTrue(all(p.grad is None for p in model.backbone.patch_embed.parameters()))
                self.assertTrue(all(b.scale.grad is None for b in model.backbone.blocks[:8]))
                self.assertTrue(all(b.scale.grad is not None for b in model.backbone.blocks[8:]))
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                    for p in model.parameters() if p.requires_grad))
                for handle in handles:
                    handle.remove()
                model.eval()
                with tempfile.TemporaryDirectory() as folder:
                    path = Path(folder) / 'best.pt'
                    torch.save(dict(config=c, model=model.state_dict()), path)
                    saved = torch.load(path, map_location='cpu', weights_only=True)
                    restored = model_for(saved['config']).eval()
                    restored.load_state_dict(saved['model'], strict=True)
                    with torch.no_grad():
                        torch.testing.assert_close(restored(x), model(x))

    def test_invalid_stage_rejected(self):
        for stage in (0, 3, True, 1.0):
            with self.assertRaises(ValueError):
                model_for(dict(self.c, skip_stages=stage))

    def test_training_and_evaluation_pipeline(self):
        from train import fit, batches, evaluate
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for split in ('train', 'val', 'test'):
                rows = []
                for i in range(2):
                    name = f'{split}_{i}'
                    rgb = np.random.default_rng(len(name) + i).integers(0, 255, (28, 28, 3), dtype=np.uint8)
                    mask = np.zeros((28, 28), dtype=np.uint8); mask[8:16, 8:16] = 1
                    valid = np.ones((28, 28), dtype=np.uint8)
                    for suffix, arr in [('rgb', rgb), ('mask', mask), ('valid', valid)]:
                        Image.fromarray(arr).save(root / f'{name}_{suffix}.png')
                    rows.append(dict(filename=name, group_id=name, image_sha256=name,
                                     manipulation_type=['Copy-Move', 'Splicing'][i],
                                     processed_image=f'{name}_rgb.png', processed_mask=f'{name}_mask.png',
                                     processed_valid=f'{name}_valid.png'))
                with (root / f'{split}.csv').open('w', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
            for stages in (1, 2):
                c = dict(self.c, skip_stages=stages, image_size=28, epochs=1, batch_size=2,
                         data_root=str(root), device='cpu', head_channels=8, detail_channels=4,
                         dino_weights=None)
                with patch('torch.hub.load', side_effect=lambda *a, **kw: FakeBackbone()):
                    checkpoint = fit(c, root / f'run{stages}')
                saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
                model = model_for(saved['config'])
                model.load_state_dict(saved['model'], strict=True)
                rows, losses = evaluate(model, batches(c, 'test'), torch.device('cpu'), c, [.3, .5], auc=True)
                self.assertEqual(len(rows[.5]), 2)
                self.assertTrue(np.isfinite(losses['total']))
                self.assertTrue(all(r['auroc'] is not None for r in rows[.5]))
                self.assertTrue((checkpoint.parent / 'parameter_counts.json').is_file())


if __name__ == '__main__':
    unittest.main()
