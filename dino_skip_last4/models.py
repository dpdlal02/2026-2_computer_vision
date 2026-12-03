"""Frozen DINOv2 ViT-S/14 + adapted SegFormer all-MLP decoder.

DINO intermediate features share the same resolution; this is not the full
SegFormer with its hierarchical MiT encoder. Forward returns logits.
"""
import os
from contextlib import nullcontext
from pathlib import Path
import certifi
import torch
from torch import nn
from torch.nn import functional as F


class SegFormerHead(nn.Module):
    """Linear projection per feature level, concatenate, fuse, classify."""
    def __init__(self, in_channels=384, channels=128, levels=4, dropout=0.1):
        super().__init__()
        if min(in_channels, channels, levels) < 1 or not 0 <= dropout < 1:
            raise ValueError('Invalid decoder dimensions or dropout')
        self.projections = nn.ModuleList([nn.Linear(in_channels, channels) for _ in range(levels)])
        # GroupNorm supports small batches. It replaces the original head's SyncBN.
        self.fuse = nn.Sequential(nn.Conv2d(channels*levels, channels, 1, bias=False),
                                  nn.GroupNorm(1, channels), nn.GELU(), nn.Dropout2d(dropout),
                                  nn.Conv2d(channels, 1, 1))

    def forward_features(self, features, grid_size):
        if len(features) != len(self.projections):
            raise ValueError('Feature count does not match decoder levels')
        gh, gw = grid_size
        maps = []
        for projection, tokens in zip(self.projections, features):
            if tokens.ndim != 3 or tokens.shape[1] != gh*gw:
                raise ValueError('Unexpected patch token shape')
            maps.append(projection(tokens).transpose(1, 2).reshape(tokens.shape[0], -1, gh, gw))
        return self.fuse[:-1](torch.cat(maps, 1))

    def forward(self, features, grid_size, output_size):
        return F.interpolate(self.fuse[-1](self.forward_features(features, grid_size)), output_size,
                             mode='bilinear', align_corners=False)


class DinoSegmenter(nn.Module):
    def __init__(self, channels=128, layers=(2, 5, 8, 11), dropout=0.1, repo=None, backbone=None,
                 weights=None, pretrained=True):
        super().__init__()
        if not layers or list(layers) != sorted(set(layers)) or any(i < 0 or i >= 12 for i in layers):
            raise ValueError('layers must be unique ascending block indices in [0, 11]')
        self.layers = tuple(layers)
        self.unfreeze_last_n = 0
        # Use an up-to-date CA bundle for Torch Hub's urllib HTTPS downloads.
        # Preserve explicitly configured CA bundles (e.g. organizational proxies).
        os.environ.setdefault('SSL_CERT_FILE', certifi.where())
        self.backbone = backbone if backbone is not None else torch.hub.load(
            repo or 'facebookresearch/dinov2', 'dinov2_vits14',
            source='local' if repo else 'github', pretrained=pretrained and weights is None)
        if backbone is None and pretrained and weights is not None:
            path = Path(weights).expanduser()
            if not path.is_absolute():
                path = Path(__file__).parent/path
            self.backbone.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
        self.backbone.requires_grad_(False)
        self.backbone.eval()
        self.head = SegFormerHead(384, channels, len(layers), dropout)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        if mode and self.unfreeze_last_n:
            for block in self.backbone.blocks[-self.unfreeze_last_n:]:
                block.train()
        return self

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError('Expected RGB tensor [B, 3, H, W]')
        h, w = x.shape[-2:]
        if h <= 0 or w <= 0 or h % 14 or w % 14:
            raise ValueError('Input dimensions must be positive multiples of 14')
        with (nullcontext() if self.unfreeze_last_n else torch.no_grad()):
            features = self.backbone.get_intermediate_layers(x, n=self.layers, reshape=False, norm=True)
        return self.head(features, (h//14, w//14), (h, w))


def detail_block(in_channels, out_channels, stride=1):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
                         nn.GroupNorm(1, out_channels), nn.GELU())


class DetailDinoSegmenter(DinoSegmenter):
    """Frozen DINO context fused with a trainable RGB detail path at 1/4 resolution."""
    def __init__(self, channels=128, layers=(2, 5, 8, 11), dropout=.1, repo=None, backbone=None,
                 weights=None, pretrained=True, detail_channels=64):
        if detail_channels < 2:
            raise ValueError('detail_channels must be at least 2')
        super().__init__(channels, layers, dropout, repo, backbone, weights, pretrained)
        context_channels = self.head.projections[0].out_features
        # Classification happens after RGB/context fusion, not at the 20x20 grid.
        self.head.fuse[-1] = nn.Identity()
        self.detail = nn.Sequential(detail_block(3, detail_channels//2, stride=2),
                                    detail_block(detail_channels//2, detail_channels, stride=2))
        self.refine = nn.Sequential(detail_block(context_channels+detail_channels, detail_channels),
                                    nn.Dropout2d(dropout),
                                    nn.Conv2d(detail_channels, 1, 1))

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError('Expected RGB tensor [B, 3, H, W]')
        h, w = x.shape[-2:]
        if h <= 0 or w <= 0 or h % 14 or w % 14:
            raise ValueError('Input dimensions must be positive multiples of 14')
        with (nullcontext() if self.unfreeze_last_n else torch.no_grad()):
            features = self.backbone.get_intermediate_layers(x, n=self.layers, reshape=False, norm=True)
        context = self.head.forward_features(features, (h//14, w//14))
        detail = self.detail(x)
        context = F.interpolate(context, detail.shape[-2:], mode='bilinear', align_corners=False)
        logits = self.refine(torch.cat([context, detail], 1))
        return F.interpolate(logits, (h, w), mode='bilinear', align_corners=False)


class SkipDinoSegmenter(DetailDinoSegmenter):
    """CNN spatial skips: 1/4 resolution, optionally followed by 1/2 resolution.

    Stage 1 is identical to the original DetailDinoSegmenter. In stage 2,
    fuse the earlier CNN feature before using the same 1x1 classifier.
    """
    def __init__(self, *args, skip_stages=1, **kwargs):
        if type(skip_stages) is not int or skip_stages not in (1, 2):
            raise ValueError('skip_stages must be integer 1 or 2')
        super().__init__(*args, **kwargs)
        self.skip_stages = skip_stages
        if skip_stages == 2:
            channels = self.refine[-1].in_channels
            self.fusion2 = nn.Sequential(
                detail_block(channels + channels // 2, channels),
                nn.Dropout2d(self.refine[1].p))

    def forward(self, x):
        if self.skip_stages == 1:
            return super().forward(x)
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError('Expected RGB tensor [B, 3, H, W]')
        h, w = x.shape[-2:]
        if h <= 0 or w <= 0 or h % 14 or w % 14:
            raise ValueError('Input dimensions must be positive multiples of 14')
        with (nullcontext() if self.unfreeze_last_n else torch.no_grad()):
            features = self.backbone.get_intermediate_layers(
                x, n=self.layers, reshape=False, norm=True)
        context = self.head.forward_features(features, (h // 14, w // 14))
        detail_half = self.detail[0](x)       # [B, 32, 140, 140] at 280px
        detail_quarter = self.detail[1](detail_half)  # [B, 64, 70, 70]
        context = F.interpolate(context, size=detail_quarter.shape[-2:],
                                mode='bilinear', align_corners=False)
        fused = self.refine[:-1](torch.cat([context, detail_quarter], dim=1))
        fused = F.interpolate(fused, size=detail_half.shape[-2:],
                              mode='bilinear', align_corners=False)
        fused = self.fusion2(torch.cat([fused, detail_half], dim=1))
        logits = self.refine[-1](fused)
        return F.interpolate(logits, size=(h, w), mode='bilinear', align_corners=False)


def build_model(config, pretrained=True):
    architecture = config.get('architecture', 'baseline')
    if architecture not in ('baseline', 'detail', 'skip'):
        raise ValueError('architecture must be baseline, detail, or skip')
    cls = {'baseline': DinoSegmenter, 'detail': DetailDinoSegmenter,
           'skip': SkipDinoSegmenter}[architecture]
    extra = dict(detail_channels=config.get('detail_channels', 64)) if architecture != 'baseline' else {}
    if architecture == 'skip':
        extra['skip_stages'] = config.get('skip_stages', 1)
    model = cls(config['head_channels'], config['feature_layers'],
                         config['dropout'], config.get('dino_repo'),
                         weights=config.get('dino_weights'), pretrained=pretrained, **extra)

    n = config.get('unfreeze_last_n', 0)
    if isinstance(n, bool) or n not in (0, 2, 3, 4):
        raise ValueError('unfreeze_last_n must be 0, 2, 3, or 4')
    if n:
        if len(model.backbone.blocks) != 12:
            raise ValueError('Expected unchunked ViT-S/14 with 12 blocks')
        if max(model.layers) != 11:
            raise ValueError('Partial fine-tuning requires the final feature layer (11)')
        for block in model.backbone.blocks[-n:]:
            block.requires_grad_(True)
    model.unfreeze_last_n = n
    model.train(model.training)
    return model

def optimizer_groups(model, config):
    backbone = [p for p in model.backbone.parameters() if p.requires_grad]
    backbone_ids = {id(p) for p in backbone}
    head = [p for p in model.parameters() if p.requires_grad and id(p) not in backbone_ids]
    groups = [dict(params=head, lr=config['learning_rate'])]
    if backbone:
        groups.append(dict(params=backbone, lr=config.get('backbone_learning_rate', 1e-5)))
    return groups

