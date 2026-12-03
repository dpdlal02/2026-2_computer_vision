"""Valid-only loss and per-image (macro) metrics."""
import numpy as np
import torch
from torch.nn import functional as F


def loss_parts(logits, target, valid, c):
    axes = (1, 2, 3)
    bce_map = F.binary_cross_entropy_with_logits(logits, target, reduction='none',
                                               pos_weight=logits.new_tensor(c['pos_weight']))
    bce_sum = (bce_map*valid).sum()
    valid_count = valid.sum()
    bce = bce_sum/valid_count.clamp_min(1)
    p, y = logits.sigmoid()*valid, target*valid
    dice_loss = 1-(2*(p*y).sum(axes)+1e-6)/(p.sum(axes)+y.sum(axes)+1e-6)
    loss = c['bce_weight']*bce+c['dice_weight']*dice_loss.mean()
    return loss, bce_sum.detach(), valid_count.detach(), dice_loss.detach().sum()


def masked_loss(logits, target, valid, c):
    return loss_parts(logits, target, valid, c)[0]


def hard_scores(prob, target, valid, threshold):
    p, y = prob[valid > 0] >= threshold, target[valid > 0] > 0
    tp, fp, fn = np.sum(p & y), np.sum(p & ~y), np.sum(~p & y)
    return dict(pixel_f1=float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else 1.,
                iou=float(tp/(tp+fp+fn)) if tp+fp+fn else 1.)


def pixel_auc(prob, target, valid):
    """Exact rank AUROC, tied probabilities receive average ranks; one class => None."""
    p, y = prob[valid > 0].ravel(), target[valid > 0].ravel() > 0
    positives, negatives = int(y.sum()), int((~y).sum())
    if not positives or not negatives:
        return None
    order = np.argsort(p, kind='stable')
    values, truth = p[order], y[order]
    starts = np.r_[0, np.flatnonzero(values[1:] != values[:-1])+1]
    ends = np.r_[starts[1:], len(values)]
    positive_counts = np.add.reduceat(truth.astype(np.int64), starts)
    positive_rank_sum = np.sum(positive_counts*((starts+1+ends)/2.))
    return float((positive_rank_sum-positives*(positives+1)/2.)/(positives*negatives))


def aggregate(rows):
    result = {}
    for name in ['all']+sorted({r['type'] for r in rows}):
        subset = rows if name == 'all' else [r for r in rows if r['type'] == name]
        result[name] = dict(count=len(subset))
        for key in ['pixel_f1', 'iou', 'auroc']:
            values = [r[key] for r in subset if r.get(key) is not None]
            result[name][key] = float(np.mean(values)) if values else None
            if key == 'auroc':
                result[name]['auroc_defined_count'] = len(values)
    return result

