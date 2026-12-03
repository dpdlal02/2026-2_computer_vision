"""Training and final evaluation. Never uses test for model/threshold selection."""
import argparse
import csv
import hashlib
import json
import random
import platform
import sys
import time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader
from connect import load_config
from data import CasiaDataset, read_rows
from metrics import loss_parts, hard_scores, pixel_auc, aggregate
from models import build_model, optimizer_groups
from reporting import plot_history, render_report


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def device_for(name):
    return torch.device(name if name != 'auto' else 'cuda' if torch.cuda.is_available()
                        else 'mps' if torch.backends.mps.is_available() else 'cpu')


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def batches(c, split, quality=None, training=False):
    cfg = dict(c)
    if not training:
        cfg.update(augment=False, train_jpeg_probability=0.)
    return DataLoader(CasiaDataset(cfg, split, quality), batch_size=c['batch_size'],
                      shuffle=training, num_workers=c['num_workers'])


def audit_splits(c):
    """Check CSV group/hash leakage before training; preserve shared team splits."""
    result, sets = {}, {}
    for split in ['train', 'val', 'test']:
        rows = read_rows(c['data_root'], split)
        sets[split] = {key: {r[key] for r in rows} for key in ['group_id', 'image_sha256', 'filename']}
        result[split] = dict(count=len(rows), csv_sha256=hashlib.sha256(
            (Path(c['data_root'])/f'{split}.csv').read_bytes()).hexdigest())
    for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        for key in sets[a]:
            if sets[a][key] & sets[b][key]:
                raise ValueError(f'{key} leakage: {a}/{b}')
    return result


def save_visual(image, y, v, p, threshold, path, c):
    rgb = ((image.transpose(1, 2, 0)*np.array(c['std'])+np.array(c['mean'])).clip(0, 1)*255).astype('uint8')
    gt = np.repeat((y*v*255).astype('uint8')[..., None], 3, 2)
    heat = np.zeros_like(rgb); heat[..., 0] = (p*v*255).astype('uint8')
    overlay = rgb.copy(); hit = (p >= threshold) & (v > 0)
    overlay[hit] = (rgb[hit]*.55+np.array([255, 0, 0])*.45).astype('uint8')
    panel = Image.fromarray(np.concatenate([rgb, gt, heat, overlay], axis=1))
    canvas = Image.new('RGB', (panel.width, panel.height+24), 'white'); canvas.paste(panel, (0, 24))
    draw = ImageDraw.Draw(canvas)
    for i, title in enumerate(['RGB', 'GT (valid only)', 'Probability (red)', f'Prediction t={threshold:.2f}']):
        draw.text((i*rgb.shape[1]+5, 5), title, fill='black')
    canvas.save(path)


@torch.no_grad()
def evaluate(model, loader, device, c, thresholds, auc=False, visuals=None):
    model.eval()
    rows = {float(t): [] for t in thresholds}
    bce_total = valid_total = dice_total = count = 0
    for images, targets, valid, types, names in loader:
        x, y, v = [a.to(device) for a in (images, targets, valid)]
        logits = model(x)
        _, bce, vc, dice = loss_parts(logits, y, v, c)
        bce_total += bce.item(); valid_total += vc.item(); dice_total += dice.item()
        probs = logits.sigmoid().cpu().numpy()[:, 0]
        for i, (p, gt, mask) in enumerate(zip(probs, targets.numpy()[:, 0], valid.numpy()[:, 0])):
            area = float((gt*mask).sum()/mask.sum())
            auroc = pixel_auc(p, gt, mask) if auc else None
            for t in rows:
                rows[t].append(dict(filename=names[i], type=types[i], area_ratio=area,
                                    **hard_scores(p, gt, mask, t), auroc=auroc))
            if visuals and count < c['visualization_count']:
                save_visual(images[i].numpy(), gt, mask, p, thresholds[0], visuals/f'{count:03d}.png', c)
            count += 1
    losses = dict(bce=bce_total/valid_total, dice=dice_total/count)
    losses['total'] = c['bce_weight']*losses['bce']+c['dice_weight']*losses['dice']
    return rows, losses



def fit(c, output):
    seed_all(c['seed']); device = device_for(c['device'])
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'config.json', c); write_json(output/'split_audit.json', audit_splits(c))
    write_json(output/'environment.json', dict(python=sys.version, pytorch=str(torch.__version__),
                                             numpy=np.__version__, platform=platform.platform(), device=str(device)))
    model = build_model(c).to(device)
    counts = dict(total=sum(p.numel() for p in model.parameters()),
                  trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  backbone_trainable=sum(p.numel() for p in model.backbone.parameters() if p.requires_grad))
    write_json(output/'parameter_counts.json', counts)
    print(f'architecture={c.get("architecture")} skip_stages={c.get("skip_stages")} '
          f'unfreeze_last_n={c.get("unfreeze_last_n")} parameters={counts}', flush=True)
    optimizer = torch.optim.AdamW(optimizer_groups(model, c),
                                  lr=c['learning_rate'], weight_decay=c['weight_decay'], betas=(.9, .999))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=c['cosine_t_max'], eta_min=c['eta_min'])
    train_loader, val_loader = batches(c, 'train', training=True), batches(c, 'val')
    history, best, stale = [], -1., 0
    print(f'device={device} train={len(train_loader.dataset)} val={len(val_loader.dataset)}', flush=True)
    for epoch in range(1, c['epochs']+1):
        started = time.monotonic(); model.train()
        bce_sum = vc_sum = dice_sum = count = 0
        for step, (images, targets, valid, _, _) in enumerate(train_loader, 1):
            x, y, v = [a.to(device) for a in (images, targets, valid)]
            optimizer.zero_grad(set_to_none=True)
            loss, bce, vc, dice = loss_parts(model(x), y, v, c)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], c['grad_clip'])
            optimizer.step()
            bce_sum += bce.item(); vc_sum += vc.item(); dice_sum += dice.item(); count += len(x)
            if step % c['log_every'] == 0 or step == len(train_loader):
                print(f'epoch={epoch} step={step}/{len(train_loader)} loss={loss.item():.4f}', flush=True)
        rows, val_loss = evaluate(model, val_loader, device, c, [c['selection_threshold']])
        summary = aggregate(rows[c['selection_threshold']]); score = summary['all']['pixel_f1']
        history.append(dict(epoch=epoch, train_loss=c['bce_weight']*bce_sum/vc_sum+c['dice_weight']*dice_sum/count,
                            val_loss=val_loss['total'], val_f1=score, validation=summary,
                            seconds=time.monotonic()-started))
        history[-1]['learning_rates'] = [g['lr'] for g in optimizer.param_groups]
        scheduler.step()
        write_json(output/'history.json', history); plot_history(history, output/'learning_curves.png')
        state = dict(config=c, model=model.state_dict(), epoch=epoch, validation=summary,
                     optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict())
        torch.save(state, output/'last.pt')
        if score > best:
            best, stale = score, 0; torch.save(state, output/'best.pt')
        elif epoch > c['early_stopping_start_epoch']:
            stale += 1
        else:
            stale = 0
        print(f'epoch={epoch} val_F1={score:.4f} seconds={history[-1]["seconds"]:.1f} best={best:.4f}', flush=True)
        if epoch > c['early_stopping_start_epoch'] and c['patience'] and stale >= c['patience']:
            break
    return output/'best.pt'


def final_evaluation(checkpoint, data_root=None, device_name='auto'):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    c = dict(saved['config'])
    if data_root:
        c['data_root'] = data_root
    audit = audit_splits(c)
    if c['image_size'] != 280 or audit['test']['count'] != 583:
        raise ValueError('Team protocol requires 280x280 and exactly 583 test images')
    device = device_for(device_name)
    model = build_model(c, pretrained=False); model.load_state_dict(saved['model']); model.to(device)
    output = Path(checkpoint).parent/('evaluation_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir()
    candidates, _ = evaluate(model, batches(c, 'val'), device, c, c['threshold_candidates'])
    scores = {str(t): aggregate(rows) for t, rows in candidates.items()}
    # Equal F1: prefer threshold nearest fixed selection threshold, then lower value.
    threshold = max(candidates, key=lambda t: (scores[str(t)]['all']['pixel_f1'], -abs(t-c['selection_threshold']), -t))
    write_json(output/'validation_thresholds.json', dict(selected=threshold, scores=scores))
    report = dict(checkpoint=str(Path(checkpoint).resolve()),
                  checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
                  epoch=saved['epoch'], threshold=threshold,
                  aggregation='Per-image macro mean over valid pixels; AUROC undefined for one-class GT',
                  jpeg_protocol='Recompression of already resized/padded 280x280 RGB; 4:2:0 subsampling',
                  config=c, results={})
    for quality in c['jpeg_qualities']:
        label = 'clean' if quality is None else f'jpeg_{quality}'
        visual = output/label; visual.mkdir()
        rows, loss = evaluate(model, batches(c, 'test', quality), device, c, list(dict.fromkeys([threshold, .5])), auc=True, visuals=visual)
        selected = rows[threshold]
        report['results'][label] = dict(metrics=aggregate(selected), metrics_at_0_5=aggregate(rows[.5]), loss=loss)
        with (output/f'{label}_per_image.csv').open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(selected[0])); writer.writeheader(); writer.writerows(selected)
        with (output/f'{label}_threshold_0_5_per_image.csv').open('w', newline='', encoding='utf-8-sig') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[.5][0])); w.writeheader(); w.writerows(rows[.5])
        write_json(output/'summary.json', report)
        print(label, report['results'][label]['metrics'], flush=True)
    with (output/'comparison.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=['condition', 'type', 'count', 'pixel_f1', 'iou', 'auroc', 'auroc_defined_count'])
        writer.writeheader()
        for condition, result in report['results'].items():
            for kind, values in result['metrics'].items():
                writer.writerow(dict(condition=condition, type=kind, **values))
    with (output/'comparison_threshold_0_5.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=['condition','type','count','pixel_f1','iou','auroc','auroc_defined_count']); w.writeheader()
        for condition, result in report['results'].items():
            for kind, values in result['metrics_at_0_5'].items():
                w.writerow(dict(condition=condition,type=kind,**values))
    render_report(output/'summary.json')
    print(f'Evaluation saved: {output}', flush=True)
    return output


def lr_search(c, output):
    """Select head LR using validation only; never run test during search."""
    output.mkdir(parents=True, exist_ok=False)
    trials = []
    for lr in c['learning_rate_candidates']:
        config = dict(c, learning_rate=lr)
        checkpoint = fit(config, output / f'lr_{lr}')
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        trials.append(dict(learning_rate=lr, checkpoint=str(checkpoint.resolve()),
                           validation_f1=saved['validation']['all']['pixel_f1']))
        write_json(output/'lr_search.json', dict(trials=trials))
    winner = max(trials, key=lambda t: t['validation_f1'])
    write_json(output/'lr_search.json', dict(trials=trials, selected=winner))
    print('Selected by validation only:', winner, flush=True)
    return winner


def validate_training_config(c):
    for key in ['epochs', 'learning_rate', 'grad_clip', 'log_every', 'pos_weight']:
        if c[key] <= 0:
            raise ValueError(f'{key} must be positive')
    if c['patience'] < 0 or min(c['bce_weight'], c['dice_weight']) < 0 or c['bce_weight']+c['dice_weight'] <= 0:
        raise ValueError('Invalid loss weights or patience')
    if not c['threshold_candidates'] or any(not 0 <= t <= 1 for t in c['threshold_candidates']+[c['selection_threshold']]):
        raise ValueError('Invalid thresholds')
    if not c['jpeg_qualities'] or any(q is not None and not 1 <= q <= 100 for q in c['jpeg_qualities']):
        raise ValueError('Invalid JPEG qualities')


def main():
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest='command', required=True)
    for name in ['train', 'all', 'search']:
        a = sub.add_parser(name); a.add_argument('--config', default=str(Path(__file__).parent/'configs/skip_single_last4.yaml'))
        a.add_argument('--epochs', type=int); a.add_argument('--device'); a.add_argument('--output')
        a.add_argument('--data-root'); a.add_argument('--learning-rate', type=float)
    a = sub.add_parser('evaluate'); a.add_argument('--checkpoint', required=True)
    a.add_argument('--data-root'); a.add_argument('--device', default='auto')
    args = p.parse_args()
    if args.command == 'evaluate':
        final_evaluation(args.checkpoint, args.data_root, args.device); return
    c = load_config(args.config)
    if args.data_root:
        c['data_root'] = args.data_root
    if args.learning_rate is not None:
        c['learning_rate'] = args.learning_rate
    if args.epochs is not None:
        c['epochs'] = args.epochs
    if args.device:
        c['device'] = args.device
    validate_training_config(c)
    output = Path(args.output or c['output_dir'])/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    if args.command == 'search':
        lr_search(c, output); return
    checkpoint = fit(c, output)
    print(f'Best checkpoint: {checkpoint}', flush=True)
    if args.command == 'all':
        final_evaluation(checkpoint, device_name=c['device'])


if __name__ == '__main__':
    main()

