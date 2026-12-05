"""Publication-friendly PNG/PDF charts and a short Markdown results table."""
import argparse
import json
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).parent/'.cache'/'matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME', str(Path(__file__).parent/'.cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot_history(history, path):
    epochs = [r['epoch'] for r in history]
    fig, axes = plt.subplots(1,2,figsize=(10,3.6),layout='constrained')
    axes[0].plot(epochs,[r['train_loss'] for r in history],label='Train',marker='o',ms=3)
    axes[0].plot(epochs,[r['val_loss'] for r in history],label='Validation',marker='o',ms=3)
    axes[0].set(ylabel='BCE + Dice loss',xlabel='Epoch'); axes[0].legend()
    axes[1].plot(epochs,[r['val_f1'] for r in history],color='#1d7f73',marker='o',ms=3)
    axes[1].set(ylabel='Validation macro Pixel F1',xlabel='Epoch',ylim=(0,1))
    for ax in axes:
        ax.grid(alpha=.2)
    fig.savefig(path,dpi=180); fig.savefig(Path(path).with_suffix('.pdf')); plt.close(fig)


def render_report(summary_path):
    summary_path = Path(summary_path)
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    folder=summary_path.parent
    history_path=folder.parent/'history.json'
    if history_path.exists():
        plot_history(json.loads(history_path.read_text(encoding='utf-8')),folder.parent/'learning_curves.png')
    conditions=list(summary['results'])
    fig,axes=plt.subplots(1,3,figsize=(13,3.7),layout='constrained')
    for ax,metric,title in zip(axes,['pixel_f1','iou','auroc'],['Pixel F1','IoU','AUROC']):
        for kind in ['all','Copy-Move','Splicing']:
            points=[summary['results'][name]['metrics'].get(kind,{}).get(metric) for name in conditions]
            ax.plot(range(len(conditions)),points,marker='o',label=kind)
        ax.set_xticks(range(len(conditions)),[s.replace('jpeg_','Q') for s in conditions],rotation=25)
        ax.set(ylabel='Per-image macro mean',title=title,ylim=(0,1)); ax.grid(alpha=.2)
    axes[-1].legend()
    fig.savefig(folder/'jpeg_comparison.png',dpi=180); fig.savefig(folder/'jpeg_comparison.pdf'); plt.close(fig)
    config = summary.get('config', {})
    lines=['# DINOv2 CNN spatial skip: CASIA results','',
           f'Architecture: {config.get("architecture")}; skip stages: {config.get("skip_stages")}; last blocks: {config.get("unfreeze_last_n")}.','',
           f'Checkpoint epoch: {summary["epoch"]}. Validation-selected threshold: {summary["threshold"]:.2f}.','',
           '| Condition | Type | Images | Pixel F1 | IoU | AUROC |',
           '| --- | --- | ---: | ---: | ---: | ---: |']
    for condition,result in summary['results'].items():
        for kind,values in result['metrics'].items():
            fmt=lambda value: 'undefined' if value is None else f'{value:.4f}'
            lines.append(f'| {condition} | {kind} | {values["count"]} | {fmt(values["pixel_f1"])} | {fmt(values["iou"])} | {fmt(values["auroc"])} |')
    lines += ['', 'All metrics are per-image means over valid pixels. AUROC excludes single-class GT images.',
              'Report type-level results alongside the overall mean; actual counts are shown above.',
              'JPEG conditions re-encode already resized/padded RGB at 280x280; they do not test original-resolution compression.',
              'No authentic images or object removal cases are present. No U-Net comparison was performed.','']
    (folder/'results.md').write_text('\n'.join(lines), encoding='utf-8')
    return folder/'results.md'


if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('summary')
    print(render_report(parser.parse_args().summary))

