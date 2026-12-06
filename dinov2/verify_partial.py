from pathlib import Path
import argparse,gc
import torch,yaml
from models import build_model,optimizer_groups
p=argparse.ArgumentParser();p.add_argument('--repo',required=True);a=p.parse_args()
torch.set_num_threads(2)
for n in [0,2,3,4]:
 config_path = 'configs/dino_feature_fusion.yaml' if n == 0 else f'configs/dino_ft_last{n}.yaml'
 c=yaml.safe_load(Path(config_path).read_text());c.update(dino_repo=a.repo,dino_weights=None,head_channels=8)
 m=build_model(c,pretrained=False).train();m(torch.randn(1,3,28,28)).mean().backward()
 for i,b in enumerate(m.backbone.blocks):
  selected=n>0 and i>=12-n
  assert all(p.requires_grad==selected for p in b.parameters())
  assert b.training==selected
  assert any(p.grad is not None for p in b.parameters())==selected
 assert all(p.grad is None for name,p in m.backbone.named_parameters() if not name.startswith('blocks.'))
 groups=optimizer_groups(m,c);assert len(groups)==(2 if n else 1)
 assert len({id(p) for g in groups for p in g['params']})==sum(len(g['params']) for g in groups)
 m.eval();assert all(not b.training for b in m.backbone.blocks)
 print(f'last {n}: backward / frozen blocks / modes / optimizer groups OK',flush=True)
 del m;gc.collect()
