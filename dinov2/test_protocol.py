import unittest,tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch,yaml
from torch import nn
import train
from data import train_geometry

class Model(nn.Module):
 def __init__(self):super().__init__();self.backbone=nn.Identity();self.head=nn.Conv2d(3,1,1)
 def forward(self,x):return self.head(x)

class Loader(list):
 dataset=[0,1]

class Tests(unittest.TestCase):
 def test_geometry(self):
  a=np.arange(25).reshape(5,5);rgb=np.repeat(a[...,None],3,2)
  for k in range(4):
   for r in [.2,.8]:
    with patch('data.random.randrange',return_value=k),patch('data.random.random',return_value=r):
     x,y,v=train_geometry(rgb,a,np.ones_like(a))
    expected=np.rot90(a,k)
    if r<.5:expected=np.flip(expected,1)
    np.testing.assert_equal(y,expected);np.testing.assert_equal(x[...,0],y);self.assertTrue(v.all())
 def test_training_schedule_and_delayed_stopping(self):
  torch.set_num_threads(2)
  c=yaml.safe_load(Path('configs/dino_feature_fusion.yaml').read_text());c.update(epochs=20,patience=2)
  data=[(torch.randn(2,3,28,28),torch.zeros(2,1,28,28),torch.ones(2,1,28,28),['a','a'],['x','y'])]
  result={.5:[dict(type='a',pixel_f1=.2,iou=.1,auroc=None)]}
  with tempfile.TemporaryDirectory() as d,patch.object(train,'build_model',return_value=Model()),patch.object(train,'batches',return_value=Loader(data)),patch.object(train,'audit_splits',return_value={}),patch.object(train,'evaluate',return_value=(result,dict(total=1.))),patch.object(train,'plot_history'):
   out=Path(d)/'run';train.fit(c,out)
   s=torch.load(out/'last.pt',weights_only=True)
   self.assertEqual(s['epoch'],17);self.assertEqual(s['scheduler']['last_epoch'],17)
   best=torch.load(out/'best.pt',weights_only=True);self.assertEqual(best['epoch'],1)
 def test_evaluation_exports_both_thresholds(self):
  import json
  c=yaml.safe_load(Path('configs/dino_feature_fusion.yaml').read_text())
  row=lambda score: [dict(filename='x',type='a',pixel_f1=score,iou=score/2,auroc=.6)]
  with tempfile.TemporaryDirectory() as d,patch.object(train,'build_model',return_value=Model()),patch.object(train,'batches',return_value=[]),patch.object(train,'audit_splits',return_value={'test':{'count':583}}),patch.object(train,'render_report'),patch.object(train,'evaluate',side_effect=[({.3:row(.8),.5:row(.2)},{}),({.3:row(.7),.5:row(.4)},{})]):
   path=Path(d)/'best.pt';torch.save(dict(config=c,model=Model().state_dict(),epoch=1),path)
   out=train.final_evaluation(path,device_name='cpu')
   result=json.loads((out/'summary.json').read_text())
   self.assertEqual(result['threshold'],.3)
   self.assertEqual(result['results']['clean']['metrics_at_0_5']['all']['pixel_f1'],.4)
   self.assertTrue((out/'comparison_threshold_0_5.csv').exists())
 def test_configs(self):
  for n in [0,2,3,4]:
   config_path = 'configs/dino_feature_fusion.yaml' if n == 0 else f'configs/dino_ft_last{n}.yaml'
   c=yaml.safe_load(Path(config_path).read_text())
   self.assertEqual(c['threshold_candidates'],[round(i*.05,2) for i in range(1,20)])
   self.assertEqual((c['image_size'],c['batch_size'],c['epochs'],c['cosine_t_max']),(280,8,50,50))

if __name__=='__main__':unittest.main()
