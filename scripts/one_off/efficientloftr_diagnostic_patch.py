"""Instance-local diagnostic patch for two reproduced Transformers 5.3.0 porting defects.

Never modifies site-packages. Not a certified matcher or a full reference-port audit.
"""
import hashlib,inspect,textwrap,types
from pathlib import Path
from transformers.models.efficientloftr import modeling_efficientloftr as impl
EXPECTED='87c28571fcdf5b906e71191ee2b5fabe896e2ddc011ebc323f25929a9b10e55c'
def install(model):
 assert hashlib.sha256(Path(impl.__file__).read_bytes()).hexdigest()==EXPECTED,'Unaudited runtime source'
 recipes={'_fine_matching': [('nn.functional.softmax(fine_confidence, 1) * nn.functional.softmax(fine_confidence, 2)','nn.functional.softmax(fine_confidence, -2) * nn.functional.softmax(fine_confidence, -1)',1)],'_get_first_stage_fine_matching':[('torch.gather(grid, 1,','torch.gather(grid, 2,',2)]}
 for name,replacements in recipes.items():
  source=textwrap.dedent(inspect.getsource(getattr(impl.EfficientLoFTRForKeypointMatching,name)))
  for old,new,count in replacements:
   assert source.count(old)==count;source=source.replace(old,new)
  namespace=dict(vars(impl));exec(compile(source,f'<diagnostic correction {name}>','exec'),namespace)
  setattr(model,name,types.MethodType(namespace[name],model))
 return model

def battery():
 import torch
 # No weights or GPU needed to exercise the exact patched gather method.
 stub=object.__new__(impl.EfficientLoFTRForKeypointMatching)
 install(stub)
 confidence=torch.full((1,64,64,64),-100.);confidence[:,:,10,40]=100
 _,actual=stub._get_first_stage_fine_matching(confidence,torch.zeros(1,2,64,2),64,1.)
 assert torch.allclose(actual[0,:,0],torch.tensor([[-1.5,-2.5],[-3.5,1.5]]))
 print('PASS: corrected window gather matches explicit coordinate oracle; runtime hash pinned')
if __name__=='__main__':battery()
