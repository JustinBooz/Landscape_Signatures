#!/usr/bin/env python3
"""Known-answer counterexamples against installed Transformers 5.3.0; no model weights."""
import torch
from transformers.models.efficientloftr.modeling_efficientloftr import EfficientLoFTRForKeypointMatching as M

def main():
 torch.manual_seed(42)
 confidence=torch.full((1,64,64,64),-100.);confidence[:,:,10,40]=100
 _,actual=M._get_first_stage_fine_matching(None,confidence,torch.zeros(1,2,64,2),64,1.)
 expected=torch.tensor([[-1.5,-2.5],[-3.5,1.5]])
 assert not torch.allclose(actual[0,:,0],expected), 'Gather defect no longer reproduces; re-audit installed code'
 logits=torch.randn(2,3,4,5)
 reference=(logits.reshape(6,4,5).softmax(1)*logits.reshape(6,4,5).softmax(2)).reshape(2,3,4,5)
 assert torch.allclose(reference,logits.softmax(-2)*logits.softmax(-1))
 assert not torch.allclose(reference,logits.softmax(1)*logits.softmax(2)), 'Softmax counterexample failed'
 print('REPRODUCED: incorrect window gather and incorrect batched softmax axes. Reference oracle agrees with trailing-axis normalization.')
if __name__=='__main__':main()
