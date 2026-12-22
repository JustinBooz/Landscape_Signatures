"""Bound the remote queue lifetime and cancel abandoned paid work."""
import sys
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[3]/'graph_pipeline/attention_lane')]
import pytest
from modal_jobs import wait_for_call
class Call:
 def __init__(self): self.polls=0; self.cancelled=False
 def get(self,timeout):
  self.polls+=1
  if self.polls==1:raise TimeoutError()
  return {'complete':True}
 def cancel(self):self.cancelled=True

def test_pending_then_complete():
 c=Call();assert wait_for_call(c)=={'complete':True};assert c.polls==2 and not c.cancelled

def test_user_cancel_stops_remote():
 c=Call()
 with pytest.raises(RuntimeError):wait_for_call(c,cancelled=lambda:True)
 assert c.cancelled and c.polls==0

def test_timeout_stops_remote():
 c=Call()
 with pytest.raises(TimeoutError):wait_for_call(c,timeout=0)
 assert c.cancelled

def test_fault_stops_remote():
 c=Call()
 def fail(timeout):raise ValueError('fault')
 c.get=fail
 with pytest.raises(ValueError):wait_for_call(c)
 assert c.cancelled
