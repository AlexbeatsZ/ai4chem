"""Finite, non-retrying Mac MACE 2048 three-seed robustness search supervisor."""
import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'results/coordination/seed-robustness-search-20261208'
PYTHON=ROOT/'environments/mac-mace/.pixi/envs/default/bin/python'
WORKER=ROOT/'scripts/run_seed_robustness_search_20261208.py'
def utc(): return dt.datetime.now(dt.timezone.utc).isoformat()
def save(path,obj):
 t=path.with_name(path.name+'.tmp');t.write_text(json.dumps(obj,indent=2)+'\n');t.replace(path)
def ac_ok():
 p=subprocess.run(['pmset','-g','batt'],capture_output=True,text=True,timeout=8)
 return p.returncode==0 and 'AC Power' in p.stdout

def main():
 a=argparse.ArgumentParser();a.add_argument('--expert',required=True,choices=['coverage2048s1','coverage2048s2']);args=a.parse_args()
 d=json.loads((BASE/'dispatch.json').read_text())
 end=dt.datetime.fromisoformat(d['admission_deadline_utc'])
 parent=BASE/'workers'/args.expert
 parent.mkdir(parents=True,exist_ok=True)
 lock=(parent/'supervisor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 path=parent/'supervisor-state.json'
 if path.exists():raise RuntimeError('Existing supervisor state: no implicit restart')
 state={'expert':args.expert,'owner_pid':os.getpid(),'started_at_utc':utc(),'status':'running','phase':'preflight','batches':[],'no_automatic_scientific_retry':True,'admission_deadline_utc':d['admission_deadline_utc'],'holdout_labels_evaluated':False,'training_merge_authorized':False}
 def record(status=None,**kw):
  if status:state['status']=status
  state.update(kw,updated_at_utc=utc());save(path,state)
 record()
 try:
  assert ac_ok(),'Mac must remain on AC at admission'
  assert PYTHON.exists() and WORKER.exists()
  for idx,fn in enumerate(d['protocols']):
   if dt.datetime.now(dt.timezone.utc)>=end:
    record('admission_deadline_reached',phase='drained',finished_at_utc=utc());return
   if not ac_ok():
    record('paused_no_ac',phase='power_gate',finished_at_utc=utc());return
   p=BASE/fn
   protocol=json.loads(p.read_text())
   expected={x['reaction'] for x in protocol['endpoint_records']}
   assert args.expert in protocol['experts'] and len(expected)==len(protocol['endpoint_records'])
   command=[str(PYTHON),'-u',str(WORKER),'--expert',args.expert,'--protocol',str(p),'--output',str(parent/f'batch-{idx:02d}'),'--device','cpu','--deadline-utc',end.isoformat(),'--max-hours','3.0']
   env=os.environ.copy();env.update(OMP_NUM_THREADS='3',MKL_NUM_THREADS='3',OPENBLAS_NUM_THREADS='3',VECLIB_MAXIMUM_THREADS='3',PYTHONUNBUFFERED='1')
   row={'batch':idx,'protocol':fn,'planned':len(expected),'started_at_utc':utc(),'returncode':None}
   state['batches'].append(row)
   record(phase='batch_running',batch=idx)
   with (parent/f'batch-{idx:02d}.log').open('x') as f:
    result=subprocess.run(command,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
   row['returncode']=result.returncode;row['finished_at_utc']=utc()
   sub=parent/f'batch-{idx:02d}'/args.expert/'state.json'
   if sub.exists():
    st=json.loads(sub.read_text());row['worker_stage']=st.get('stage');row['completed']=len(st.get('completed',[]));row['completed_ids']=st.get('completed',[])
   record(phase='batch_terminal')
   if result.returncode:
    record('failed',phase='worker_failed',finished_at_utc=utc(),error=f'Batch {idx} exit {result.returncode}; no retry');return
  record('completed',phase='all_batches_exhausted',finished_at_utc=utc())
 except BaseException as e:
  record('failed',phase='supervisor_exception',error=f'{type(e).__name__}: {e}',finished_at_utc=utc());raise
if __name__=='__main__':main()
