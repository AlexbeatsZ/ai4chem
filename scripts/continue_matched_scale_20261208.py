"""Finite follow-on for unrun frozen meta-search IDs; no implicit scientific retry."""
import argparse
from datetime import datetime,timezone,timedelta
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'results/coordination/matched-scale-search-20261207'
DEST=ROOT/'results/coordination/matched-scale-search-20261208-continuation'
PYTHON=ROOT/'environments/mac-mace/.pixi/envs/default/bin/python'
WORKER=ROOT/'scripts/run_matched_scale_search_20261207.py'
EXPERTS=('global512','coverage1024s0','coverage2048s0')
TERMINAL={'completed','admission_deadline_reached','paused_no_ac'}
def now(): return datetime.now(timezone.utc)
def atomic(path,obj):
 t=path.with_suffix(path.suffix+'.tmp');t.write_text(json.dumps(obj,indent=2)+'\n');t.replace(path)
def power():
 try:
  p=subprocess.run(['pmset','-g','batt'],text=True,capture_output=True,timeout=8)
  return p.returncode==0 and 'AC Power' in p.stdout
 except Exception:return False
def alive(pid):
 try: os.kill(int(pid),0);return True
 except ProcessLookupError:return False
 except PermissionError:return True

def main():
 a=argparse.ArgumentParser();a.add_argument('--expert',choices=EXPERTS,required=True);args=a.parse_args()
 expert=args.expert
 out=DEST/'workers'/expert
 out.mkdir(parents=True,exist_ok=True)
 lock=(out/'supervisor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 statepath=out/'supervisor-state.json'
 if statepath.exists():raise RuntimeError('Continuation already owns this expert; no duplicate')
 parent=json.loads((SOURCE/'dispatch.json').read_text())
 prior=SOURCE/'workers'/expert/'supervisor-state.json'
 state=dict(expert=expert,owner_pid=os.getpid(),started_utc=now().isoformat(),stage='waiting_for_original',status='waiting',source=str(SOURCE.relative_to(ROOT)),original_owner_pid=None,deadline_utc=None,completed=[],held_partial=[],batches=[],holdout_labels_evaluated=False,automatic_retries=0)
 def record(stage=None,status=None,**kw):
  if stage:state['stage']=stage
  if status:state['status']=status
  state.update(kw,updated_utc=now().isoformat());atomic(statepath,state)
 record()
 try:
  original_end=datetime.fromisoformat(parent['admission_deadline_utc'])
  wait_until=original_end+timedelta(hours=10)
  while True:
   if now()>wait_until:
    record('original_drain_timeout',status='blocked',error='Original owner failed to terminate within bounded wait; no scientific work started',finished_utc=now().isoformat());return
   if prior.exists():
    d=json.loads(prior.read_text())
    state['original_owner_pid']=d['owner_pid']
    if d['status']=='failed':
     record('original_failed',status='blocked',error=d.get('error','unknown'),finished_utc=now().isoformat());return
    if d['status'] in TERMINAL and not alive(d['owner_pid']):break
   time.sleep(25)
  while not power():
   if now()>wait_until:
    record('no_ac',status='blocked',finished_utc=now().isoformat());return
   record('waiting_for_ac');time.sleep(60)
  frozen=[]
  for fn in parent['protocols']:
   protocol=json.loads((SOURCE/fn).read_text())
   frozen.extend(protocol['endpoint_records'])
  assert len(frozen)==80 and len({x['reaction'] for x in frozen})==80
  old_done={}
  for f in (SOURCE/'workers'/expert).rglob('pipeline.json'):
   rid=f.parent.name
   if rid in old_done: raise ValueError(f'Original duplicate result {rid}')
   old_done[rid]=f
  partial=set()
  for dirname in (SOURCE/'workers'/expert).glob('batch-*/'+expert+'/*'):
   if dirname.is_dir() and dirname.name.startswith('rxn') and dirname.name not in old_done:
    partial.add(dirname.name)
  order={x['reaction']:x for x in frozen}
  assert set(old_done)<=set(order) and partial<=set(order)
  missing=[x for x in frozen if x['reaction'] not in old_done and x['reaction'] not in partial]
  state['held_partial']=sorted(partial)
  state['original_finished']=len(old_done)
  state['remaining']=len(missing)
  state['previously_completed']=sorted(old_done)
  if not missing:
   record('no_remaining',status='completed',finished_utc=now().isoformat());return
  # Frozen ID selection comes exclusively from already-recorded original endpoint list.
  budget_end=now()+timedelta(hours=12)
  state['deadline_utc']=budget_end.isoformat()
  batches=[missing[i:i+10] for i in range(0,len(missing),10)]
  q=SOURCE/'protocol-00.json'
  original=json.loads(q.read_text())
  (out/'protocols').mkdir()
  for idx,batch in enumerate(batches):
   cfg={**original,'version':'matched-scale-search-20261208-continuation','experts':[expert],
    'endpoint_records':batch,'selection':'Frozen previous 80 meta-development endpoints, remove only completed or partial original evidence; no result-driven addition/reordering; no automatic science retries.',
    'frozen_at_utc':now().isoformat(),'source_protocol_directory':str(SOURCE.relative_to(ROOT)),
    'admission_deadline_utc':budget_end.isoformat(),'retries':0,'holdout_labels_evaluated':False}
   atomic(out/'protocols'/f'protocol-{idx:02d}.json',cfg)
  record('admitting',status='running',planned=len(missing),planned_batches=len(batches))
  env=os.environ.copy();env.update(OMP_NUM_THREADS='3',MKL_NUM_THREADS='3',OPENBLAS_NUM_THREADS='3',VECLIB_MAXIMUM_THREADS='3',PYTHONUNBUFFERED='1')
  for idx,batch in enumerate(batches):
   if now()>=budget_end:
    record('admission_deadline_reached',status='completed',finished_utc=now().isoformat());return
   if not power():
    record('no_ac_before_batch',status='paused_no_ac',finished_utc=now().isoformat());return
   protocol=out/'protocols'/f'protocol-{idx:02d}.json'
   command=['/usr/bin/caffeinate','-i','/usr/bin/nice','-n','15',str(PYTHON),'-u',str(WORKER),'--expert',expert,'--protocol',str(protocol),
    '--output',str(out/f'batch-{idx:02d}'),'--device','cpu','--deadline-utc',budget_end.isoformat(),'--max-hours','3']
   row={'batch':idx,'reaction_ids':[x['reaction'] for x in batch],'started_utc':now().isoformat(),'returncode':None}
   state['batches'].append(row);record('batch_running',batch_index=idx)
   with (out/f'batch-{idx:02d}.log').open('x') as f:
    proc=subprocess.run(command,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
   row['returncode']=proc.returncode;row['finished_utc']=now().isoformat()
   stage_file=out/f'batch-{idx:02d}'/expert/'state.json'
   if stage_file.exists():
    st=json.loads(stage_file.read_text());row['worker_stage']=st.get('stage');row['completed']=st.get('completed',[])
    state['completed']+=row['completed']
   record('batch_terminal')
   if proc.returncode:
    record('worker_failed',status='failed',error=f'Batch {idx} exit {proc.returncode}; no retry',finished_utc=now().isoformat());return
  record('all_admitted_and_exhausted',status='completed',finished_utc=now().isoformat())
 except BaseException as e:
  record('exception',status='failed',error=f'{type(e).__name__}: {e}',finished_utc=now().isoformat())
  raise
if __name__=='__main__':main()
