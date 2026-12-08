"""After-training bounded paired CUDA searches; no GPU overlap or science retry."""
import json
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime,timezone,timedelta

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/coordination/coverage4096x8-search-20261208'
DISPATCH=OUT/'dispatch.json'
STATE=OUT/'state.json'
TRAIN=ROOT/'results/coverage4096x8-20261207-r2/state.json'
TERMINAL={'completed','completed_guard_declined'}
def now():return datetime.now(timezone.utc)
def save(obj):
 p=STATE.with_suffix('.json.tmp');p.write_text(json.dumps(obj,indent=2)+'\n');p.replace(STATE)
def cuda_used():
 a=subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True,capture_output=True,timeout=10)
 if a.returncode:raise RuntimeError(f'GPU query error {a.stderr[:200]}')
 return int(a.stdout.strip().splitlines()[0].strip())
def main():
 if not OUT.is_dir() or not DISPATCH.is_file(): raise RuntimeError('Frozen dispatch not deployed')
 c=json.loads(DISPATCH.read_text())
 l=(OUT/'owner.lock').open('a');fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if STATE.exists():raise RuntimeError('Existing own state: no relaunch')
 state={'owner_pid':os.getpid(),'started_utc':now().isoformat(),'stage':'wait_training_terminal','status':'waiting','completed_pairs':[], 'active_arm':None,'training_merge_authorized':False,'holdout_labels_evaluated':False}
 def update(stage=None,status=None,**kwargs):
  if stage:state['stage']=stage
  if status:state['status']=status
  state.update(kwargs,updated_utc=now().isoformat());save(state)
 update()
 try:
  wait_end=now()+timedelta(hours=float(c['wait_training_terminal_hours']))
  handles=[]
  while True:
   if now()>=wait_end:
    update('predecessor_timeout',status='blocked',reason='Training did not drain before bounded wait',finished_utc=now().isoformat());return
   prior=json.loads(TRAIN.read_text()) if TRAIN.exists() else None
   if prior and prior['status']=='failed':
    update('predecessor_failed',status='blocked',error=prior.get('error'),finished_utc=now().isoformat());return
   if prior and prior['status']=='completed':
    if prior.get('stage') not in TERMINAL:
     update('unrecognized_terminal_training',status='blocked',stage_from_train=prior.get('stage'),finished_utc=now().isoformat());return
    names=[r.get('name') for r in prior.get('models',[]) if r.get('status')=='completed']
    if 'mh1_coverage4096x8_s0' not in names:
     update('unvalidated_first_seed',status='blocked',finished_utc=now().isoformat());return
    for path in [ROOT/c['training_run_state'].replace('state.json','runner.lock'), ROOT/'results/v0.10.0/runner.lock',ROOT/'results/ts-weight-20261126/runner.lock',ROOT/'results/equal-budget-20261127/runner.lock']:
     f=path.open('a');
     try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
     except BlockingIOError:
      f.close();break
     handles.append(f)
    else:break
    for f in handles:f.close()
    handles=[]
   time.sleep(40)
  import torch
  assert torch.cuda.is_available(),'CUDA missing'
  for key in ['new_model_path','baseline_model_path']:
   assert (ROOT/c[key]).is_file(),f'Missing standard model: {c[key]}'
  assert cuda_used()<2000,'GPU unexpectedly busy after training; no conflicting second job'
  source=json.loads((ROOT/c['protocol_path']).read_text())
  ids=[x['reaction'] for x in source['endpoint_records']]
  assert ids==c['paired_reactions'] and len(ids)==len(set(ids))==16
  assert source['experts']==['coverage2048s0','coverage4096x8_s0']
  deadline=now()+timedelta(hours=float(c['max_new_admission_hours']))
  state.update(status='running',admission_deadline_utc=deadline.isoformat(),training_status=prior['stage'],baseline=c['baseline_model_path'],new_model=c['new_model_path'])
  update('ready_to_admit')
  for idx,entry in enumerate(source['endpoint_records']):
   if now()>=deadline:
    update('admission_deadline_reached',status='completed',finished_utc=now().isoformat());return
   if cuda_used()>2000:
    update('gpu_conflict',status='blocked',index=idx,reason='Another GPU workload used >2GB before next pair',finished_utc=now().isoformat());return
   path=OUT/'pairs'/f'{idx:02d}-{entry["reaction"]}'
   path.mkdir(parents=True,exist_ok=False)
   cfg={**source,'endpoint_records':[entry],'paired_trial_index':idx,'paired_trial_reaction':entry['reaction']}
   (path/'protocol.json').write_text(json.dumps(cfg,indent=2)+'\n')
   rec={'index':idx,'reaction':entry['reaction'],'started_utc':now().isoformat(),'arms':[]}
   state['active_pair']=rec
   update('pair_admitted',index=idx,reaction=entry['reaction'])
   for expert in source['experts']:
    cmd=[sys.executable,'-u',str(ROOT/c['worker_script']),'--expert',expert,'--protocol',str(path/'protocol.json'), '--output',str(path/'workers'),'--device','cuda', '--max-hours',str(c['max_single_arm_hours'])]
    state['active_arm']=expert
    update('arm_running')
    start=time.perf_counter()
    with (path/f'{expert}.log').open('x') as log:
     try:p=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=float(c['max_unit_timeout_hours'])*3600)
     except subprocess.TimeoutExpired:
      rec['arms'].append(dict(expert=expert,returncode=None,status='wall_timeout',elapsed_seconds=time.perf_counter()-start))
      update('arm_timeout',status='failed',error='One finite arm exceeded wall budget; no retry',finished_utc=now().isoformat());return
    pipeline=path/'workers'/expert/entry['reaction']/'pipeline.json'
    result=json.loads(pipeline.read_text()) if pipeline.exists() else None
    rec['arms'].append(dict(expert=expert,returncode=p.returncode,elapsed_seconds=time.perf_counter()-start,
      strict_mlip_success=result.get('strict_mlip_success') if result else None,
      saddle_irc_and_stable_minima=result.get('saddle_irc_and_stable_minima') if result else None,
      worker_result_available=result is not None))
    if p.returncode or not result:
     update('arm_failed',status='failed',error=f'{expert} exit {p.returncode} or missing pipeline. No retry.',finished_utc=now().isoformat());return
   state['completed_pairs'].append(rec)
   state['active_pair']=None;state['active_arm']=None
   update('pair_completed')
  update('all_pairs_completed',status='completed',finished_utc=now().isoformat())
 except BaseException as e:
  update('failed',status='failed',error=f'{type(e).__name__}: {e}',finished_utc=now().isoformat());raise
if __name__=='__main__':main()
