"""Frozen 4096-reaction × 8-frame MACE growth experiment (OMEN CUDA, Dec 7)."""
import collections
from datetime import datetime,timezone
import fcntl
import gc
import json
import os
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq
from ase.io import read,write

from model_study_data import ROOT,COLUMNS,sample_reaction,save_json
from model_growth_data import excluded_roles
from prepare_research_data import formula_splits,training_atoms
from transition1x_data import final_band_indices
from run_model_study import train,benchmark

NAME='coverage4096x8-20261207-r2'
DATA=ROOT/'data'/NAME
OUT=ROOT/'results'/NAME
MODELS=ROOT/'models'/NAME
SRC=[ROOT/f'data/raw/transition1x_train_{i:02d}.parquet' for i in range(13)]
METRIC_KEYS=('barrier_mae_eV','force_component_rmse_eV_per_A','ts_region_force_component_rmse_eV_per_A')
def now():return datetime.now(timezone.utc).isoformat()
def load(p):return json.loads(Path(p).read_text())
def get_protocol():
 old=load(ROOT/'configs/v0.10.0.json')
 old_partition=load(ROOT/'configs/v0.10.0_partitions.json')
 p4096=load(ROOT/'results/equal-budget-20261127/partition.json')
 m4096=load(ROOT/'data/equal-budget-20261127/manifest.json')
 oldm=load(ROOT/'data/v0.10.0/manifest.json')
 ids=[int(s) for s in p4096['training_ids']]
 prev=set(map(int,old_partition['datasets']['2048']))
 assert len(ids)==4096 and set(map(int,p4096['prior_ids']))==prev
 assert set(map(int,p4096['new_ids']))==set(ids)-prev
 assert len(m4096['records'])==4096*4 and len(oldm['datasets']['coverage2048'])==2048*8
 assert set(map(int,oldm['partition']['datasets']['2048']))==prev
 assert all(x.exists() for x in SRC)
 roles=load(ROOT/'configs/v0.7.0_partitions.json')
 older=load(ROOT/'configs/v0.3.0_partitions.json')
 oldsearch=load(ROOT/'configs/v0.5.0_reactions.json')
 excluded=set().union(*excluded_roles(roles,older,oldsearch).values())
 assert not (set(ids)&excluded),'Evaluation role leaked into training'
 assert old['source_revision']==old_partition['protocol']['source_revision']
 training=dict(old['training'])
 assert training['epochs']==20 and training['batch_size']==4 and training['dtype']=='float64' and training['device']=='cuda'
 return dict(version=NAME,created_at_utc=now(),source_revision=old['source_revision'],
    data_role='public Transition1x official train; existing 4096 reaction IDs; preserve all original 2048x8 training frames, and all 4096x4 labels from the other 2048 added reactions; the 4096x4 old-group fids may differ',
    base_2048_dataset='data/v0.10.0/coverage2048.extxyz',
    base_4096x4_dataset='data/equal-budget-20261127/coverage4096x4.extxyz',
    frozen_4096_partition='results/equal-budget-20261127/partition.json',
    training_ids=ids,prior_2048_ids=sorted(prev),new_2048_ids=sorted(set(ids)-prev),
    source_shards=[str(p.relative_to(ROOT)) for p in SRC],
    labels_per_reaction=8,total_train_labels=32768,
    selection='Old 2048x8 frames preserved unchanged; for 2048 new reactions retain their 4096x4 labels and add 4 new unique frames by fixed sample_reaction path8 order then final-band order then full history. Earlier 4096x4 frames for the old 2048 reactions are not fully nested and are not claimed retained. No validation/meta/holdout labels used.',
    training=training,model='MACE MH-1/omol existing architecture (parameters unchanged)',
    training_seeds=[20261116,20261117],
    second_seed_gate='Run the second predeclared seed only if seed0 strictly improves validation60 barrier MAE vs frozen 2048s0 while not worsening its path/TS force RMSE; otherwise stop. No search over more seeds.',
    result_scope='Retrospective model-development; validation60 selection, meta128 diagnostics. Prospective 64+64 kept sealed.',
    automatic_retries=0,holdout_labels_evaluated=False,training_merge_authorized=False)

def prepare(protocol,update):
 DATA.mkdir(parents=True,exist_ok=False)
 ids=protocol['training_ids'];prev=set(protocol['prior_2048_ids']);new=protocol['new_2048_ids']
 oldatoms=read(ROOT/protocol['base_2048_dataset'],index=':')
 oldm=load(ROOT/'data/v0.10.0/manifest.json')['datasets']['coverage2048']
 assert len(oldatoms)==len(oldm)==16384
 grouped={};chosen={}
 for atoms,idrec in zip(oldatoms,oldm,strict=True):
  sid,fid=int(idrec['sid']),int(idrec['fid'])
  assert sid in prev and atoms.info['reaction']==f'rxn{sid:04d}' and int(atoms.info['source_frame'])==fid
  grouped.setdefault(sid,[]).append(atoms)
  chosen.setdefault(sid,[]).append(fid)
 del oldatoms;gc.collect()
 old4=read(ROOT/protocol['base_4096x4_dataset'],index=':')
 labels4=load(ROOT/'data/equal-budget-20261127/manifest.json')['records']
 assert len(old4)==len(labels4)==16384
 newold={};newoldfids={};prior_four={}
 for atoms,record in zip(old4,labels4,strict=True):
  sid,fid=int(record['sid']),int(record['fid'])
  assert atoms.info['reaction']==f'rxn{sid:04d}' and int(atoms.info['source_frame'])==fid
  if sid in prev:
   prior_four.setdefault(sid,set()).add(fid)
  else:
   newold.setdefault(sid,[]).append(atoms);newoldfids.setdefault(sid,[]).append(fid)
 assert set(newold)==set(new)
 prior_four_overlap=sum(len(fs & set(chosen[sid])) for sid,fs in prior_four.items())
 assert prior_four_overlap>0
 del old4;gc.collect()
 allowed=formula_splits()['train']
 records_extra={};frame_count=0
 for offset in range(0,len(new),64):
  batch=sorted(new[offset:offset+64])
  table=pq.read_table(SRC,columns=COLUMNS,filters=[('sid','in',batch)],use_threads=False).sort_by([('sid','ascending'),('fid','ascending')])
  counts=collections.Counter(table['sid'].to_pylist());start=0
  for sid in batch:
   rows=table.slice(start,counts[sid]).to_pylist();start+=counts[sid]
   assert len(rows)>=16 and [r['fid'] for r in rows]==list(range(len(rows)))
   assert all(r['atomic_numbers']==rows[0]['atomic_numbers'] for r in rows)
   fixed=newoldfids[sid];assert len(fixed)==len(set(fixed))==4
   assert all(fid in range(len(rows)) for fid in fixed)
   anchor=int(np.random.default_rng(20261207+sid).integers(len(rows)))
   path8=sample_reaction(rows,anchor,20261207+sid)['path2048']
   candidates=list(dict.fromkeys(path8+final_band_indices(len(rows)).tolist()+list(range(len(rows)))))
   extra=[fid for fid in candidates if fid not in fixed][:4]
   assert len(extra)==4 and len(set(extra)|set(fixed))==8
   extra_atoms=[training_atoms(rows[fid],'train',allowed) for fid in extra]
   grouped[sid]=newold[sid]+extra_atoms
   chosen[sid]=fixed+extra
   records_extra[str(sid)]=dict(fixed=fixed,new=extra,complete_source_frames=len(rows))
   frame_count+=4
  del table;gc.collect()
  update('preparing',prepared_new_reactions=min(offset+64,len(new)),new_labels=frame_count)
 assert frame_count==8192 and set(grouped)==set(ids)
 path=DATA/'coverage4096x8.extxyz';identities=[]
 for offset in range(0,len(ids),128):
  block=ids[offset:offset+128]
  arr=[a for sid in block for a in grouped[sid]]
  assert len(arr)==len(block)*8
  write(path,arr,append=offset>0)
  identities += [dict(sid=sid,fid=fid) for sid in block for fid in chosen[sid]]
  update('writing_dataset',written_reactions=offset+len(block))
 assert len(identities)==32768 and len({(r['sid'],r['fid']) for r in identities})==32768
 assert set(map(int,ids))==set(chosen)
 assert all(len(v)==8 for v in chosen.values())
 # Read back a boundary block, plus full deterministic identity/frame counts via ASE extxyz indexing.
 from ase.io import iread
 total=0
 for atoms,r in zip(iread(path,index=':'),identities,strict=True):
  assert atoms.info['reaction']==f"rxn{r['sid']:04d}" and int(atoms.info['source_frame'])==r['fid']
  assert np.isfinite(float(atoms.info['REF_energy'])) and np.isfinite(atoms.arrays['REF_forces']).all()
  total+=1
 assert total==32768
 manifest=dict(version=NAME,created_at_utc=now(),train_labels=total,reactions=4096,
     records=identities,new_2048_selection=records_extra,older_2048_fids_preserved=True,
     prior_4096x4_old2048_overlap=prior_four_overlap,
     prior_4096x4_old2048_total=8192,
     older_4096x4_fids_preserved_for_new2048=True,holdout_labels_evaluated=False)
 save_json(DATA/'manifest.json',manifest)
 update('data_prepared',train_labels=total,manifest=str((DATA/'manifest.json').relative_to(ROOT)))
 return path

def main():
 OUT.mkdir(parents=True,exist_ok=False)
 lock=(OUT/'runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 state=dict(owner_pid=os.getpid(),host='OMEN',started_at_utc=now(),stage='initial',status='running',
      models=[],holdout_labels_evaluated=False,automatic_retries=0,training_merge_authorized=False)
 def update(stage,**kw):
  state.update(stage=stage,updated_at_utc=now(),**kw)
  save_json(OUT/'state.json',state)
 try:
  protocol=get_protocol();save_json(OUT/'protocol.json',protocol)
  update('preflight',dataset_reactions=4096,labels=32768)
  import torch
  assert torch.cuda.is_available(), 'CUDA must be online'
  torch.set_num_threads(4)
  from run_model_growth import wait_for_cuda
  locks=wait_for_cuda({'predecessor_wait_hours':12},update)
  for rel in ['results/v0.10.0/runner.lock','results/ts-weight-20261126/runner.lock','results/equal-budget-20261127/runner.lock']:
   f=(ROOT/rel).open('a')
   try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:raise RuntimeError(f'Existing CUDA owner lock busy: {rel}')
   locks.append(f)
  path=prepare(protocol,update)
  base=load(ROOT/'results/v0.10.0/state.json')['attempts']['mh1_coverage2048_s0']['validation']
  equal=load(ROOT/'results/equal-budget-20261127/state.json')['validation']
  save_json(OUT/'comparison_baselines.json',dict(coverage2048s0=base,coverage4096x4s0=equal))
  settings=load(ROOT/'configs/v0.10.0.json')
  for i,seed in enumerate(protocol['training_seeds']):
   if i==1:
    earlier=state['models'][0]
    v=earlier.get('validation',{})
    passes=(earlier.get('status')=='completed' and v['barrier_mae_eV']<base['barrier_mae_eV']
       and v['force_component_rmse_eV_per_A']<=base['force_component_rmse_eV_per_A']
       and v['ts_region_force_component_rmse_eV_per_A']<=base['ts_region_force_component_rmse_eV_per_A'])
    save_json(OUT/'second_seed_gate.json',dict(passed=passes,criterion=protocol['second_seed_gate'],
       baseline=base,candidate=v,checked_at_utc=now()))
    if not passes:
     update('completed_guard_declined',status='completed',finished_at_utc=now(),
         conclusion='4096x8 seed0 failed guarded improvement; no second-seed compute was authorized by protocol')
     return
   name=f'mh1_coverage4096x8_s{i}'
   experiment=dict(name=name,dataset='coverage4096x8',train_size=32768,
     train_file=str(path.relative_to(ROOT)),seed=seed,
     model_file=f'models/{NAME}/{name}.model')
   rec={'name':name,'status':'running','started_at_utc':now(),'seed':seed}
   state['models'].append(rec);update('training_model',current=name)
   runs=[]
   train(experiment,settings,runs,output_root=OUT,manifest_path=OUT/f'training/{name}/manifest.json',state_writer=update)
   assert len(runs)==1 and runs[0]['trained_epochs']==20, 'Training must finish all 20 epochs'
   rec['training']=runs[0]
   for role,count in [('validation',60),('meta_development',128)]:
    update('evaluating',current=name,split=role)
    result=benchmark(f'{role}/{name}',[name],{name:str(ROOT/experiment['model_file'])},
       role=role,count=count,output_root=OUT)['models'][name]['aggregate']
    assert all(np.isfinite(result[k]) for k in METRIC_KEYS)
    rec[role]=result
   rec.update(status='completed',finished_at_utc=now())
   update('model_completed',current=name)
  update('completed',status='completed',finished_at_utc=now())
 except BaseException as e:
  update('failed',status='failed',error=f'{type(e).__name__}: {e}',finished_at_utc=now())
  raise
if __name__=='__main__':main()
