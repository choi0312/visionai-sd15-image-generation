"""Independent cosine arithmetic, group statistics, file/pixel hashes and replay checks."""
from pathlib import Path
from collections import Counter
import os,json,math,statistics,hashlib
import numpy as np
from PIL import Image
ROOT=Path(os.environ.get('VISIONAI_ROOT',str(Path(__file__).resolve().parents[1])));R=ROOT/'results';I=ROOT/'images'
load=lambda f:json.loads((R/f).read_text())
rows=load('generations.json');protocol=load('protocol.json');m=load('metrics.json');rep=load('reproducibility.json');traj=load('trajectory.json');env=load('environment.json')
assert len(rows)==15 and Counter(r['condition'] for r in rows)=={c:3 for c in 'ABCDE'}
assert {(r['condition'],r['seed']) for r in rows}=={(c,s) for c in 'ABCDE' for s in [42,123,2026]}
assert protocol['training']['gradient_updates']==env['grad_updates']==0 and env['safety_checker_enabled']
features=np.load(R/'clip_features.npz');noise=np.load(R/'initial_latents.npz');noise_hash=load('initial_latent_hashes.json')
assert features['image_features'].shape==(15,512) and features['text_feature'].shape==(1,512)
t=features['text_feature'][0].tolist();tn=math.sqrt(math.fsum(v*v for v in t));cosines=[]
for row,key,x in zip(rows,features['keys'],features['image_features']):
 assert key==row['condition']+'_'+str(row['seed'])
 a=x.tolist();cos=math.fsum(u*v for u,v in zip(a,t))/(math.sqrt(math.fsum(v*v for v in a))*tn);cosines.append(cos)
 assert abs(cos-row['clip_cosine_fixed_brief'])<3e-7
 path=I/row['image'];im=Image.open(path).convert('RGB');assert im.size==(512,512)
 assert hashlib.sha256(path.read_bytes()).hexdigest()==row['png_sha256']
 assert hashlib.sha256(np.asarray(im).tobytes()).hexdigest()==row['pixel_sha256']
 seed=str(row['seed']);assert hashlib.sha256(noise[seed].tobytes()).hexdigest()==row['initial_latent_sha256']==noise_hash[seed]
 assert noise[seed].shape==(1,4,64,64)
for g in m['conditions']:
 selected=[r for r in rows if r['condition']==g['id']]
 for field,mean,sd in [('seconds','seconds_mean','seconds_sample_sd'),('clip_cosine_fixed_brief','clip_cosine_mean','clip_cosine_sample_sd')]:
  vals=[r[field] for r in selected]
  assert abs(statistics.mean(vals)-g[mean])<1e-12 and abs(statistics.stdev(vals)-g[sd])<1e-12
original=np.asarray(Image.open(I/'D_seed42.png').convert('RGB'));replay=np.asarray(Image.open(I/'replay_D_seed42.png').convert('RGB'));d=original.astype(np.int16)-replay.astype(np.int16)
assert bool(np.array_equal(original,replay))==rep['pixel_identical']
assert float(np.abs(d).mean())==rep['pixel_mae_0_255'] and int(np.abs(d).max())==rep['max_channel_abs_error']
assert int(np.count_nonzero(d))==rep['changed_channels']
assert hashlib.sha256(replay.tobytes()).hexdigest()==rep['replay_pixel_sha256']
lat=np.load(R/'trajectory_latents.npz');assert np.array_equal(lat['0'],noise['42'])
for r in traj['steps']:
 assert hashlib.sha256(lat[str(r['completed_updates'])].tobytes()).hexdigest()==r['latent_sha256']
 assert hashlib.sha256((I/r['image']).read_bytes()).hexdigest()==r['png_sha256']
final=np.asarray(Image.open(I/'trajectory_step30.png').convert('RGB'))
assert bool(np.array_equal(final,replay))==traj['final_decode_matches_replay']
assert env['primary_flagged_count']==sum(r['nsfw_flag'] for r in rows)
report={'status':'passed','max_independent_cosine_abs_error':max(abs(x-r['clip_cosine_fixed_brief']) for x,r in zip(cosines,rows)),'replay_pixel_identical':rep['pixel_identical'],
 'checks':['15 primary outputs; 5 conditions x 3 seeds','same initial latent bytes for every matched seed','15 full 512x512 PNG and pixel hashes','CLIP cosine via independent float64 math.fsum dot/norm arithmetic','means and sample SD via Python statistics','replay RGB equality/MAE/max difference','trajectory initial latent and final decode consistency','safety-check flag counts and zero gradient updates'],
 'sha256':{f:hashlib.sha256((R/f).read_bytes()).hexdigest() for f in ['generations.json','clip_features.npz','initial_latents.npz','trajectory_latents.npz','metrics.json']}}
(R/'verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
