"""Summarize actual SD1.5 images and frozen-brief evaluation without selecting best seeds."""
from pathlib import Path
import os,json,platform,importlib.metadata as md
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(os.environ.get('VISIONAI_ROOT',str(Path(__file__).resolve().parents[1])));R=ROOT/'results';I=ROOT/'images';F=ROOT/'figures';F.mkdir(exist_ok=True)
rows=json.loads((R/'generations.json').read_text());protocol=json.loads((R/'protocol.json').read_text());conds=protocol['conditions'];seeds=protocol['seeds']
assert len(rows)==15
lookup={(r['condition'],r['seed']):r for r in rows}
groups=[]
for c in conds:
 a=[lookup[c['id'],s] for s in seeds]
 groups.append({**c,'n':3,'clip_cosine_mean':float(np.mean([r['clip_cosine_fixed_brief'] for r in a])),'clip_cosine_sample_sd':float(np.std([r['clip_cosine_fixed_brief'] for r in a],ddof=1)),
  'seconds_mean':float(np.mean([r['seconds'] for r in a])),'seconds_sample_sd':float(np.std([r['seconds'] for r in a],ddof=1))})
pairs={}
for name,a,b in [('detail_minus_basic_10','C','A'),('detail_minus_basic_30','D','B'),('steps30_minus10_basic','B','A'),('steps30_minus10_detailed','D','C'),('guidance7p5_minus3_detailed30','D','E')]:
 d=[lookup[a,s]['clip_cosine_fixed_brief']-lookup[b,s]['clip_cosine_fixed_brief'] for s in seeds]
 pairs[name]={'seeds':seeds,'differences':d,'mean_difference':float(np.mean(d)),'positive_count':sum(x>0 for x in d)}
metrics={'conditions':groups,'paired_cosine_differences':pairs,'metric':'Raw fixed-brief CLIP ViT-B/32 cosine, range -1 to 1; no rescaling or probability interpretation.',
 'n_primary_outputs':15,'n_seeds_per_condition':3,'replay_excluded':True,'sample_sd_ddof':1,'scope':'One mug brief, two prompts, one checkpoint and three matched seeds; no population significance, FID/IS or formal human-rating study.'}
(R/'metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2)+'\n')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
def picture(cid,s):return Image.open(I/lookup[cid,s]['image']).convert('RGB')
def save(fig,name):fig.savefig(F/name,bbox_inches='tight',pad_inches=.08);plt.close(fig)
fig,axs=plt.subplots(1,4,figsize=(12,3.45))
for ax,c in zip(axs,conds[:4]):
 ax.imshow(picture(c['id'],42));ax.set_title(f'{c["id"]}  {c["prompt"].title()}\n{c["steps"]} steps',fontsize=14);ax.axis('off')
fig.tight_layout(w_pad=.3);save(fig,'prompt_step_grid.png')
fig,axs=plt.subplots(1,2,figsize=(10,2.7));pos=np.arange(5)
for ax,key,sd,title in zip(axs,['clip_cosine_mean','seconds_mean'],['clip_cosine_sample_sd','seconds_sample_sd'],['Fixed-brief CLIP cosine','Whole pipeline time (seconds)']):
 vals=[g[key] for g in groups];ax.bar(pos,vals,color=['#8c9eb0','#607b91','#58a18d','#2d7a67','#c89445'],yerr=[g[sd] for g in groups],capsize=3,width=.64)
 for j,c in enumerate(conds):
  samples=[lookup[c['id'],s]['clip_cosine_fixed_brief' if key.startswith('clip') else 'seconds'] for s in seeds]
  ax.scatter([j-.09,j,j+.09],samples,s=13,color='#202020',zorder=3)
  label_y=max(max(samples),vals[j]+groups[j][sd])+max(vals)*.05
  ax.text(j,label_y,f'{vals[j]:.3f}' if key.startswith('clip') else f'{vals[j]:.2f}',ha='center',fontsize=9)
 ax.set_xticks(pos,[c['id'] for c in conds]);ax.set_title(title,fontsize=11);ax.set_ylim(0,max(.45 if key.startswith('clip') else 1,max(vals)*1.3));ax.tick_params(labelsize=9)
fig.tight_layout(w_pad=1.0);save(fig,'condition_comparison.png')
fig,axs=plt.subplots(1,4,figsize=(12,3.2))
for ax,step in zip(axs,[0,10,20,30]):
 ax.imshow(Image.open(I/f'trajectory_step{step}.png'));ax.set_title(f'{step} DDIM updates',fontsize=14);ax.axis('off')
fig.tight_layout(w_pad=.25);save(fig,'denoising_trajectory.png')
fig,axs=plt.subplots(1,3,figsize=(10,3.35))
for ax,s in zip(axs,seeds):ax.imshow(picture('D',s));ax.set_title(f'D  seed {s}',fontsize=13);ax.axis('off')
fig.tight_layout(w_pad=.3);save(fig,'seed_variation.png')
fig,axs=plt.subplots(1,2,figsize=(7,3.4))
for ax,cid in zip(axs,['D','E']):
 c=next(c for c in conds if c['id']==cid);ax.imshow(picture(cid,42));ax.set_title(f'{cid}  guidance {c["guidance"]}',fontsize=13);ax.axis('off')
fig.tight_layout();save(fig,'guidance_comparison.png')
fig,axs=plt.subplots(5,3,figsize=(9,15))
for i,c in enumerate(conds):
 for j,s in enumerate(seeds):
  ax=axs[i,j];ax.imshow(picture(c['id'],s));ax.set_title(f'{c["id"]} | seed {s} | cosine {lookup[c["id"],s]["clip_cosine_fixed_brief"]:.3f}',fontsize=10);ax.axis('off')
fig.tight_layout(h_pad=.6,w_pad=.4);save(fig,'all_primary_outputs.png')
selection={'main_grid':{'conditions':['A','B','C','D'],'seed':42,'rule':'Seed42 selected in the initial protocol, not chosen by scores.'},'seed_strip':{'condition':'D','seeds':seeds},'guidance_examples':{'conditions':['D','E'],'seed':42},'trajectory':{'condition':'D','seed':42,'completed_updates':[0,10,20,30]},'all_primary_outputs':'All 15 primary images are included; replay and warmup excluded from condition means.'}
(R/'selected_examples.json').write_text(json.dumps(selection,indent=2)+'\n')
(R/'plot_environment.json').write_text(json.dumps({'python':platform.python_version(),'packages':{p:md.version(p) for p in ['numpy','Pillow','matplotlib']},'scope':'Local plotting of downloaded Colab inference outputs.'},indent=2)+'\n')
print('ANALYSIS_DONE',json.dumps(metrics),flush=True)
