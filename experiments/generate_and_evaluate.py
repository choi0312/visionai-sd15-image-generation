"""Frozen SD1.5 sampling, matched noise experiments, replay, and fixed-brief CLIP cosine."""
from pathlib import Path
import os,json,time,random,platform,hashlib,threading,importlib.metadata as md
os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import numpy as np,torch
from PIL import Image
from diffusers import StableDiffusionPipeline,DDIMScheduler
from diffusers.models.attention_processor import AttnProcessor
from transformers import CLIPModel,CLIPProcessor
ROOT=Path(os.environ.get('VISIONAI_ROOT','/content/visionai_week14'));R=ROOT/'results';I=ROOT/'images';R.mkdir(parents=True,exist_ok=True);I.mkdir(exist_ok=True)
MODEL='stable-diffusion-v1-5/stable-diffusion-v1-5';REV='451f4fe16113bff5a5d2269ed5ad43b0592e9a14'
CLIP='openai/clip-vit-base-patch32';CREV='3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268'
SEEDS=[42,123,2026]
PROMPTS={'basic':'a ceramic mug','detailed':'a product photograph of a single matte red ceramic mug with one handle, centered on a plain white background, soft studio lighting'}
TARGET='A product photograph of a single red ceramic mug on a white background.'
CONDITIONS=[{'id':'A','prompt':'basic','steps':10,'guidance':7.5},{'id':'B','prompt':'basic','steps':30,'guidance':7.5},
 {'id':'C','prompt':'detailed','steps':10,'guidance':7.5},{'id':'D','prompt':'detailed','steps':30,'guidance':7.5},{'id':'E','prompt':'detailed','steps':30,'guidance':3.0}]
def write(p,o):p.write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def sha(b):return hashlib.sha256(b).hexdigest()
def pixel_sha(im):return sha(np.asarray(im.convert('RGB')).tobytes())
finished=threading.Event()
def heartbeat():
 while not finished.wait(20):print('RUNNING_HEARTBEAT',flush=True)
threading.Thread(target=heartbeat,daemon=True).start()
assert torch.cuda.is_available(),'CUDA GPU required for this recorded protocol'
torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
protocol={'model':MODEL,'revision':REV,'precision':'float16','resolution':[512,512],'batch_size':1,'seeds':SEEDS,'prompts':PROMPTS,
 'conditions':CONDITIONS,'negative_prompt':'','scheduler':'DDIMScheduler from checkpoint configuration','eta':0.0,
 'noise':'CPU float32 torch.randn with a fresh torch.Generator seeded separately for each seed; cast to float16; identical cached latent cloned into every condition with that seed.',
 'execution_order':'15 jobs shuffled with Python random.Random(314159); one 2-step warmup excluded; one D/seed42 replay excluded from condition aggregates.',
 'replay':'Same device/dtype/model/settings/initial latent; compare raw RGB pixels; callback snapshots do not modify the sampled tensor.',
 'trajectory':'Replay D seed42: decode actual latents at initial noise and after 10,20,30 DDIM updates; these are VAE decodes of noisy latents, not clean-image predictions or a training curve.',
 'evaluation':{'model':CLIP,'revision':CREV,'dtype':'float32','target':TARGET,'metric':'Raw cosine between L2-normalized CLIP image/text embeddings; no logit_scale, no x100, no x2.5, no clipping; theoretical range -1 to 1.',
 'scope':'Same fixed brief for all images. Basic prompt omits red/white requirements; detailed prompt adds these requirements, so comparison tests brief specification, not synonymous rephrasing. Not accuracy, probability, aesthetic quality or full human evaluation.'},
 'training':{'gradient_updates':0,'external_input_images':0,'FID_IS':'Not computed: only 15 primary outputs and no matched real-image reference distribution.'}}
write(R/'protocol.json',protocol)
print('LOADING_SD15',MODEL,REV,flush=True)
pipe=StableDiffusionPipeline.from_pretrained(MODEL,revision=REV,variant='fp16',torch_dtype=torch.float16,use_safetensors=True,token=False).to('cuda')
pipe.unet.set_attn_processor(AttnProcessor());pipe.set_progress_bar_config(disable=True)
pipe.scheduler=DDIMScheduler.from_config(pipe.scheduler.config)
assert float(pipe.scheduler.init_noise_sigma)==1.0
assert pipe.safety_checker is not None
for mod in [pipe.unet,pipe.vae,pipe.text_encoder,pipe.safety_checker]:mod.eval().requires_grad_(False)
parts={'unet':sum(p.numel() for p in pipe.unet.parameters()),'vae':sum(p.numel() for p in pipe.vae.parameters()),'text_encoder':sum(p.numel() for p in pipe.text_encoder.parameters()),'safety_checker':sum(p.numel() for p in pipe.safety_checker.parameters())}
for name,component in [('unet',pipe.unet),('vae',pipe.vae),('text_encoder',pipe.text_encoder)]:
 cfg=component.config
 write(R/(name+'_config.json'),cfg.to_dict() if hasattr(cfg,'to_dict') else dict(cfg))
write(R/'scheduler_config.json',dict(pipe.scheduler.config));pipe.tokenizer.save_pretrained(R/'generator_tokenizer')
noise={seed:torch.randn((1,4,64,64),generator=torch.Generator(device='cpu').manual_seed(seed),dtype=torch.float32).to(torch.float16) for seed in SEEDS}
np.savez_compressed(R/'initial_latents.npz',**{str(k):v.numpy() for k,v in noise.items()})
noise_hash={str(k):sha(v.numpy().tobytes()) for k,v in noise.items()};write(R/'initial_latent_hashes.json',noise_hash)
def sample(cond,seed,callback=None):
 args={'prompt':PROMPTS[cond['prompt']],'negative_prompt':'','height':512,'width':512,'num_inference_steps':cond['steps'],'guidance_scale':cond['guidance'],
  'latents':noise[seed].clone().to('cuda'),'generator':torch.Generator(device='cpu').manual_seed(seed),'eta':0.0,'num_images_per_prompt':1,'output_type':'pil'}
 if callback is not None:args.update(callback_on_step_end=callback,callback_on_step_end_tensor_inputs=['latents'])
 return pipe(**args)
with torch.inference_mode():
 warm={**CONDITIONS[0],'steps':2};sample(warm,42)
torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
jobs=[(c,s) for c in CONDITIONS for s in SEEDS];random.Random(314159).shuffle(jobs)
write(R/'execution_order.json',[{'condition':c['id'],'seed':s} for c,s in jobs])
rows=[]
with torch.inference_mode():
 for c,seed in jobs:
  torch.cuda.synchronize();start=time.perf_counter();out=sample(c,seed);torch.cuda.synchronize();seconds=time.perf_counter()-start
  im=out.images[0].convert('RGB');filename=f'{c["id"]}_seed{seed}.png';im.save(I/filename)
  row={'condition':c['id'],'prompt_key':c['prompt'],'steps':c['steps'],'guidance':c['guidance'],'seed':seed,'image':filename,'seconds':seconds,
   'initial_latent_sha256':noise_hash[str(seed)],'pixel_sha256':pixel_sha(im),'png_sha256':sha((I/filename).read_bytes()),'nsfw_flag':bool(out.nsfw_content_detected[0]),'pixel_std':float(np.asarray(im).std())}
  rows.append(row);write(R/'generations.json',rows)
  print('GENERATED',json.dumps(row),flush=True)
 generation_peak=torch.cuda.max_memory_allocated()
 # Replay is excluded from all condition means, avoiding snapshot overhead in primary timing.
 snapshots={'0':noise[42].clone().numpy()};snapshot_steps=[]
 def capture(pipeline,step,timestep,kwargs):
  if step+1 in [10,20,30]:
   snapshots[str(step+1)]=kwargs['latents'].detach().cpu().numpy().copy();snapshot_steps.append({'completed_updates':step+1,'input_timestep':int(timestep)})
  return kwargs
 repeated=sample(CONDITIONS[3],42,capture);replay=repeated.images[0].convert('RGB');replay.save(I/'replay_D_seed42.png')
 original=Image.open(I/'D_seed42.png').convert('RGB');delta=np.asarray(original).astype(np.int16)-np.asarray(replay).astype(np.int16)
 replay_record={'condition':'D','seed':42,'pixel_identical':bool(np.array_equal(np.asarray(original),np.asarray(replay))),'pixel_mae_0_255':float(np.abs(delta).mean()),'max_channel_abs_error':int(np.abs(delta).max()),
  'changed_channels':int(np.count_nonzero(delta)),'original_pixel_sha256':pixel_sha(original),'replay_pixel_sha256':pixel_sha(replay),'replay_png_sha256':sha((I/'replay_D_seed42.png').read_bytes()),'nsfw_flag':bool(repeated.nsfw_content_detected[0])}
 write(R/'reproducibility.json',replay_record);np.savez_compressed(R/'trajectory_latents.npz',**snapshots)
 trajectory=[]
 for step,lat in snapshots.items():
  decoded=pipe.vae.decode(torch.from_numpy(lat).to('cuda')/pipe.vae.config.scaling_factor,return_dict=False)[0]
  im=pipe.image_processor.postprocess(decoded,output_type='pil')[0].convert('RGB');name=f'trajectory_step{step}.png';im.save(I/name)
  trajectory.append({'completed_updates':int(step),'image':name,'pixel_sha256':pixel_sha(im),'png_sha256':sha((I/name).read_bytes()),'latent_sha256':sha(lat.tobytes())})
 write(R/'trajectory.json',{'steps':trajectory,'scheduler_steps':snapshot_steps,'init_noise_sigma':float(pipe.scheduler.init_noise_sigma),'vae_scaling_factor':pipe.vae.config.scaling_factor,
  'final_decode_matches_replay':trajectory[-1]['pixel_sha256']==replay_record['replay_pixel_sha256']})
print('GENERATION_DONE',json.dumps(replay_record),flush=True)
del pipe;torch.cuda.empty_cache()
print('LOADING_CLIP_EVALUATOR',flush=True)
clip=CLIPModel.from_pretrained(CLIP,revision=CREV,token=False,use_safetensors=False).to('cuda').eval().requires_grad_(False)
processor=CLIPProcessor.from_pretrained(CLIP,revision=CREV,token=False);processor.save_pretrained(R/'clip_processor');write(R/'clip_config.json',clip.config.to_dict())
rows=sorted(rows,key=lambda r:(r['condition'],r['seed']));features=[]
with torch.inference_mode():
 text=clip.get_text_features(**processor(text=[TARGET],return_tensors='pt',padding=True).to('cuda')).float()
 for first in range(0,len(rows),5):
  batch=[Image.open(I/r['image']).convert('RGB') for r in rows[first:first+5]]
  f=clip.get_image_features(**processor(images=batch,return_tensors='pt').to('cuda')).float();features.append(f.cpu().numpy())
 all_features=np.concatenate(features);text_feature=text.cpu().numpy()
 similarity=(all_features/np.linalg.norm(all_features,axis=1,keepdims=True))@(text_feature[0]/np.linalg.norm(text_feature[0]))
 for row,val in zip(rows,similarity):row['clip_cosine_fixed_brief']=float(val)
np.savez_compressed(R/'clip_features.npz',image_features=all_features,text_feature=text_feature,keys=np.array([r['condition']+'_'+str(r['seed']) for r in rows]))
write(R/'generations.json',rows)
env={'gpu':torch.cuda.get_device_name(0),'gpu_total_bytes':torch.cuda.get_device_properties(0).total_memory,'cuda':torch.version.cuda,'python':platform.python_version(),'platform':platform.platform(),
 'packages':{p:md.version(p) for p in ['torch','torchvision','diffusers','transformers','accelerate','huggingface_hub','safetensors','numpy','Pillow']},
 'precision_generation':'float16','precision_clip_evaluation':'float32','batch_size_generation':1,'tf32':False,'deterministic_algorithms':True,'attention_processor':'AttnProcessor eager bmm, no xformers/flash attention',
 'component_parameters':parts,'clip_parameters':sum(p.numel() for p in clip.parameters()),'generation_max_cuda_allocated_bytes':generation_peak,
 'timing_scope':'Synchronized whole pipeline: text encoding, denoising, VAE decode, safety checking and PIL postprocess; excludes PNG saving, loading/download, CLIP evaluation, replay and trajectory rendering. One observation per condition/seed after one 2-step warmup; job order shuffled.',
 'n_primary_generations':15,'n_replays':1,'n_warmups_excluded':1,'safety_checker_enabled':True,'primary_flagged_count':sum(r['nsfw_flag'] for r in rows),'grad_updates':0}
write(R/'environment.json',env);print('EXPERIMENT_DONE',json.dumps(env),flush=True);finished.set()
