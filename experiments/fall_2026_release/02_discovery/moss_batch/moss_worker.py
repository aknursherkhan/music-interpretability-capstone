"""One persistent, isolated model process: load -> smoke request -> batch request."""
import argparse,sys,os,time,traceback,importlib.metadata as md,hashlib
from pathlib import Path
from batch_core import *
def main(a):
 cfg=read(a.config);out=Path(a.out);control=out/'control';control.mkdir(parents=True,exist_ok=True)
 state=control/'state.json';run=dict(status='loading',config_hash=digest(cfg),inference_device='cuda:0',gpus_used=[0],started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
 def status(s,**kw):
  run.update(status=s,**kw);write(out/'run.json',run);write(state,run)
 status('loading')
 try:
  import torch,torchaudio,torchcodec,numpy as np
  from transformers import BitsAndBytesConfig
  from src.modeling_moss_music import MossMusicModel
  from src.processing_moss_music import MossMusicProcessor
  from src.audio_io import load_audio
  packages={p:md.version(p) for p in cfg['runtime_pins']}
  for p,v in cfg['runtime_pins'].items():
   if packages[p]!=v:raise RuntimeError(f'{p} must be {v}; got {packages[p]}. Rerun dependency setup.')
  if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable. Select GPU T4 in Kaggle settings.')
  free,total=torch.cuda.mem_get_info(0)
  if free<12*1024**3:raise RuntimeError('Need at least 12 GiB free GPU0 memory before loading; stop other GPU processes.')
  run.update(packages=packages,python=sys.version,visible_gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],free_gpu0_bytes_before_load=free)
  rows=read(Path(a.input)/'caption_manifest.json')
  # Decode all clips using the exact pilot frontend BEFORE allocating the model.
  audio_checks={}
  for row in rows:
   wave=load_audio(str(Path(a.input)/row['audio']),sample_rate=16000)
   if wave.ndim!=1 or not np.isfinite(wave).all() or abs(len(wave)/16000-5)>0.03:raise RuntimeError('Invalid preprocessed audio '+row['clip_id'])
   audio_checks[row['clip_id']]=dict(sample_rate=16000,channels=1,samples=len(wave),pcm_float32_sha256=hashlib.sha256(np.asarray(wave,dtype='<f4').tobytes()).hexdigest(),rms=float(np.sqrt(np.mean(wave.astype('float64')**2))))
  write(out/'audio_preflight.json',audio_checks)
  torch.manual_seed(42);torch.cuda.manual_seed_all(42)
  q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)
  # Explicit reviewed custom classes, as in successful caption.py. No AutoModel architecture guessing.
  model=MossMusicModel.from_pretrained(a.model,local_files_only=True,torch_dtype=torch.float16,device_map={'':0},quantization_config=q,attn_implementation='eager').eval()
  processor=MossMusicProcessor.from_pretrained(a.model,enable_time_marker=True,local_files_only=True)
  if processor.config.mel_sr!=16000:raise RuntimeError('Unexpected processor sample rate; refuse preprocessing drift')
  if not any('4bit' in type(m).__name__.lower() for m in model.modules()):raise RuntimeError('NF4 quantization did not activate')
  run['device_map']=getattr(model,'hf_device_map',{})
  if run['device_map']!={'':0}:raise RuntimeError('Unexpected device placement')
  def infer(audio):
   torch.cuda.reset_peak_memory_stats(0)
   wave=load_audio(str(audio),sample_rate=processor.config.mel_sr)
   inputs=processor(text=cfg['prompt'],audios=[wave],return_tensors='pt').to('cuda:0')
   if inputs.get('audio_data') is not None:inputs['audio_data']=inputs['audio_data'].to(torch.float16)
   inputs['audio_input_mask']=inputs['input_ids']==processor.audio_token_id
   with torch.inference_mode():result=model.generate(**inputs,**cfg['settings'])
   tokens=result[0,inputs['input_ids'].shape[1]:]
   raw=processor.decode(tokens,skip_special_tokens=True)
   answer=dict(raw_response=raw,generated_tokens=len(tokens),possible_token_limit=len(tokens)>=cfg['settings']['max_new_tokens'],peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
   del inputs,result,tokens
   return answer
  status('loaded');last=None;deadline=time.monotonic()+3600
  while time.monotonic()<deadline:
   reqpath=control/'request.json'
   if not reqpath.exists():time.sleep(1);continue
   req=read(reqpath)
   if req['id']==last:time.sleep(1);continue
   last=req['id'];deadline=time.monotonic()+3600
   if req['stage']=='stop':
    run['worker_status']='stopped';write(out/'run.json',run);write(state,run);return
   selected=rows[:req['limit']] if req['limit'] else rows
   if req['stage']=='batch' and not valid_record(out/'raw'/f"{rows[0]['clip_id']}.json",rows[0],digest(cfg)):raise RuntimeError('Run the one-clip smoke cell first')
   status('running',request_id=last,stage=req['stage'],expected=len(selected))
   result=process(selected,a.input,out,cfg,infer,lambda n,total,fail:print(f'Completed {n}/{total}; failures {len(fail)}',flush=True))
   status('smoke_completed' if req['stage']=='smoke' and result['status']=='completed' else result['status'],request_id=last,**{k:v for k,v in result.items() if k!='status'})
   if req['stage']=='smoke':
    p=out/'raw'/f"{rows[0]['clip_id']}.json"
    if p.exists():print('SMOKE RAW RESPONSE:',read(p)['raw_response'],flush=True)
  run['worker_status']='idle_timeout';write(out/'run.json',run);write(state,run)
 except BaseException as e:
  status('failed',error=str(e),traceback=traceback.format_exc());raise
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--out',required=True);p.add_argument('--input',required=True);p.add_argument('--model',required=True);main(p.parse_args())
