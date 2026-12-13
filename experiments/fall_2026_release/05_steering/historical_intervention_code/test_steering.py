import contextlib,importlib.util,json,tempfile,unittest,zipfile
from pathlib import Path
import numpy as np
import torch
import soundfile as sf
from transformers import MusicgenDecoderConfig,MusicgenForCausalLM,MusicgenConfig,MusicgenForConditionalGeneration,T5Config,EncodecConfig
import steering as s
ROOT=Path(__file__).parent
class Tests(unittest.TestCase):
 def test_frozen_inputs(self):
  f,d,_=s.load_inputs(ROOT/'input_pack' if (ROOT/'input_pack').exists() else ROOT);self.assertEqual(set(f),{'C','J'})
  self.assertEqual(d['J'].shape,(1024,));self.assertAlmostEqual(float(d['C'].norm()),1,places=5)
 def test_bad_checksum_rejected(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t);s.write_json(p/'pack_manifest.json',{'files':{'missing':'bad'}})
   with self.assertRaisesRegex(ValueError,'missing/corrupt'):s.load_inputs(p)
 def test_hook_tuple_bias_cache_cleanup(self):
  class Block(torch.nn.Module):
   def forward(self,x):return x,cache
  b=Block();cache=object();x=torch.randn(2,1,1024);d=torch.arange(1024).float()/1024
  with s.intervention(b,d,.2,2) as trace:
   y,c=b(x);self.assertIs(c,cache);torch.testing.assert_close(y,x+.2*d)
  self.assertEqual(len(trace),1);self.assertEqual(len(b._forward_hooks),0)
  for v,a in [(d,0),(torch.zeros_like(d),1)]:
   with s.intervention(b,v,a):self.assertIs(b(x)[0],x)
  with self.assertRaises(ValueError):
   with s.intervention(b,d,1,expected_batch=3):b(x)
  self.assertEqual(len(b._forward_hooks),0)
 def test_actual_decoder_mapping_and_cache(self):
  c=MusicgenDecoderConfig(vocab_size=16,hidden_size=16,ffn_dim=32,num_hidden_layers=24,num_attention_heads=4,num_codebooks=4,pad_token_id=16,bos_token_id=16,dropout=0.,attention_dropout=0.)
  m=MusicgenForCausalLM(c).eval();x=torch.ones(4,3,dtype=torch.long)
  for layer in (6,22):
   b=m.model.decoder.layers[layer-1];captured=[];h=b.register_forward_hook(lambda m,a,o:captured.append(o[0]))
   with torch.inference_mode():r=m(input_ids=x,output_hidden_states=True,use_cache=True)
   h.remove();self.assertTrue(torch.equal(captured[0],r.hidden_states[layer]));self.assertEqual(len(r.past_key_values),24)
   with torch.inference_mode(),s.intervention(b,torch.arange(16).float(),0):z=m(input_ids=x,use_cache=True)
   self.assertTrue(torch.equal(r.logits,z.logits))
   with torch.inference_mode(),s.intervention(b,torch.arange(16).float(),.1) as trace:
    q=m(input_ids=x,use_cache=True)
    m(input_ids=torch.ones(4,1,dtype=torch.long),past_key_values=q.past_key_values,use_cache=True)
   self.assertFalse(torch.equal(r.logits,q.logits));self.assertEqual([v['shape'][1] for v in trace],[3,1])
 def test_native_full_generate_codec_delay_cfg(self):
  torch.manual_seed(7)
  decoder=MusicgenDecoderConfig(vocab_size=16,hidden_size=16,ffn_dim=32,num_hidden_layers=24,num_attention_heads=4,num_codebooks=4,pad_token_id=16,bos_token_id=16,decoder_start_token_id=16,dropout=0.,attention_dropout=0.)
  text=T5Config(vocab_size=32,d_model=16,d_ff=32,num_layers=1,num_heads=2,d_kv=8,dropout_rate=0.)
  audio=EncodecConfig(target_bandwidths=[2.4],sampling_rate=32000,audio_channels=1,hidden_size=16,num_filters=2,num_residual_layers=1,upsampling_ratios=[8,5,4,4],num_lstm_layers=1,codebook_size=16,codebook_dim=16)
  m=MusicgenForConditionalGeneration(MusicgenConfig.from_sub_models_config(text,audio,decoder)).eval()
  s.verify_mapping(m)
  args=dict(input_ids=torch.tensor([[2,3]]),attention_mask=torch.ones(1,2,dtype=torch.long),max_new_tokens=13,do_sample=True,top_k=10,guidance_scale=3.,use_cache=True)
  def gen(letter=None,alpha=0,zero=False):
   torch.manual_seed(11);b=m.decoder.model.decoder.layers[5 if letter=='C' else 21];d=torch.zeros(16) if zero else torch.arange(16).float()/16
   with torch.inference_mode(),s.intervention(b,d,alpha,2) if letter else contextlib.nullcontext([]) as trace:y=m.generate(**args)
   return y,trace
  base,_=gen()
  for letter in ['C','J']:
   for alpha,zero in [(0,False),(1,True),(.25,False)]:
    y,trace=gen(letter,alpha,zero)
    self.assertEqual(len(trace),13);self.assertTrue(all(v['shape']==[2,1,16] for v in trace))
    self.assertEqual(y.shape,(1,1,6400));self.assertTrue(torch.isfinite(y).all())
    if alpha==0 or zero:self.assertTrue(torch.equal(base,y))
    else:self.assertTrue(all(v['delta_norm']>0 for v in trace))
 def test_full_orchestration_resume_and_corruption(self):
  # Synthetic waveform fixture tests file/receipt behavior, not MusicGen semantics.
  with tempfile.TemporaryDirectory() as t:
   runner=s.Runner.__new__(s.Runner);runner.out=Path(t)/'run';runner.out.mkdir()
   runner.features,runner.directions,_=s.load_inputs(ROOT/'input_pack' if (ROOT/'input_pack').exists() else ROOT)
   runner.fingerprint='fixture';runner.model=torch.nn.Linear(1,1);calls=[]
   def generate(seed,letter=None,alpha=0,zero_vector=False,seconds=8):
    calls.append((seed,letter,alpha,seconds))
    y=torch.sin(torch.arange(seconds*32000).float()*.02)[None,None]*.1
    if letter and alpha and not zero_vector:y=y+alpha*.01
    return y,dict(quality=s.audio_quality(y,32000,seconds),trace=[],settings={},decoder_calls=1,peak_cuda_bytes=0)
   runner.generate=generate
   runner.run('smoke');self.assertEqual(len(list(runner.out.glob('*.wav'))),2)
   runner.run('full');self.assertEqual(len(list(runner.out.glob('*.wav'))),14)
   before=len(calls);runner.run('full');self.assertEqual(len(calls),before)
   wav=runner.out/'baseline_seed_42.wav';wav.write_bytes(b'corrupt')
   with self.assertRaisesRegex(ValueError,'Resume verification failed'):runner.clip(42)
 def test_old_pilot_limitations_reproduced(self):
  old=ROOT.parent/'feature_label_steering_pilot'/'steering.py'
  if not old.exists():self.skipTest('Original pilot not included in Kaggle input')
  spec=importlib.util.spec_from_file_location('old_pilot',old);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
  with self.assertRaisesRegex(ValueError,'Wrong SAE configuration'):mod.load_direction(ROOT/'input_pack'/'l22')
  block=torch.nn.Identity();x=torch.zeros(1,1,1024);d=torch.ones(1024);beta=.8287373185157776
  with mod.intervention(block,d,1):unscaled=block(x)
  with s.intervention(block,d,beta):scaled=block(x)
  self.assertFalse(torch.equal(unscaled,scaled));torch.testing.assert_close(scaled,unscaled*beta)
 def test_wav_export_integrity(self):
  with tempfile.TemporaryDirectory() as t:
   out=Path(t)/'run';out.mkdir();y=torch.sin(torch.arange(32000).float()*.02)[None,None]*.1
   q=s.audio_quality(y,32000,1);p=out/'baseline_seed_42.wav';sf.write(p,y[0].T.numpy(),32000,subtype='FLOAT')
   s.write_json(out/'baseline.record.json',dict(wav=p.name,audio_sha256=s.sha(p),quality=q,condition='baseline'))
   s.write_json(out/'run.json',{'status':'test_fixture_not_generated_music'})
   s.export(out)
   with zipfile.ZipFile(Path(t)/'run_export.zip') as z:self.assertIsNone(z.testzip())
   with self.assertRaises(ValueError):s.audio_quality(y*float('nan'),32000,1)
   with self.assertRaises(ValueError):s.audio_quality(y,32000,8)
if __name__=='__main__':
 torch.set_num_threads(2);unittest.main(verbosity=2)
