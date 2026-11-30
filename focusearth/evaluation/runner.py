"""Unified FocusEarth inference and independent saved-prediction scoring."""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import platform
from datetime import datetime,timezone
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
from focusearth.configuration import configuration_for_manifest, load_configuration_multi
from focusearth.evaluation.benchmarks import load_samples,compute_metrics,prompt_identity
from focusearth.io_utils import file_sha256, check_output_path, check_inference_resources, prediction_status
from focusearth.evaluation.mme_metrics import PARSER_PROTOCOL


def write_json(path,value,*,overwrite=False):
 with Path(path).open('w' if overwrite else 'x',encoding='utf-8') as f:json.dump(value,f,indent=2,sort_keys=True,ensure_ascii=False);f.write('\n')

def write_row(handle,value):
 handle.write(json.dumps(value,sort_keys=True,ensure_ascii=False)+'\n');handle.flush()

def read_rows(path):
 with Path(path).open() as f:return [json.loads(line) for line in f if line.strip()]

def main(argv=None, *, benchmark_name=None, default_config=None):
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--config', required=default_config is None, default=default_config)
 parser.add_argument('--mode',choices=['infer','score','all'],default='all')
 parser.add_argument('--predictions',help='saved raw predictions for score mode')
 parser.add_argument('--data-root');parser.add_argument('--annotations');parser.add_argument('--output-dir')
 args=parser.parse_args(argv)
 config=load_configuration_multi(args.config,data_root=args.data_root,annotations=args.annotations,output_dir=args.output_dir)
 benchmark=config['dataset']['name']
 if benchmark_name is not None and benchmark != benchmark_name:
  parser.error(f'{benchmark_name} entry point requires its own dataset configuration')
 if args.mode=='score' and not args.predictions:parser.error('--predictions required for score mode')
 if args.mode!='score' and args.predictions:parser.error('--predictions is only valid in score mode')
 evaluation_resources={}
 if benchmark=='LRS-GRO' and args.mode in ('all','score'):
  from focusearth.evaluation.lrs_gro import _wordnet_resources
  wordnet,_=_wordnet_resources()
  version=wordnet.get_version()
  if version!='3.0':raise RuntimeError('LRS-GRO requires WordNet 3.0')
  evaluation_resources={'wordnet_version':version}
 from PIL import Image
 Image.MAX_IMAGE_PIXELS=None
 output=Path(config['output']['directory'])
 check_output_path(output)
 if args.mode=='score':
  predictions=read_rows(args.predictions)
 else:
  check_inference_resources(config)
 samples=load_samples(benchmark,config['dataset']['root'],config['dataset']['annotations'])
 if args.mode=='score':
  # Validate population and compute score before creating an output directory.
  results=compute_metrics(samples,predictions,benchmark)
 else:
  from focusearth.models.image_text_encoders import ImageTextEncoders
  scorer=ImageTextEncoders(config['scoring_encoders']['checkpoints'],device=config['scoring_encoders']['device'],batch_size=config['scoring_encoders']['image_batch_size'])
 output.mkdir(parents=True,exist_ok=False)
 manifest=dict(schema_version=1,created_utc=datetime.now(timezone.utc).isoformat(),benchmark=benchmark,configuration=configuration_for_manifest(config),mode=args.mode,
  config_sha256=file_sha256(args.config),prompt_identities=sorted({prompt_identity(s,benchmark) for s in samples}),
  model=dict(repository=config['answer_model']['repository'],revision=config['answer_model']['revision']),
  population=len(samples),evaluator_identity={'MME-RealWorld-RS':PARSER_PROTOCOL,'LRS-VQA':'FOCUSEARTH_LRS_VQA_FREE_ANSWER_V1','LRS-GRO':'lowercase-exact-or-wordnet-lemma-path>=0.8-v1','XLRS-Bench-Lite':'FOCUSEARTH_XLRS_OPTION_SET_TOLERANT_V1'}[benchmark],physical_model_forward='NOT_RUN' if args.mode=='score' else 'REQUESTED',
  source_code_sha256={str(p.relative_to(ROOT)):file_sha256(p) for p in sorted((ROOT/'focusearth').rglob('*.py'))})
 manifest['evaluation_resources']=evaluation_resources
 manifest['runtime']={'python':platform.python_version(),'packages':{}}
 for name in ('torch','transformers','numpy','Pillow','spacy','nltk','pyarrow','open_clip_torch'):
  try:manifest['runtime']['packages'][name]=importlib.metadata.version(name)
  except importlib.metadata.PackageNotFoundError:pass
 annotation=Path(config['dataset']['annotations'])
 if annotation.is_file():manifest['annotation_sha256']=file_sha256(annotation)
 manifest['annotation_population_sha256']=hashlib.sha256(json.dumps([
  {'question_id':s.question_id,'question':s.question,'ground_truth':s.ground_truth,
   'category':s.category,'subset':s.subset,'task':s.task,'metadata':s.metadata,
   'sources':[{k:(Path(v).name if k in ('path','shard_path') else v) for k,v in source.items()} for source in s.sources]}
  for s in samples],sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
 manifest['annotation_population_hash_scope']='canonical annotation and image-reference metadata; excludes image payload bytes'
 manifest['state']='STARTED'
 write_json(output/'run_manifest.json',manifest)
 if args.mode=='score':
  manifest['predictions_sha256']=file_sha256(args.predictions)
 else:
  from focusearth.models.qwen3_vl import load_qwen3_vl
  from focusearth.pipeline import prepare_sample,answer_sample
  manifest['scoring_checkpoint_sha256']=dict(scorer.checkpoint_hashes)
  priority=output/'.priority_work.jsonl'
  with priority.open('x') as f:
   for index,sample in enumerate(samples,1):
    try:row=dict(question_id=sample.question_id,prepared=prepare_sample(sample,benchmark,scorer))
    except Exception as exc:row=dict(question_id=sample.question_id,error=f'{type(exc).__name__}: {exc}')
    write_row(f,row)
    if index%25==0:print(f"scored and selected {index}/{len(samples)}",flush=True)
  scorer.close();del scorer
  import torch
  if torch.cuda.is_available():torch.cuda.empty_cache()
  try:
   model,processor=load_qwen3_vl(config['answer_model']['checkpoint'])
  except Exception as exc:
   manifest.update(state='FAILED',failure_stage='answer_model_loading',error=f'{type(exc).__name__}: {exc}')
   write_json(output/'run_manifest.json',manifest,overwrite=True)
   raise
  with (output/'predictions.jsonl').open('x') as pf,(output/'traces.jsonl').open('x') as tf,priority.open() as work:
   for index,(sample,line) in enumerate(zip(samples,work),1):
    prepared=json.loads(line)
    if prepared['question_id']!=sample.question_id:raise RuntimeError('priority order mismatch')
    try:
     if 'error' in prepared:raise RuntimeError(prepared['error'])
     prediction,trace=answer_sample(sample,benchmark,prepared['prepared'],model,processor)
    except Exception as exc:
     prediction=dict(question_id=sample.question_id,benchmark=benchmark,raw_response='',status='ERROR',error=f'{type(exc).__name__}: {exc}',prompt_identity=prompt_identity(sample,benchmark))
     trace=dict(question_id=sample.question_id,status='ERROR',error=prediction['error'])
    write_row(pf,prediction);write_row(tf,trace)
    if index%25==0:print(f"completed {index}/{len(samples)}",flush=True)
  predictions=read_rows(output/'predictions.jsonl')
  prediction_status(predictions,len(samples))
  priority.unlink()
  manifest['predictions_sha256']=file_sha256(output/'predictions.jsonl')
 if args.mode in ('all','score'):
  if args.mode=='all':results=compute_metrics(samples,predictions,benchmark)
  manifest['evaluator_identity']=results.get('evaluation_profile',results.get('parser_protocol',manifest['evaluator_identity']))
  write_json(output/'results.json',results)
 manifest.update(prediction_status(predictions,len(samples)))
 write_json(output/'run_manifest.json',manifest,overwrite=True)
 return 1 if manifest['state']!='COMPLETE' else 0
