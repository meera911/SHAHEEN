#!/usr/bin/env python3
"""One fresh-test comparison after v3 selection, with generated conversation history."""
import copy
import gc
import hashlib
import html
import json
import os
from contextlib import nullcontext

from finetune_8b_v3 import OUT,STORAGE,SPLITS,OLD_STORAGE,category_processor
from finetune_8b_v2_pilot import build_item,category_menu
import finetune_sama_8b as engine
from resume_work import GPU_UUID,SDP
from test_sama_videos import save_json


def metrics(rows,variant):
    negatives=[r for r in rows if int(r['reference'][-2:])>=18]
    return dict(correct=sum(r['reference']==r[variant] for r in rows),videos=len(rows),
        normal_false_positives=sum(int(r[variant][-2:])<18 for r in negatives),normal_videos=len(negatives))


def main():
    import torch
    from peft import PeftModel
    from run_sama import load_runtime,parse_args,clean_prediction
    from types import SimpleNamespace
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=GPU_UUID or torch.cuda.device_count()!=1:
        raise ValueError('Fresh evaluation requires physical GPU 1 only.')
    engine.ROOT=OUT
    adapter_sha=hashlib.sha256((STORAGE/'adapter/adapter_model.safetensors').read_bytes()).hexdigest()
    result_dir=OUT/'fresh_test';result_dir.mkdir(exist_ok=True)
    signature=dict(adapter_sha256=adapter_sha,test_split_sha256=hashlib.sha256((SPLITS/'test.jsonl').read_bytes()).hexdigest())
    signature_file=result_dir/'signature.json'
    if signature_file.exists() and json.loads(signature_file.read_text())!=signature:
        raise ValueError('Fresh-test artifacts belong to another model; do not silently reevaluate a changed adapter.')
    save_json(signature_file,signature)
    engine.progress('Loading selected 8B adapter for fresh test')
    engine.release_cache((OLD_STORAGE/'features').glob('*.pt'))
    model,tokenizer=load_runtime(parse_args(['--model',str(engine.MODEL),'--load-in-4bit','--max-new-tokens','96']))
    language=model.language_model;model.language_model=None
    for _,module in model.named_children():module.to('cpu')
    language.is_loaded_in_4bit=True
    language=PeftModel.from_pretrained(language,str(STORAGE/'adapter'),local_files_only=True).eval()
    language.config.use_cache=True
    gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    metadata=SimpleNamespace(template=copy.deepcopy(model.template),patch_token=model.patch_token,bot_name=model.bot_name)
    menu=category_menu();eos=tokenizer.encode(metadata.template['SUFFIX'],add_special_tokens=False)[0]
    valid_answers=[tokenizer.encode(f'SDP-{i:02d}',add_special_tokens=False) for i in range(1,21)]
    test=[json.loads(line) for line in (SPLITS/'test.jsonl').read_text().splitlines()]
    development=[r for r in test if int(r['class_id'][-2:])>=18]+[r for r in test if int(r['class_id'][-2:])<18][:4]
    classifications=[];conversations=[]
    for index,row in enumerate(test,1):
        engine.progress('Evaluating fresh test category labels',video_index=index,videos=len(test))
        path=result_dir/(row['id']+'.classification.json')
        if path.exists():classifications.append(json.loads(path.read_text()));continue
        item=torch.load(OLD_STORAGE/'features'/(row['id']+'.turn2.pt'),map_location='cpu')
        assert item['source_sha256']==row['source_video_sha256']
        result=dict(video_id=row['video_id'],reference=row['class_id'])
        for variant in ['base','adapted']:
            data=build_item(metadata,tokenizer,row,-1,item['visual'],menu);n=data['prefix_length']
            data['input_ids']=data['input_ids'][:n];data['labels']=data['labels'][:n]
            with language.disable_adapter() if variant=='base' else nullcontext(),torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
                values,_=engine.embeddings(language,data,model.img_context_token_id)
                generated=language.generate(inputs_embeds=values,attention_mask=torch.ones(values.shape[:2],device='cuda',dtype=torch.long),
                    max_new_tokens=max(map(len,valid_answers))+2,do_sample=False,use_cache=True,bos_token_id=tokenizer.bos_token_id,
                    eos_token_id=eos,pad_token_id=tokenizer.eos_token_id,logits_processor=[category_processor(valid_answers,tokenizer.bos_token_id,eos)])
                answer=tokenizer.decode(generated[0],skip_special_tokens=True).strip()
                if answer not in {f'SDP-{i:02d}' for i in range(1,21)}:raise ValueError('Invalid constrained test answer')
                result[variant]=answer;del values,generated
        save_json(path,result);classifications.append(result)
    for index,row in enumerate(development,1):
        engine.progress('Evaluating fresh free-running conversations',video_index=index,videos=len(development))
        path=result_dir/(row['id']+'.conversation.json')
        if path.exists():conversations.append(json.loads(path.read_text()));continue
        result=dict(video_id=row['video_id'],reference=row['messages'],base=[],adapted=[])
        for variant in ['base','adapted']:
            history=[]
            with language.disable_adapter() if variant=='base' else nullcontext(),torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
                for turn in range(4):
                    item=torch.load(OLD_STORAGE/'features'/(row['id']+f'.turn{turn}.pt'),map_location='cpu')
                    assert item['source_sha256']==row['source_video_sha256']
                    prefix,_=engine.prompt(model,tokenizer,row,turn,len(item['visual']),history=history)
                    data=dict(input_ids=torch.tensor(prefix),labels=torch.full((len(prefix),),-100),visual=item['visual'])
                    values,_=engine.embeddings(language,data,model.img_context_token_id)
                    generated=language.generate(inputs_embeds=values,attention_mask=torch.ones(values.shape[:2],device='cuda',dtype=torch.long),
                        generation_config=model.gen_config,max_new_tokens=96,do_sample=False,use_cache=True,
                        bos_token_id=tokenizer.bos_token_id,stopping_criteria=model.stop_criteria)
                    answer=clean_prediction(tokenizer.decode(generated[0],skip_special_tokens=True))
                    result[variant].append(answer)
                    history.extend([dict(role='user',content=item['question']),dict(role='assistant',content=answer)])
                    del values,generated
        save_json(path,result);conversations.append(result)
    base,adapted=metrics(classifications,'base'),metrics(classifications,'adapted')
    training=json.loads((OUT/'train_result.json').read_text())
    technical=len(classifications)==len(test) and len(conversations)==len(development) and all(all(r[k]) for r in conversations for k in ['base','adapted'])
    review_file=OUT/'quality_review.json'
    review=json.loads(review_file.read_text()) if review_file.exists() else {}
    matching_review=review.get('adapter_sha256')==adapter_sha
    approved=bool(technical and matching_review and review.get('passed') is True)
    smoke_file=OUT/'runtime_smoke.json'
    smoke=json.loads(smoke_file.read_text()) if smoke_file.exists() else {}
    runtime_valid=bool(smoke.get('passed') is True and smoke.get('model_suggestion',{}).get('adapter_sha256')==adapter_sha)
    summary=dict(**signature,technical_checks_passed=technical,quality_validated=approved,base=base,adapted=adapted,
        output_format_constrained=True,conversation_videos=len(conversations),answers_per_variant=4*len(conversations),
        generated_history=True,reference_answers_provided=False,temporal_localization_trained=False,
        peak_gpu_mb=round(torch.cuda.max_memory_allocated()/1024**2),training=training,
        limitations=['Small, byte-disjoint split; overlapping footage and shared camera backgrounds are not ruled out.',
            'Rare classes without independent test sources are not evaluated.',
            'Normal-driving false-positive counts use only two clips.',
            'Category labels are supplied annotations; conversational grounding needs footage review.'])
    save_json(OUT/'evaluation.json',summary)
    release=dict(passed=approved and runtime_valid,technical_checks_passed=technical,quality_review_passed=approved,adapter=str(STORAGE/'adapter'),
        adapter_sha256=adapter_sha,revision=json.loads((engine.MODEL/'weights_manifest.json').read_text())['revision'],
        recipe=engine.RECIPE,experimental=True,fine_tuned=True,temporal_localization_trained=False,
        evaluation=str(OUT/'evaluation.json'),metrics=dict(base=base,adapted=adapted),runtime_smoke_passed=runtime_valid,
        reason=None if approved and runtime_valid else review.get('reason') if matching_review and review.get('reason') else 'Research candidate: quality approval and runtime checks are required. Test results are specific to the supplied small dataset.')
    save_json(OUT/'adapter_release.json',release)
    save_json(SDP/'SDP-sama/current_8b_adapter_release.json',release)
    esc=lambda text:html.escape(str(text))
    report='<!doctype html><meta charset="utf-8"><title>SHAHEEN SAMA-8B final experiment</title><style>body{font:16px system-ui;max-width:1200px;margin:40px auto}table{border-collapse:collapse}td,th{border:1px solid #ccd;padding:10px}section{margin:20px 0;border:1px solid #ddd;padding:16px}</style><h1>SHAHEEN SAMA-8B fresh test</h1><p>Experimental; not approved for deployment. Exact category IDs use constrained generation for both models. Conversation answers use their own generated history. Temporal localization is not trained.</p>'
    report+='<p>Base categories: '+esc(base)+'</p><p>Adapted categories: '+esc(adapted)+'</p><table><tr><th>Video</th><th>Reference</th><th>Base</th><th>Adapted</th></tr>'
    for row in classifications:report+='<tr>'+''.join('<td>'+esc(row[k])+'</td>' for k in ['video_id','reference','base','adapted'])+'</tr>'
    report+='</table>'
    for row in conversations:
        report+='<section><h2>'+esc(row['video_id'])+'</h2>'
        for turn in range(4):
            report+='<h3>'+esc(row['reference'][2*turn]['content'])+'</h3>'
            for title,value in [('Reference',row['reference'][2*turn+1]['content']),('Base',row['base'][turn]),('Adapted',row['adapted'][turn])]:
                report+='<p><b>'+title+': </b>'+esc(value)+'</p>'
        report+='</section>'
    report+='<ul>'+''.join('<li>'+esc(line)+'</li>' for line in summary['limitations'])+'</ul>'
    if matching_review and review.get('passed') is False:
        report+='<aside><b>Quality review failed.</b> '+esc(review.get('reason',''))+'</aside>'
    report+='<h2>Measured results</h2><img src="validation_and_test.png" style="max-width:100%" alt="Measured validation and fresh-test counts"><img src="category_confusion.png" style="max-width:100%" alt="Fresh-test category confusion counts">'
    (OUT/'evaluation.html').write_text(report)
    engine.progress('Fresh-test evaluation complete',base=base,adapted=adapted,quality_validated=False)


if __name__=='__main__':main()
