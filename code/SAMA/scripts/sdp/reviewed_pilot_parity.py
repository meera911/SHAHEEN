"""Compare the real SHAHEEN worker with a fresh and a historical feature replay."""
import gc
import sys
from pathlib import Path

import reviewed_pilot_contract as c
from test_sama_videos import save_json


def cache_questions(model,case,images):
    import torch
    import numpy as np
    with torch.inference_mode():
        pixels=torch.stack([model.transformer(image) for image in images]).to('cuda',dtype=torch.float16)
        dense=np.linspace(0,len(images)-1,5).round().astype(int).tolist()
        for kind,questions in [('id',[c.CATEGORY]),('chat',list(dict.fromkeys(case['questions']+[c.FOLLOW])))]:
            with torch.autocast('cuda',dtype=torch.float16,enabled=kind=='id'):
                features=model.extract_feature(pixels)
                for question in questions:
                    temporal=model.spatial_temporal_token_generation(features,[[question]],[len(images)],None,None,None,None,None)
                    visual=torch.cat([features[dense].flatten(0,1),temporal[0].reshape(-1,features.shape[-1])]).cpu().half()
                    path=c.feature_path(case,question,kind);tmp=path.with_suffix('.partial')
                    torch.save(dict(visual=visual,source=case['sha'],kind=kind,question=question,design=c.signature()),tmp)
                    tmp.replace(path)
                    del temporal,visual
                del features
        del pixels


def native_generation(model,tok,images,question,kind,history):
    import torch
    import model_worker
    language=model.language_model;original=language.generate;captured={}
    def input_ids(module,args):
        if args[0].numel()>1000:captured['ids']=args[0].detach().cpu().reshape(1,-1)
    def observed(*args,**kw):
        want_dict=kw.get('return_dict_in_generate',False)
        ids=captured['ids']
        visual=kw['inputs_embeds'][ids.to('cuda')==model.img_context_token_id].detach().cpu()
        captured.update(prompt_sha=c.tensor_sha(ids),visual=visual)
        kw.update(return_dict_in_generate=True,output_scores=kind=='id')
        result=original(*args,**kw)
        captured['tokens']=result.sequences[0].tolist()
        captured['branches']=c.branch_scores(result) if kind=='id' else []
        return result if want_dict else result.sequences
    handle=language.get_input_embeddings().register_forward_pre_hook(input_ids)
    language.generate=observed
    try:
        if kind=='id':
            text=model_worker.category_suggestion(model,tok,images,c.KEY)['class_id']
        else:
            trace={}
            text=model_worker.answer(model,tok,images,question,{'model_key':c.KEY},history=history,trace=trace)
            assert trace['history_messages_used']==len(history)
    finally:
        handle.remove()
        del language.generate
    if text!=c.decode(tok,captured['tokens'],kind):raise ValueError('Captured generation differs from worker text.')
    captured.pop('ids')
    captured.update(text=text,question=question,history=history)
    return captured


def tasks():
    return [('category',c.CATEGORY,'id'),('scene',c.SCENE,'chat'),('followup',c.FOLLOW,'chat')]


def native(design,model,tok):
    from run_sama import read_frames
    import torch
    import finetune_sama_8b as engine
    c.runtime_adapter(model,design['adapter'])
    extract=model.extract_feature
    model.extract_feature=lambda pixels:torch.cat([extract(batch) for batch in pixels.split(2)])
    sys.path.insert(0,str(c.SDP/'SAMA/cctvgpt'))
    traces={}
    for case in design['cases']:
        vid=case['video_id']
        engine.progress('Extracting runtime-matched visual features',video_id=vid)
        images=read_frames(case['source'],c.split_indices(case['frames']))
        cache_questions(model,case,images)
        if vid in c.CANARY:
            replies={}
            for arm,q,kind in tasks():
                engine.progress('Measuring SHAHEEN native prompts and outputs',video_id=vid,arm=arm)
                history=[] if arm!='followup' else [dict(role='user',content=c.SCENE),dict(role='assistant',content=replies['scene']['text'])]
                reply=native_generation(model,tok,images,q,kind,history)
                visual=reply.pop('visual')
                replay=c.load_visual(case,q,kind)
                reply.update(visual_sha=c.tensor_sha(visual),cache_sha=c.tensor_sha(replay),
                             max_visual_delta=float((visual.float()-replay.float()).abs().max()))
                replies[arm]=reply
                del visual,replay
            traces[vid]=replies
        del images
        gc.collect();torch.cuda.empty_cache()
    return dict(replies=traces)


def score_delta(a,b):
    shared=[];same_path=True
    for i,(left,right) in enumerate(zip(a['branches'],b['branches'])):
        if left.keys()!=right.keys():same_path=False;break
        shared.extend(abs(v-right[k]) for k,v in left.items())
        if a['tokens'][i]!=b['tokens'][i]:same_path=False;break
    return dict(max_branch_score_delta=max(shared,default=0),same_branch_path=same_path and a['tokens']==b['tokens'])


def replay(design,model,tok,stage):
    import torch
    import finetune_sama_8b as engine
    from finetune_8b_v2_pilot import category_menu
    meta=c.metadata(model);menu=category_menu()
    legacy=stage=='legacy'
    if legacy:
        from pilot_8b_v8 import LORA_TARGETS
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        language=engine.language_only(model,target_modules=LORA_TARGETS)
        state=set_peft_model_state_dict(language,load_file(str(Path(design['adapter'])/'adapter_model.safetensors')))
        if state.unexpected_keys or any('lora_' in k for k in state.missing_keys):raise ValueError('V6 state mismatch.')
    else:
        language=c.language_eval(model,design['adapter'])
    model=None;gc.collect();torch.cuda.empty_cache();language.eval()
    original=c.read(c.OUT/'native.json')['replies']
    allcases=c.read(c.SDP/'SDP-sama/all_examples_8b_v8/manifest.json')['cases']
    comparisons=[];passed=True
    for case in design['cases']:
        vid=case['video_id']
        if vid not in c.CANARY:continue
        origin=next(r for r in allcases if r['source_video_sha256']==case['sha'])
        for arm,q,kind in tasks():
            engine.progress('Comparing '+stage+' generation against real SHAHEEN',video_id=vid,arm=arm)
            expected=original[vid][arm];fresh=c.load_visual(case,q,kind)
            if legacy:
                old=torch.load(origin['features'][arm],map_location='cpu',weights_only=True)
                if old['question']!=q or old['source_sha256']!=case['sha'] or old['recipe']!=engine.RECIPE:raise ValueError('Mismatched legacy cache.')
                visual=old['visual']
            else:visual=fresh
            reply=c.cached_generate(language,meta,tok,q,visual,menu,kind,expected['history'],legacy)
            prompt=expected['prompt_sha']==reply['prompt_sha']
            tokens=expected['tokens']==reply['tokens']
            delta=score_delta(expected,reply)
            exact_inputs=c.tensor_sha(visual)==expected['visual_sha']
            passed &= prompt and tokens and exact_inputs and delta['max_branch_score_delta']<=.01
            result=dict(video_id=vid,arm=arm,kind=kind,identical_prompt=prompt,identical_tokens=tokens,
                        identical_visual=exact_inputs,max_visual_delta_vs_fresh=float((visual.float()-fresh.float()).abs().max()),
                        mean_visual_delta_vs_fresh=float((visual.float()-fresh.float()).abs().mean()),native=expected['text'],**delta,replay=reply)
            if legacy:
                # Hold one factor fixed in each control. History, frames, questions and decoding rules stay matched.
                result['prepared_language_fresh_visual']=c.cached_generate(language,meta,tok,q,fresh,menu,kind,expected['history'],legacy)
            comparisons.append(result)
    return dict(comparisons=comparisons,passed=bool(passed),identical_replies=sum(r['identical_tokens'] for r in comparisons))


def main():
    import torch
    stage=sys.argv[1];design=c.preflight()
    model,tok=c.setup()
    result=native(design,model,tok) if stage=='native' else replay(design,model,tok,stage)
    result.update(completed=True,design=c.signature(),peak_gpu_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20))
    save_json(c.OUT/(stage+'.json'),result)

if __name__=='__main__':main()
