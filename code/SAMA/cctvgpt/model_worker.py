"""The only application process allowed to initialize CUDA; physical GPU 1 only."""
import json
import re
import sys
from contextlib import nullcontext
from pathlib import Path

HERE = Path(__file__).resolve().parent
SDP = HERE.parents[1]
sys.path.insert(0, str(SDP / 'SAMA/scripts/sdp'))
from media_tools import render, stage, write_json
from models import MODELS, model_key, require_model, read_json, adapter_release,is_adapted
from chat_policy import penalty_question
from visual_sampling import evidence_samples


def category_suggestion(model,tokenizer,images,key='sama-8b-shaheen',context='',dense_indices=None):
    """Use the training visual recipe for a model suggestion without event timing."""
    import numpy as np
    import torch
    from types import SimpleNamespace
    from finetune_8b_v2_pilot import build_item,category_menu
    from finetune_8b_v3 import category_processor
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
        metadata=SimpleNamespace(template=model.template,patch_token=model.patch_token,bot_name=model.bot_name)
        menu=category_menu();context=context[:160]
        placeholder=torch.empty((5*model.patch_token+len(images),1))
        while True:
            question='Which traffic violation, if any, occurs?'
            if context:question+='\nConversation context (unconfirmed; check the video): '+context
            row=dict(class_id='SDP-01',messages=[dict(content=question) for _ in range(5)])
            try:
                item=build_item(metadata,tokenizer,row,-1,placeholder,menu);break
            except ValueError as exc:
                if not context or 'context budget' not in str(exc):raise
                context=context[:len(context)//2]
        pixels=torch.stack([model.transformer(image) for image in images]).to('cuda',dtype=torch.float16)
        features=model.extract_feature(pixels)
        temporal=model.spatial_temporal_token_generation(features,[[question]],[len(images)],None,None,None,None,None)
        dense=dense_indices if dense_indices is not None else np.linspace(0,len(images)-1,5).round().astype(int).tolist()
        visual=torch.cat([features[dense].flatten(0,1),temporal[0].reshape(-1,features.shape[-1])],dim=0)
        # The placeholder target is discarded before generation; no reference answer is supplied.
        if len(visual)!=len(placeholder):raise ValueError('Unexpected category visual-token layout.')
        ids=item['input_ids'][:item['prefix_length']].unsqueeze(0).to('cuda')
        values=model.language_model.get_input_embeddings()(ids)
        values[ids==model.img_context_token_id]=visual.to(values.dtype)
        answers=[tokenizer.encode(f'SDP-{i:02d}',add_special_tokens=False) for i in range(1,21)]
        eos=tokenizer.encode(model.template['SUFFIX'],add_special_tokens=False)[0]
        generated=model.language_model.generate(inputs_embeds=values,attention_mask=torch.ones_like(ids),
            max_new_tokens=max(map(len,answers))+2,do_sample=False,use_cache=True,bos_token_id=tokenizer.bos_token_id,
            eos_token_id=eos,pad_token_id=tokenizer.eos_token_id,logits_processor=[category_processor(answers,tokenizer.bos_token_id,eos)])
        category=tokenizer.decode(generated[0],skip_special_tokens=True).strip()
        names=dict(line.split(': ',1) for line in menu.splitlines())
        if category not in names:raise ValueError('The category decoder returned an unsupported ID.')
        return dict(class_id=category,name_en=names[category],suggested_finding='none' if int(category[-2:])>=18 else 'potential',
            source='experimental_model' if is_adapted(key) else 'model',confidence=None,review_confirmed=False,event_interval_available=False,
            output_format_constrained=True,adapter_sha256=adapter_release(key).get('adapter_sha256') if is_adapted(key) else None,
            conversation_context=context)


def answer(model, tokenizer, images, question, record, object_id=None, history=None,trace=None,dense_indices=None):
    import numpy as np
    import torch
    from PIL import Image
    from run_sama import clean_prediction, resize_mask
    if dense_indices is None and object_id is None and not history and not is_adapted(model_key(record)):
        if trace is not None:trace.update(history_messages_used=0,input_tokens=None)
        with torch.inference_mode():
            output = model.predict_forward(video=images, text='<image>\n' + question,
                tokenizer=tokenizer, prediction_only=True, max_frames=32)
        return clean_prediction(output['prediction'])
    pixels = torch.stack([model.transformer(image) for image in images]).to('cuda', dtype=torch.float16)
    n = len(images)
    dense = dense_indices if dense_indices is not None else np.linspace(0, n - 1, min(5, n)).round().astype(int).tolist()
    masks = masks112 = None
    if object_id is not None and record.get('mask_root'):
        indices = record['sample_indices']
        arrays = []
        for index in indices:
            path = Path(record['mask_root']) / f'track_{object_id}' / f'frame_{index:06d}.png'
            arrays.append(np.asarray(Image.open(path)) if path.exists() else np.zeros((record['height'], record['width']), np.uint8))
        masks = [torch.from_numpy(np.stack([resize_mask(a, 16) for a in arrays]))]
        masks112 = [torch.from_numpy(np.stack([resize_mask(a, 112) for a in arrays]))]
        if not any(np.any(a) for a in arrays):
            raise ValueError('The selected target has no mask at these sampled frames.')
        question = 'Please describe the region <mask> in the video in detail. ' + question
    context = ('<img>' + '<IMG_CONTEXT>' * model.patch_token + '</img>\n') * len(dense)
    context += '<IMG_CONTEXT>' * n + '\n'
    text = context + question.replace('<mask>', '<vp>' + '<IMG_CONTEXT>' * 2 + '</vp>')
    # Keep prior conversation in actual chat turns, with visual tokens only in
    # the current turn. Q-former conditioning remains the current question.
    turns = (history or [])[-6:] if is_adapted(model_key(record)) else (history or [])[-4:] if model_key(record) == 'sama-8b' else (history or [])
    while True:
        past = ''
        for turn in turns:
            if turn['role'] == 'user':
                past += model.template['INSTRUCTION'].format(input=turn['content'][:1600], round=1, bot_name=model.bot_name)
            elif turn['role'] == 'assistant':
                past += turn['content'][:2000] + model.template.get('SUFFIX', '') + model.template.get('SEP', '\n')
        prompt = past + model.template['INSTRUCTION'].format(input=text.strip(), round=1, bot_name=model.bot_name)
        ids = torch.tensor(tokenizer.encode(prompt), device='cuda').unsqueeze(0)
        if not is_adapted(model_key(record)) or ids.shape[1] <= 1888:
            break
        if not turns:
            raise ValueError('Please shorten this question to fit the tested 8B adapter context.')
        turns = turns[2:]
    with torch.inference_mode():
        if trace is not None:trace.update(history_messages_used=len(turns),input_tokens=int(ids.shape[1]))
        features = torch.cat([model.extract_feature(batch) for batch in pixels.split(4)], dim=0)
        output = model.generate(pixel_values=pixels, visual_features=features, input_ids=ids,
            attention_mask=torch.ones_like(ids, dtype=torch.bool), prompts=question,
            sparse_indices=list(range(n)), dense_indices=dense, video_prompt_masks=masks,
            video_prompt_masks_64=masks112, mask_count=[1] if masks else None,
            generation_config=model.gen_config, bos_token_id=tokenizer.bos_token_id,
            stopping_criteria=model.stop_criteria, output_hidden_states=False, return_dict_in_generate=True)
    return clean_prediction(tokenizer.decode(output.sequences[0], skip_special_tokens=False))


def segment_target(model, tokenizer, record, source, target, directory, job):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from sama_full_masks import VideoFrames, enable_state_offload
    from run_sama import clean_prediction
    # Generate a real language segmentation embedding from the first source frame.
    frames = VideoFrames(record | {'video': source}, model)
    image = frames.rgb(0)
    question = 'Please segment ' + target.rstrip('.') + '.'
    pixels = model.transformer(image).unsqueeze(0).repeat(5, 1, 1, 1).to('cuda', dtype=torch.float16)
    context = ('<img>' + '<IMG_CONTEXT>' * model.patch_token + '</img>\n') * 5 + '<IMG_CONTEXT>' * 5 + '\n'
    prompt = model.template['INSTRUCTION'].format(input=context + question, round=1, bot_name=model.bot_name)
    ids = torch.tensor(tokenizer.encode(prompt), device='cuda').unsqueeze(0)
    enable_state_offload(model)
    try:
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
            features = torch.cat([model.extract_feature(batch) for batch in pixels.split(4)], dim=0)
            generated = model.generate(pixel_values=pixels, visual_features=features, input_ids=ids,
                attention_mask=torch.ones_like(ids, dtype=torch.bool), prompts=question,
                sparse_indices=list(range(5)), dense_indices=list(range(5)), generation_config=model.gen_config,
                bos_token_id=tokenizer.bos_token_id, stopping_criteria=model.stop_criteria,
                output_hidden_states=True, return_dict_in_generate=True)
            hidden = torch.cat([step[-1][0] for step in generated.hidden_states], dim=0)
            get_seg = sys.modules[model.__class__.__module__].get_seg_hidden_states
            selected = get_seg(hidden, generated.sequences[0][:-1], seg_id=model.seg_token_idx)
            if not len(selected):
                raise ValueError('SAMA did not return a segmentation token for this target.')
            embedding = model.text_hidden_fcs(selected[:1]).detach()
            del generated, hidden, features, pixels
            state = model.grounding_encoder.get_sam2_embeddings(frames)
            state.update(offload_video_to_cpu=True, offload_state_to_cpu=True, storage_device=torch.device('cpu'))
            predictor = model.grounding_encoder.sam2_model
            for frame in range(min(5, len(frames))):
                predictor.add_language_embd(state, frame, 100, embedding.unsqueeze(0), inference=True)
            track = directory / 'track_0'
            track.mkdir(parents=True, exist_ok=True)
            for frame, _, logits in predictor.propagate_in_video(state):
                mask = (F.interpolate(logits[:, :1], size=(record['height'], record['width']),
                    mode='bilinear', align_corners=False)[0, 0] > 0).cpu().numpy()
                Image.fromarray(mask.astype(np.uint8) * 255).save(track / f'frame_{frame:06d}.png')
                if frame % 10 == 0:
                    stage(job, 'Segmenting the requested target', frames_done=frame + 1, frames_total=len(frames))
    finally:
        frames.close()


def main(job):
    import os
    import time
    from datetime import datetime,timezone
    import torch
    from resume_work import GPU_UUID
    from run_sama import load_runtime, parse_args, read_frames
    started=time.monotonic()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != GPU_UUID or torch.cuda.device_count() != 1:
        raise RuntimeError('This worker requires physical GPU 1 exclusively.')
    record = job['record']
    stage(job, 'Preparing frames')
    window = job.get('visual_window') if job['kind']=='chat' else None
    indices,dense = evidence_samples(record['frame_count'], window)
    images = read_frames(job['source'], indices)
    record['sample_indices'] = indices
    stage(job, 'Loading SAMA on GPU 1')
    key = model_key(record)
    path = require_model(key,allow_experimental_test=record.get('experimental_test',False)) if not job.get('runtime_validation') else SDP / '.checkpoints' / MODELS[key]['directory']
    if is_adapted(key) and record.get('adapter_sha256') and record['adapter_sha256']!=adapter_release(key).get('adapter_sha256'):
        raise ValueError('The experimental adapter changed since this analysis. Start a new analysis to use the current candidate.')
    model, tokenizer = load_runtime(parse_args(['--model', str(path), '--load-in-4bit', '--max-new-tokens', '96' if job['kind']=='chat' else '160']))
    if is_adapted(key):
        from peft import PeftModel
        release = adapter_release(key)
        model.language_model.is_loaded_in_4bit = True
        model.language_model = PeftModel.from_pretrained(model.language_model, release['adapter'], local_files_only=True)
        model.language_model.eval()
    extract_feature = model.extract_feature
    def bounded_vision(pixels):
        return torch.cat([extract_feature(batch) for batch in pixels.split(2 if key.startswith('sama-8b') else 4)], dim=0)
    model.extract_feature = bounded_vision
    if is_adapted(key) and job['kind']=='analysis':
        stage(job,'Predicting the experimental video category')
        record['model_suggestion']=category_suggestion(model,tokenizer,images,key)
    question = job.get('question') or ('Describe the visible road scene and sequence of events. '
        'Focus on how road users move and interact. State only what is visible; express uncertainty when an event is unclear.')
    original_question=question
    legal_request = job.get('catalog_query') or penalty_question(question)
    history = job.get('history')
    if history is None and job.get('conversation'):
        history = []
        for line in job['conversation'].splitlines():
            role, separator, content = line.partition(': ')
            if separator and role.lower() in ['user', 'assistant']:
                history.append(dict(role=role.lower(), content=content))
    from shoulder_context import measured_rule_question, measured_rule_prompt, measurement_prompt
    catalog_rule=None;catalog_prediction=None
    measurements=job.get('track_measurements')
    measured_category=measured_rule_question(measurements,original_question)
    language=job.get('language','en')
    from shoulder_position import position_evidence, position_prompt, position_answer_supported
    position=position_evidence(original_question,measurements) if measurements else None
    if measured_category:
        catalog_rule=next((r for r in job.get('catalog',[]) if r['id']=='SDP-05'),None)
        if not catalog_rule:
            raise ValueError('The catalog entry for the measured shoulder pass is unavailable.')
        catalog_prediction=dict(class_id=catalog_rule['id'],source='calibrated_vehicle_tracks',review_confirmed=False)
        question=measured_rule_prompt(measurements,catalog_rule,original_question,language)
    elif legal_request and not MODELS[key].get('native_catalog'):
        stage(job,'Identifying the category for the catalog lookup')
        latest=next((m['content'] for m in reversed(history or []) if m['role']=='assistant'),'')
        catalog_prediction=(record.get('model_suggestion') if job['kind']=='analysis' else None) or category_suggestion(
            model,tokenizer,images,key,context=original_question[:160]+' '+latest[:200],dense_indices=dense)
        catalog_rule=next((r for r in job.get('catalog',[]) if r['id']==catalog_prediction['class_id']),None)
        facts={k:catalog_rule.get(k) for k in ['id','name_en','name_ar','fine','black_points','impoundment']} if catalog_rule else None
        question+='\nSupplied catalog facts for the model-inferred category (not a confirmed finding): '+json.dumps(facts,ensure_ascii=False)
        question+='\nAnswer using the video and conversation. Use only these catalog amounts; if they are missing, say not listed. Do not invent fees.'
    if position:
        question=position_prompt(original_question,position,language)
    elif measurements and not measured_category:
        question+=measurement_prompt(measurements)
    if language=='ar' and not (measured_category or position):question+='\nAnswer in Arabic.'
    stage(job, 'Generating the video description' if job['kind'] == 'analysis' else 'Answering about this video')
    trace={}
    description = answer(model, tokenizer, images, question, record, job.get('object_id'), history,trace=trace,dense_indices=dense)
    if position and not position_answer_supported(description,position):
        retry=question+'\nIdentify the vehicle by its road position and track number only.'
        description=answer(model,tokenizer,images,retry,record,job.get('object_id'),history,trace=trace,dense_indices=dense)
        if not position_answer_supported(description,position):
            raise ValueError('SAMA could not identify the measured vehicle consistently. Open the shoulder evidence for the tracked pair.')
    if measured_category:
        from shoulder_answer_check import measured_answer_supported
        if not measured_answer_supported(description,original_question,catalog_rule,language):
            retry='Answer only with the possible maneuver' if not legal_request else 'Give the requested catalog penalty if the maneuver is confirmed'
            question=measured_rule_prompt(measurements,catalog_rule,original_question,language)+'\n'+retry+'.'
            description=answer(model,tokenizer,images,question,record,job.get('object_id'),history,trace=trace,dense_indices=dense)
            if not measured_answer_supported(description,original_question,catalog_rule,language):
                raise ValueError('SAMA could not give an answer consistent with the measured pass. Open the shoulder evidence to review the sequence.')
    if re.sub(r'[\W_]+', '', description.lower()) in ['', 'sure', 'surethesegmentationresultis']:
        description = answer(model, tokenizer, images, question+'\nGive a concrete answer based on the visible video.',record,job.get('object_id'),history,trace=trace,dense_indices=dense)
    if re.sub(r'[\W_]+', '', description.lower()) in ['', 'sure', 'surethesegmentationresultis']:
        raise ValueError('SAMA returned no usable text answer. Try selecting a mask track and asking a more specific question.')
    if not description:
        raise RuntimeError('SAMA returned an empty answer.')
    used=trace.get('history_messages_used',0)
    generation=dict(engine='SAMA',model_key=key,adapter_sha256=record.get('adapter_sha256'),
        generated_at=datetime.now(timezone.utc).isoformat(),question=original_question,
        sample_indices=indices,history_messages_used=used,
        history_message_ids=job.get('history_message_ids',[])[-used:] if used else [],
        input_tokens=trace.get('input_tokens'),model_output=description,
        elapsed_seconds=round(time.monotonic()-started,3),catalog_prediction=catalog_prediction,
        catalog_reference=catalog_rule,physical_gpu=1,cached_response=False)
    if window is not None:
        generation.update(visual_window=window,dense_sample_indices=[indices[i] for i in dense])
    if job.get('track_measurements'):
        generation['track_measurements']=job['track_measurements']
    if position:
        generation['position_evidence']=position
    result = dict(answer=description,generation=generation,answer_source='sama_model_catalog' if catalog_rule else 'sama_model')
    if job['kind'] == 'analysis':
        write_json(job['result'],dict(result,record=record,partial=True))
        if job.get('target'):
            mask_root = Path(job['directory']) / 'masks'
            context = model.language_model.disable_adapter() if is_adapted(key) else nullcontext()
            with context:
                segment_target(model, tokenizer, record, job['source'], job['target'], mask_root, job)
            record.update(mask_root=str(mask_root), tracks=[0], evidence_source='SAMA text-conditioned integrated SAM2 decoder; no input boxes or masks')
        del model
        torch.cuda.empty_cache()
        record.update(model_key=key, model=MODELS[key]['label'] + ' / NF4 language model', model_fine_tuned=is_adapted(key))
        write_json(job['result'],dict(result,record=record,partial=True))
        preview = str(Path(job['directory']) / 'preview.mp4')
        render(job | dict(destination=preview, record=record, flags={}, result=str(Path(job['directory']) / 'render-result.json')))
        record['preview_path'] = preview
        if record.get('mask_root'):
            overlay = str(Path(job['directory']) / 'overlay.mp4')
            render(job | dict(destination=overlay, record=record, flags=dict(masks=True, boxes=False, ids=False), result=str(Path(job['directory']) / 'render-result.json')))
            record['overlay_path'] = overlay
        result['record'] = record
    write_json(job['result'], result)


if __name__ == '__main__':
    import os
    os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'threads;2'
    payload = json.loads(Path(sys.argv[1]).read_text())
    try:
        main(payload)
    except Exception as exc:
        path = Path(payload['result'])
        partial = json.loads(path.read_text()) if path.exists() else {}
        write_json(payload['result'], partial | dict(error=str(exc)))
        raise
