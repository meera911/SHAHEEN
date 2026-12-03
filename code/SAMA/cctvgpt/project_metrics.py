"""Compact, source-backed research metrics; no model inference or raw video data."""
import json
from pathlib import Path

SDP=Path(__file__).resolve().parents[2]


def read(path):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return {}


def evaluation_summary(base=SDP):
    root=base/'SDP-sama';comparison=read(root/'multiturn_8b_v4/evaluation.json').get('comparison',{})
    v6=read(root/'multiturn_8b_v6/evaluation.json');v7=read(root/'multiturn_8b_v7/evaluation.json')
    v8=read(root/'multiturn_8b_v8/evaluation.json');v8_training=read(root/'multiturn_8b_v8/train_result.json')
    rows=[]
    for key,label in [('base','SAMA 8B base'),('v3','SAMA 8B v3'),('v4','SAMA 8B v4')]:
        value=comparison.get(key)
        if value:rows.append(dict(id=key,label=label,category_correct=value['correct'],videos=value['videos'],
            normal_false_positives=value['normal_false_positives'],normal_videos=value['normal_videos'],
            temporal_iou=None,research_only=key!='base',quality_approved=False))
    for name,value in [('v6',v6.get('candidate')),('v7',v7.get('candidate'))]:
        if value:rows.append(dict(id=name,label='SAMA 8B '+name,category_correct=value['category_correct'],videos=value['videos'],
            normal_false_positives=value['normal_category_false_positives'],normal_videos=value['normal_videos'],
            temporal_iou=value['event_mean_temporal_iou'],research_only=True,quality_approved=False,
            rejected=name=='v7',event_detections=value.get('event_detection_correct'),event_videos=value.get('event_detection_total')))
    if v8.get('technical_checks_passed') and v8.get('candidate'):
        value=v8['candidate']
        rows.append(dict(id='v8',label='SAMA 8B v8',category_correct=value['category_correct'],videos=value['videos'],
            normal_false_positives=value['normal_category_false_positives'],normal_videos=value['normal_videos'],temporal_iou=None,
            research_only=True,quality_approved=False,rejected=not v8.get('development_gate_passed'),
            event_detections=value['event_detections'],event_videos=value['event_videos']))
    v8_summary=None
    if v8.get('technical_checks_passed'):
        v8_summary=dict(optimizer_updates=v8_training.get('optimizer_steps'),planned_updates=v8_training.get('planned_optimizer_steps'),
            stopped_early=v8_training.get('stopped_early'),before_loss=v8_training.get('initial_validation_loss'),
            after_loss=v8_training.get('validation_loss'),development_gate_passed=v8.get('development_gate_passed'),
            normal_chat_false_claims=(v8.get('candidate') or {}).get('direct_normal_false_claims'),
            normal_videos=(v8.get('candidate') or {}).get('normal_videos'),deployed=False)
    head=read(root/'event_head_cpu_v1/results.json')
    head_summary={k:head.get(k) for k in ('event_detections','event_videos','normal_false_alarms','normal_videos','event_mean_temporal_iou',
        'full_clip_event_mean_temporal_iou','training_prior_event_mean_temporal_iou')} if head else None
    annotations=read(root/'temporal_groundtruth_v1/data_summary.json')
    inventory=read(base/'reports/shaheen/final_delivery_20261201/inventory.json')
    dialogue=read(root/'detector_guided_dialogue_v1/qualitative_review.json')
    dialogue_summary={k:dialogue.get(k) for k in ('event_videos','normal_videos','baseline_exact_type_matches','guided_exact_type_matches',
        'baseline_normal_violation_claims','guided_normal_violation_claims','guided_event_abstentions')} if dialogue else None
    all_examples=read(root/'all_examples_8b_v8/summary.json')
    if not all_examples.get('technical_checks_passed'):all_examples=None
    patch_probe=read(root/'moving_patch_probe_8b/results.json')
    patch_scores=patch_probe.get('results',{}).get('combined') if patch_probe.get('completed') else None
    motion_folder=root/'shoulder_pass_motion_v3'
    motion=read(motion_folder/'results.json') if (motion_folder/'report.html').is_file() else {}
    motion_counts=motion.get('counts') if motion.get('completed') else None
    region_folder=root/'shoulder_pass_multiregion_v2'
    region_counts=read(region_folder/'results.json').get('counts') if (region_folder/'report.html').is_file() else None
    geometry_folder=root/'shoulder_pass_geometry_v1'
    geometry=read(geometry_folder/'results.json')
    geometry_counts=geometry.get('counts') if geometry.get('completed') and (geometry_folder/'report.html').is_file() else None
    edge_folder=root/'road_edge_localization_8b_v1'
    edge=read(edge_folder/'results.json')
    edge_scores=edge.get('scores') if edge.get('completed') and (edge_folder/'report.html').is_file() else None
    def shoulder_study(name):
        study=read(root/name/'results.json')
        if study.get('completed') and (root/name/'report.html').is_file():
            return dict(scores=study['scores'],gate_passed=study['gate_passed'])
    return dict(scope='Repeated development validation, not independent deployment accuracy.',classification=rows,
        fine_tuning_completed=bool(v6.get('technical_checks_passed') or comparison.get('v3')),
        adapter_quality_approved=False,head=head_summary,dialogue=dialogue_summary,v8=v8_summary,all_examples=all_examples,
        road_edge=edge_scores,shoulder_geometry=geometry_counts,shoulder_regions=region_counts,shoulder_motion=motion_counts,patch_probe=patch_scores,
        shoulder=shoulder_study('shoulder_multiturn_8b_v1'),camera_pairs=shoulder_study('shoulder_camera_pairs_8b_v2'),
        reference_videos=annotations.get('available_videos'),missing_source_ids=annotations.get('missing_sources',[]),
        native_masks=inventory.get('native_masks'),
        full_clip_temporal_iou=(v6.get('candidate') or {}).get('full_clip_baseline_mean_temporal_iou'),
        category_count=20,normal_validation_videos=2,
        limitations=['Only 15 fixed validation videos, with two normal clips; they have been reused for model selection.',
                    'Category-ID decoding, open-ended dialogue and binary event detection are different tasks.',
                    'Native mask file coverage does not establish human-ground-truth segmentation accuracy.',
                    'Supplied annotations are references, not fresh model predictions.'])
