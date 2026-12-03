#!/usr/bin/env python3
"""Build an honest delivery snapshot from existing results, without CUDA or source changes."""
import html
import json
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

SDP=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(SDP/'SAMA/cctvgpt'))
from models import all_models,adapter_release
from training_review import queue_items

DEST=SDP/'reports/shaheen'


def read(path):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return {}


def main():
    DEST.mkdir(exist_ok=True)
    dataset=read(SDP/'SDP-sama/dataset.json')['videos']
    masks={}
    for suffix in ['4b','8b']:
        completed=tracks=frames=0
        for row in dataset:
            folder=SDP/('SDP-sama/full_masks_'+suffix)/row['video_id']
            value=read(folder/'result.json')
            if value.get('state')=='complete' and (folder/'overlay.mp4').is_file():
                completed+=1;tracks+=value['tracks_complete'];frames+=row['frame_count']*value['tracks_complete']
        masks[suffix]=dict(videos=completed,total_videos=len(dataset),tracks=tracks,mask_frames=frames,
            verification='Completion manifests and saved overlays; PNG files are not individually rescanned')
    database=SDP/'SAMA/cctvgpt/var/cctvgpt.sqlite3'
    connection=sqlite3.connect('file:'+str(database)+'?mode=ro',uri=True);connection.row_factory=sqlite3.Row
    queue=queue_items(connection,1)
    saved=dict(analyses=connection.execute('SELECT COUNT(*) FROM analyses').fetchone()[0],
        reviewer_events=connection.execute("SELECT COUNT(*) FROM detections WHERE source='reviewer'").fetchone()[0],
        review_sources=len(queue),complete_reviews=sum(row['review_state']=='complete' for row in queue))
    connection.close()
    experiment=SDP/'SDP-sama/multiturn_8b_v3'
    training=read(experiment/'train_result.json');evaluation=read(experiment/'evaluation.json')
    runtime=read(experiment/'runtime_smoke.json');release=adapter_release()
    report=dict(updated_at=datetime.now(ZoneInfo('Asia/Dubai')).isoformat(),app_url='http://127.0.0.1:8787',
        identity_guide=str(SDP/'SHAHEEN_Concise_Interface_Guide.pdf'),models=all_models(),masks=masks,saved_workspace=saved,
        browser_regression=read(DEST/'browser-check.json'),training_review_checks=read(DEST/'training-review-qa.json'),
        research_mode_checks=read(DEST/'research-mode-qa.json'),implementation_checks=read(DEST/'implementation_checks.json'),
        actual_candidate_checks=read(DEST/'actual-candidate-qa.json'),research_example=read(DEST/'research_example.json'),
        evidence_support_checks=read(DEST/'evidence-support-qa.json'),input_coverage=read(DEST/'input_coverage.json'),
        delivered_workspace_checks=read(DEST/'delivery-browser-qa.json'),source_bundle=read(DEST/'source_bundle.json'),
        branding_checks=read(DEST/'logo-qa.json'),
        latest_development_experiment=dict(version='v4',
            design=read(SDP/'SDP-sama/multiturn_8b_v4/data_summary.json'),
            progress=read(SDP/'SDP-sama/multiturn_8b_v4/worker_progress.json'),
            training=read(SDP/'SDP-sama/multiturn_8b_v4/train_result.json'),
            evaluation=read(SDP/'SDP-sama/multiturn_8b_v4/evaluation.json'),
            quality_review=read(SDP/'SDP-sama/multiturn_8b_v4/quality_review.json'),
            runtime=read(SDP/'SDP-sama/multiturn_8b_v4/runtime_smoke.json'),
            research_example=read(DEST/'v4_research_example.json'),
            browser_checks=read(DEST/'v4-actual-candidate-qa.json')),
        additional_unboxed_video=read(DEST/'unboxed_video_result.json'),
        reviewed_multiturn_data=read(SDP/'SDP-sama/reviewed_multiturn_8b/data_summary.json'),
        project_complete=False,
        training_progress=read(experiment/'worker_progress.json'),training_complete=training.get('passed',False),
        training_coverage=read(experiment/'training_coverage.json'),
        fresh_test_complete=evaluation.get('technical_checks_passed',False),runtime_smoke=runtime,
        category_results=dict(base=evaluation.get('base'),adapted=evaluation.get('adapted')),
        adapter_quality_approved=release.get('quality_review_passed') is True,
        model_quality_review=read(experiment/'quality_review.json'),
        development_diagnostics=dict(vehicle_crops=read(SDP/'SDP-sama/region_probe_8b_full/results.json'),
            temporal_features=read(SDP/'SDP-sama/temporal_probe_8b/results.json'),
            annotation_evidence=read(SDP/'SDP-sama/annotation_evidence_audit/results.json')),
        automatic_event_timing_trained=False,
        remaining_work=['Collect verified visible-event labels, source start/end/key frames and vehicle identities in the review queue.',
            'Resolve the evidence basis for cause/condition labels; source reports stay separate from visual-only targets.',
            'Train and independently evaluate an improved SAMA-8B model before enabling automatic category/event-timing claims.'],
        missing_sources=['5.14','14.11'],
        limitations=['Exact evidence frames are saved reviewer choices. No automatic event-timing accuracy is claimed.',
            'The penalties workbook is supplied data, not an independently verified legal source.',
            'Native-mask overlap against SAM3 pseudo-masks is not human-ground-truth segmentation accuracy.',
            'Small, byte-disjoint video splits do not establish camera-independent generalization.',
            'Research testing does not imply approval for normal use.'])
    (DEST/'project_status.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    esc=lambda value:html.escape(str(value))
    text='<!doctype html><meta charset="utf-8"><title>SHAHEEN delivery status</title><style>body{font:16px system-ui;max-width:1100px;margin:40px auto;padding:0 20px}table{border-collapse:collapse;width:100%}td,th{border:1px solid #dde;padding:12px;text-align:left}aside{background:#fff1cb;padding:16px}p{line-height:1.6}</style><h1>SHAHEEN delivery status</h1>'
    text+='<p>Snapshot: '+esc(report['updated_at'])+'</p><p><a href="http://127.0.0.1:8787">Open SHAHEEN</a> · <a href="http://127.0.0.1:8787/#/training-review?pending=1">Review annotations</a></p>'
    text+='<aside>The software workflow and model experiment are reported separately. A completed training run or runtime test does not establish recognition accuracy.</aside>'
    text+='<h2>Saved masks</h2><table><tr><th>Model</th><th>Complete videos</th><th>Targets</th><th>Mask frames</th></tr>'
    for key,value in masks.items():text+='<tr>'+''.join('<td>'+esc(item)+'</td>' for item in [key,str(value['videos'])+'/'+str(value['total_videos']),value['tracks'],value['mask_frames']])+'</tr>'
    text+='</table><h2>Workspace</h2><p>'+esc(saved)+'</p><h2>Previous SAMA-8B v3 held-out test</h2><p>Training complete: '+esc(report['training_complete'])+'; fresh test complete: '+esc(report['fresh_test_complete'])+'; quality approved: '+esc(report['adapter_quality_approved'])+'</p>'
    text+='<p>'+esc(report['category_results'])+'</p><p><a href="../../SDP-sama/multiturn_8b_v3/evaluation.html">Fresh-test answers and category comparison</a></p>'
    text+='<h2>Checks</h2><p>'+esc(report['implementation_checks'])+'</p><p>Full browser regression: '+esc(report['browser_regression'].get('passed',False))+'; annotation-review browser: '+esc(report['training_review_checks'].get('passed',False))+'; research-mode browser fixture: '+esc(report['research_mode_checks'].get('passed',False))+'</p>'
    text+='<h2>Additional supplied clip</h2>'
    extra=report['additional_unboxed_video']
    if extra.get('passed'):
        text+='<p>15.4 had no box annotation. Native text-prompted SAMA-8B masks: '+esc(extra.get('mask_frames'))+'/'+esc(extra.get('source_frames'))+' frames. This is a runtime/coverage result, not segmentation or classification accuracy. <a href="'+esc(extra['url'])+'">Open actual result</a></p><img src="unboxed-native-masks.jpg" alt="Nine sampled native-mask overlays" style="max-width:100%">'
    text+='<h2>Evidence and multi-turn workflow</h2><p>Exact source-frame inspector, evidence attribution, grounded saved-review chat and report/PDF browser checks: '+esc(report['evidence_support_checks'].get('passed',False))+'. Original reference labels remain unchanged.</p>'
    text+='<p>Delivered real-workspace browser check: '+esc(report['delivered_workspace_checks'].get('passed',False))+'. <a href="'+esc(Path(report['source_bundle'].get('archive','SHAHEEN_application_20261130.tar.gz')).name)+'">Application source bundle</a> (weights and private workspace stored separately).</p>'
    text+='<p>Reviewed visual training sources: '+esc(report['reviewed_multiturn_data'].get('train_sources',0))+'; validation sources: '+esc(report['reviewed_multiturn_data'].get('validation_sources',0))+'. Externally reported causes are kept out of visual-only targets. <a href="handover.txt">Run and review instructions</a></p>'
    text+='<h2>Remaining project requirements</h2><ul>'+''.join('<li>'+esc(line)+'</li>' for line in report['remaining_work'])+'</ul>'
    text+='<h2>Further development diagnostics</h2><p><a href="../../SDP-sama/region_probe_8b_full/report.html">Manual-box crop comparison</a> · <a href="../../SDP-sama/temporal_probe_8b/report.html">Temporal-feature comparison</a> · <a href="../../SDP-sama/annotation_evidence_audit/report.html">Annotation evidence review</a></p>'
    v4=report['latest_development_experiment']
    if v4['design']:
        text+='<h2>Latest development experiment: v4</h2><p>'+esc(v4['design']['scope'])+'</p>'
        text+='<p>Category sources: '+esc(v4['design']['category_training_sources'])+'; provisionally curated scene sources: '+esc(v4['design']['curated_scene_sources'])+'; reference-answer history excluded. Original annotations and saved reviewer events are preserved. Event timing is not trained.</p>'
        text+='<p>Progress snapshot: '+esc(v4['progress'])+'</p>'
        if v4['evaluation']:
            text+='<p><a href="../../SDP-sama/multiturn_8b_v4/evaluation.html">Matched base/v3/v4 development results and conversations</a></p><p>This validation set was used for selection; it is not an independent test. No new production model is approved.</p>'
            text+='<table><tr><th>Model</th><th>Category matches</th><th>Normal clips flagged</th></tr>'
            for variant,measure in v4['evaluation']['comparison'].items():
                text+='<tr>'+''.join('<td>'+esc(value)+'</td>' for value in [variant,
                    str(measure['correct'])+'/'+str(measure['videos']),
                    str(measure['normal_false_positives'])+'/'+str(measure['normal_videos'])])+'</tr>'
            text+='</table><p>'+esc(v4['quality_review'].get('reason','Quality review pending.'))+'</p>'
            if v4['research_example']:
                text+='<p><a href="'+esc(v4['research_example']['url'])+'">Open actual v4 research runtime example</a>. Native-mask runtime check: '+esc(v4['runtime'].get('passed',False))+'; real-workspace browser check: '+esc(v4['browser_checks'].get('passed',False))+'.</p>'
    text+='<h2>Practical limits</h2><ul>'+''.join('<li>'+esc(line)+'</li>' for line in report['limitations'])+'</ul>'
    (DEST/'project_report.html').write_text(text)
    print(json.dumps({key:report[key] for key in ['updated_at','training_complete','fresh_test_complete','adapter_quality_approved','category_results','saved_workspace']},indent=2))


if __name__=='__main__':main()
