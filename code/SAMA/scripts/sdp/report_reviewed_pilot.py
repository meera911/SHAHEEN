"""Render the six-video diagnostic and raw comparison replies after semantic review."""
import html
from pathlib import Path

from reviewed_pilot_contract import OUT,REVIEW,read,rows


def render():
    esc=lambda x:html.escape(str(x))
    evaluation=read(OUT/'evaluate.json'); assessment=read(OUT/'quality_review.json')
    held=read(OUT/'replay.json');old=read(OUT/'legacy.json')
    old_ids=[r for r in old['comparisons'] if r['kind']=='id']
    drift=max(r['max_branch_score_delta'] for r in old_ids)
    train=read(OUT/'train.json');ref={r['video_id']:r for r in rows(REVIEW)}
    models={k:read(OUT/(k+'_raw.json')) for k in ('v6','candidate')}
    parts=['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>SHAHEEN · Six-video SAMA-8B diagnostic</title><style>body{font:16px/1.5 system-ui;color:#172f38;max-width:1040px;margin:auto;padding:20px}details,td,th{border:1px solid #bccac8;padding:8px}details{margin:8px 0}summary{cursor:pointer;font-weight:650}table{border-collapse:collapse}th{text-align:left}dd{margin:.2em 0 .7em 1em}small{color:#425967}a{color:#075761}</style>',
           '<h1>Six-video SAMA-8B diagnostic</h1><p>'+esc(assessment['decision'])+'</p>',
           '<h2>Reproducing the SHAHEEN worker</h2>',
           f'<p>The matched cache reproduced {held["identical_replies"]}/9 native V6 token sequences across three training clips. The older cache and language precision reproduced {old["identical_replies"]}/9 with the same decoding settings and history.</p>',
           f'<p>The matched evaluator reproduced the constrained category scores exactly. The older visual cache differed at the classifier input for {sum(not r["identical_visual"] for r in old_ids)}/3 sources. The largest absolute change in a constrained token score was {drift:.5f}. V6 still gave the same category IDs on these clips.</p>',
           '<table><thead><tr><th>Video</th><th>Task</th><th>Native V6</th><th>Matched cache</th><th>Older path</th></tr></thead><tbody>']
    for a,b in zip(held['comparisons'],old['comparisons']):
        parts.append('<tr>'+''.join('<td>'+esc(x)+'</td>' for x in [a['video_id'],a['arm'],a['native'],a['replay']['text'],b['replay']['text']])+'</tr>')
    parts+=['</tbody></table><h2>Training fit</h2>',
            f'<p>The candidate started from V6 and trained for {train["updates"]} optimizer updates on three normal and three event clips. Codex assessed the answers against the reviewed footage. All six videos were available during training.</p>',
            '<table><thead><tr><th>Measure</th><th>V6</th><th>Candidate</th></tr></thead><tbody>']
    for label,key,den,source in [('Category ID','category_correct',6,evaluation['metrics']),('Normals with a false accusation','normals_accused',3,assessment['metrics']),
                                 ('Coherent four-turn conversations','dialogue_correct',6,assessment['metrics']),('Standalone type answers supported by the footage','standalone_type_correct',6,assessment['metrics']),('Verbatim matches to reviewed training answers','exact_reviewed_turns',24,assessment['metrics']),('Swapped category IDs matching the donor','swapped_category_matches_donor',6,evaluation['metrics']),
                                 ('Fixed-history type answers following the donor','swapped_type_correct',6,assessment['metrics'])]:
        parts.append(f'<tr><td>{label}</td><td>{source["v6"][key]}/{den}</td><td>{source["candidate"][key]}/{den}</td></tr>')
    parts+=['</tbody></table><h2>Video evidence and model answers</h2>']
    for vid in models['v6']['cases']:
        r=ref[vid]
        url=Path(REVIEW.parent/'priority_review.html').relative_to(REVIEW.parent)
        href='../../reports/shaheen/root_cause_review_20261202/'+str(url)+'#case-'+vid
        parts+=['<details><summary>'+esc(vid+' · '+r['provided_category_name'])+'</summary>',
                '<p>'+esc(r['visible_action'])+' <a href="'+href+'">Reviewed frames and dialogue</a></p>']
        for k,model in models.items():
            case=model['cases'][vid];swap=model['swaps'][vid];qual=assessment['cases'][k][vid]
            parts+=['<h3>'+esc(k.upper())+'</h3><p>Predicted ID · '+esc(case['category']['text'])+'</p><dl>']
            for turn in case['turns']:
                parts+=['<dt>'+esc(turn['question'])+'</dt><dd>'+esc(turn['text'])+'</dd>']
            parts+=['<dt>Standalone type question</dt><dd>'+esc(case['direct_type']['text'])+'</dd></dl>',
                 '<p>After substituting video '+esc(swap['donor'])+' and keeping the original history · '+esc(swap['followup']['text'])+'</p>',
                 '<p><small>'+esc(qual['reason'])+' '+esc(qual['swap_reason'])+'</small></p>']
        parts+=['</details>']
    parts+=['<p><a href="design.json">Experiment design</a> · <a href="scoring_protocol.json">Scoring protocol</a> · <a href="quality_review.json">Evidence assessments</a> · <a href="candidate_raw.json">Candidate generations</a></p></html>']
    (OUT/'report.html').write_text(''.join(parts))


if __name__=='__main__':render()
