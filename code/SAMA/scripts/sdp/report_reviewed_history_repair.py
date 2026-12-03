"""Score and render the paired-history diagnostic from saved generations and review decisions."""
from collections import Counter
from html import escape
from pathlib import Path

from reviewed_history_repair import OUT, old, preflight, save_json

ARMS = ('fixed','fresh','same_group','rephrased')
LABELS = {
    'fixed':'Original swap with fixed prior dialogue', 'fresh':'Original swap with each model’s own dialogue',
    'same_group':'Swap within normal clips or within event clips', 'rephrased':'Original swap with the alternate question'
}


def verify_dialogue(case):
    history=[]
    for turn in case['turns']:
        if turn['history']!=history or not turn['text'].strip():
            raise ValueError('Missing generated turn or incorrect conversation history.')
        history.extend([dict(role='user',content=turn['question']),dict(role='assistant',content=turn['text'])])
    if len(history)!=8 or case['category']['history'] or case['direct_type']['history']:
        raise ValueError('Unexpected dialogue or standalone context.')


def finish():
    design=preflight()
    refs={r['video_id']:r for r in old.rows(old.REVIEW)}
    manual=old.read(OUT/'semantic_review.json')
    baseline=old.read(old.OUT/'candidate_raw.json')
    scores={};runs={};details=[]
    for variant in ('parent','repair'):
        path=OUT/(variant+'_raw.json')
        if old.digest(path)!=manual['output_sha256'][variant]:
            raise ValueError('Raw predictions have changed since assessment.')
        run=old.read(path);judge=manual['cases'][variant]
        if set(run['cases'])!=set(old.IDS) or set(run['controls'])!=set(old.IDS) or set(judge)!=set(old.IDS):
            raise ValueError('Incomplete coverage.')
        counts=Counter();runs[variant]=run
        for vid,case in run['cases'].items():
            verify_dialogue(case)
            r=judge[vid];normal=vid in old.IDS[:3]
            counts['category']+=case['category']['text']==refs[vid]['provided_category']
            counts['normal_false_accusation']+=int(normal and r['accused'])
            counts['dialogue']+=r['dialogue']
            counts['standalone']+=r['standalone']
            counts['exact_train_turns']+=sum(x['text']==y['content'] for x,y in zip(case['turns'],refs[vid]['reviewed_conversation'][1::2]))
            cond=run['controls'][vid];entry=design['pair_plan'][vid]
            for arm in ARMS:
                c=cond[arm]
                target=entry['same_group' if arm=='same_group' else 'primary']
                source=(case if arm=='fresh' else baseline['cases'][vid])['turns'][2]
                if c['video']!=target or c['reply']['history']!=source['history']:
                    raise ValueError('Incorrect donor video or history.')
                if c['reply']['question']!=(old.FOLLOW if arm=='rephrased' else old.CATEGORY):
                    raise ValueError('Incorrect prompt.')
                if arm!='rephrased' and c['reply']['prompt_sha']!=source['prompt_sha']:
                    raise ValueError('Text prefix changed during a visual intervention.')
                counts[arm]+=r[arm]
            counts['swap_id']+=cond['category']['reply']['text']==refs[entry['primary']]['provided_category']
        scores[variant]=dict(counts)
    s=scores['repair']
    passed=all(s[key]==6 for key in ('category','dialogue','standalone','fixed','fresh','swap_id')) and s['normal_false_accusation']==0
    report=dict(completed=True,development_gate_passed=passed,training_sources=6,independent_test_sources=0,
                metrics=scores,shaheen_deployed=False,decision=manual['finding'],scope=design['evaluation'])
    save_json(OUT/'results.json',report)
    esc=lambda x:escape(str(x))
    parts=['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
           '<title>SHAHEEN · SAMA-8B paired-history pilot</title><style>body{max-width:1020px;margin:24px auto;padding:0 15px;color:#18333b;font:16px/1.5 system-ui}table{border-collapse:collapse}td,th,details{border:1px solid #c8d5d4;padding:8px}th{text-align:left}details{margin:8px 0}summary{cursor:pointer;font-weight:600}dt{font-weight:600;margin-top:6px}dd{margin-left:1em}</style>',
           '<h1>Paired-history SAMA-8B pilot</h1><p>'+esc(manual['finding'])+'</p>',
           '<p>Both adapters saw all six training videos. The repair withheld the six original ordered swap combinations and six additional combinations within the normal or event groups. The comparison measures dependence on footage in this controlled setting.</p>',
           '<p>Training used four passes and 108 adapter updates. For paired questions, the model saw the same prior conversation with two normal and two event videos. Each target described the current video. Each ordinary evaluation dialogue used that model’s own generated answers.</p>',
           '<table><tr><th>Measure</th><th>Earlier six-video pilot</th><th>Paired-history repair</th></tr>']
    metrics=[('category','Correct category IDs',6),('dialogue','Supported four-turn dialogues',6),('standalone','Correct standalone violation types',6),
             ('normal_false_accusation','Normal clips falsely accused in ordinary chat',3),('swap_id','Correct category IDs on swapped footage',6)]
    metrics.extend((arm,LABELS[arm],6) for arm in ARMS)
    metrics.append(('exact_train_turns','Verbatim matches to the reviewed answers',24))
    for k,label,n in metrics:
        parts.append(f'<tr><td>{esc(label)}</td><td>{scores["parent"][k]}/{n}</td><td>{s[k]}/{n}</td></tr>')
    parts+=['</table><p>The fixed-history comparison uses the earlier model’s saved scene and actor replies for both adapters. The alternate question is “And the violation type?” Raw outputs, prompt hashes and histories accompany the report. The earlier ordinary replies and original swaps were reused from the preceding run. Identical fixed and fresh queries reuse the same generation.</p>',
            '<h2>Answers by source</h2>']
    for host in old.IDS:
        source=refs[host]
        parts+=['<details><summary>'+esc(host+' · '+source['provided_category_name'])+'</summary><p>'+esc(source['visible_action'])+
                ' <a href="../../reports/shaheen/root_cause_review_20261202/priority_review.html#case-'+esc(host)+'">Reviewed footage</a></p>']
        for variant in ('parent','repair'):
            run=runs[variant];case=run['cases'][host];j=manual['cases'][variant][host]
            parts+=['<h3>'+('Earlier pilot' if variant=='parent' else 'Paired-history repair')+'</h3><p>'+esc(j['reason'])+'</p><dl>']
            for turn in case['turns']:
                parts+=['<dt>'+esc(turn['question'])+'</dt><dd>'+esc(turn['text'])+'</dd>']
            parts+=['<dt>Standalone violation type</dt><dd>'+esc(case['direct_type']['text'])+'</dd>']
            for arm in ARMS:
                v=run['controls'][host][arm]
                parts+=['<dt>'+esc(LABELS[arm]+' · footage '+v['video']+' · '+('supported' if j[arm] else 'missed'))+'</dt><dd>'+esc(v['reply']['text'])+'</dd>']
            parts+=['</dl>']
        parts+=['</details>']
    parts+=['<p><a href="design.json">Design and reserved swaps</a> · <a href="results.json">Scores</a> · <a href="semantic_review.json">Text assessment</a> · <a href="repair_raw.json">Repair generations</a></p></html>']
    (OUT/'report.html').write_text(''.join(parts))
    return report


if __name__=='__main__':print(finish())
