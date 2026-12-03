#!/usr/bin/env python3
"""Write a caption and prediction comparison for a completed SAMA pilot."""
import argparse
import csv
import html
import json
from pathlib import Path


def compare(baseline, candidate, videos):
    rows = []
    for video in videos:
        old = json.loads((baseline / (video + '.json')).read_text())
        new = json.loads((candidate / (video + '.json')).read_text())
        if (old['frame_indices'] != new['frame_indices'] or old['generation'] != new['generation']
                or old.get('crop_bounds') != new.get('crop_bounds')
                or old.get('mask_resize', 'nearest') != new.get('mask_resize', 'nearest')):
            raise ValueError(f'Pilot inputs or generation settings differ for {video}')
        for answer in new['predictions']:
            previous = next(p for p in old['predictions'] if p['track_id'] == answer['track_id'])
            if previous['question'] != answer['question']:
                raise ValueError(f'Pilot prompts differ for {video}')
            rows.append(dict(video_id=video, task='scene' if answer['track_id'] is None else f"track {answer['track_id']}",
                reference=new['reference']['caption'], baseline=previous['prediction'], candidate=answer['prediction']))
    report = dict(baseline=str(baseline), candidate=str(candidate),
        evaluation='Matched inputs and prompts. Descriptions require manual review; no accuracy score is assigned.',
        rows=rows)
    (candidate / 'comparison.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    columns = ['video_id', 'task', 'reference', 'baseline', 'candidate']
    with (candidate / 'comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    headings = ['Video', 'Task', 'Reference caption', 'SAMA-1B / FP16', 'SAMA-4B / NF4 language model']
    table = '<tr>' + ''.join(f'<th>{html.escape(x)}</th>' for x in headings) + '</tr>'
    for row in rows:
        table += '<tr>' + ''.join(f'<td>{html.escape(row[k])}</td>' for k in columns) + '</tr>'
    destination = candidate / 'comparison.html'
    destination.write_text('<!doctype html><meta charset="utf-8"><title>SAMA pilot comparison</title>'
        '<style>body{font:16px system-ui;margin:24px}table{border-collapse:collapse;width:100%}'
        'th,td{padding:12px;border:1px solid #bbb;text-align:left;vertical-align:top}th{background:#eee}</style>'
        '<h1>SAMA pilot comparison</h1><p>' + html.escape(report['evaluation']) + '</p><table>' + table + '</table>')
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--videos', nargs='+', required=True)
    args = parser.parse_args()
    print(compare(args.baseline, args.candidate, args.videos))
