"""Coverage, source provenance and label leakage for the V8 data preparation."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import prepare_8b_v8 as data


def source(category,number=1,split='train'):
    sha=hashlib.sha256(f'{category}-{number}-{split}'.encode()).hexdigest()
    return dict(video_id=f'{category}.{number}',class_id=f'SDP-{category:02d}',split=split,source_video_sha256=sha,
        video=f'/source/{sha}.mp4',frame_count=100,fps=30.,video_available=True,has_violation=category<18,
        catalog=dict(class_id=f'SDP-{category:02d}',name_en='Phone distraction' if category==8 else 'Swerving' if category==1 else 'Normal driving',
                     fine='SECRET_FEE_1000'),messages=[m for i in range(4) for m in
            [dict(role='user',content=f'Q{i}'),dict(role='assistant',content='SECRET_PLATE_123 SECRET_SCENE')]])


def rollout(records):
    return dict(passed=True,split='train',generated_history=True,reference_answers_supplied=False,adapter_sha256='adapter',
        records={r['video_id']:dict(video_id=r['video_id'],source_sha256=r['source_video_sha256'],history=[m for i in range(4) for m in
            [dict(role='user',content=f'Q{i}'),dict(role='assistant',content=f'Model reply {i}')]]) for r in records})


class V8Tests(unittest.TestCase):
    def test_category_targets_omit_unverified_source_details_without_changing_original(self):
        row=source(8);original=copy.deepcopy(row);prepared=data.make_row(row,'train')
        self.assertEqual(row,original)
        self.assertTrue(prepared['context_evidence_required']);self.assertFalse(prepared['visual_evidence_independently_confirmed'])
        self.assertEqual(prepared['class_id'],'SDP-08');self.assertIn('Phone distraction',prepared['messages'][1]['content'])
        self.assertNotIn('SECRET_',str(prepared));self.assertEqual(len(prepared['messages']),6)

    def test_normal_answer_is_explicit_without_fabricated_event_or_timing(self):
        prepared=data.make_row(source(18),'train')
        self.assertTrue(all('No traffic violation is apparent.' in m['content'] for m in prepared['messages'] if m['role']=='assistant'))
        self.assertFalse(prepared['automatic_timing_target']);self.assertFalse(prepared['penalty_target'])

    def test_all_sources_and_tasks_are_covered_before_first_selection(self):
        records=[data.make_row(source(1,i),'train') for i in range(117)]
        records+=[data.make_row(source(18,i),'train') for i in range(5)]
        planned=data.schedule(records)
        self.assertEqual(len(planned),976)
        first=data.coverage(records,planned,122);self.assertTrue(first['complete']);self.assertEqual(first['covered_source_task_pairs'],488)
        self.assertFalse(data.coverage(records,planned,121)['complete'])
        self.assertEqual(first['normal_examples'],20)
        self.assertEqual(planned,data.schedule(list(reversed(records))))
        for slot in range(4):
            order=data.source_order(records,slot,0);positions=[i for i,r in enumerate(order) if not r['has_violation']]
            self.assertEqual(len(positions),5)
            gaps=[b-a for a,b in zip(positions,positions[1:]+[positions[0]+122])]
            self.assertLessEqual(max(gaps)-min(gaps),1)

    def test_duplicate_and_cross_split_sources_are_rejected(self):
        a=source(1);b=source(18,split='validation');groups=dict(train=[a],validation=[b],test=[],development=[])
        data.validate_splits(groups)
        groups['test']=[dict(b,split='test')]
        with self.assertRaises(ValueError):data.validate_splits(groups)

    def test_preparation_is_cpu_only_idempotent_and_rejects_stale_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);ground=root/'source';ground.mkdir();out=root/'v8'
            groups=dict(train=[source(c) for c in [1,8,18]],validation=[source(c,2,'validation') for c in [1,8,18]],
                test=[source(1,3,'test')],development=[source(18,3,'development')])
            for split,records in groups.items():
                for row in records:
                    video=root/(row['source_video_sha256']+'.mp4');video.write_bytes(row['source_video_sha256'].encode())
                    row['video']=str(video);row['source_video_sha256']=hashlib.sha256(video.read_bytes()).hexdigest()
                (ground/(split+'.jsonl')).write_bytes(data.jsonl(records))
            note=root/'original.txt';note.write_text('Original annotation input')
            (ground/'data_summary.json').write_text(json.dumps(dict(split_counts={k:len(v) for k,v in groups.items()},
                inputs_sha256={str(note):data.digest(note)})))
            release=root/'release.json';release.write_text('{"adapter_sha256":"adapter"}')
            histories=root/'histories.json';histories.write_text(json.dumps(rollout(groups['train'])))
            original={p:p.read_bytes() for p in ground.iterdir()}
            with patch.object(data,'RELEASE',release),patch.object(data,'FEATURES',root/'no-caches'):
                summary=data.prepare(ground,out,histories)
                self.assertFalse(summary['training_started']);self.assertFalse(summary['cache_validated'])
                self.assertEqual(summary['train_sources'],3);self.assertEqual(summary['generated_training_history_sources'],3)
                self.assertTrue(summary['first_selection_coverage']['complete'])
                self.assertEqual(data.prepare(ground,out,histories),summary)
                data.preflight(out,verify_videos=True)
                self.assertEqual({p:p.read_bytes() for p in ground.iterdir()},original)
                note.write_text('Changed original annotation')
                with self.assertRaises(ValueError):data.preflight(out)
                note.write_text('Original annotation input')
                p=out/'train.jsonl';p.write_text(p.read_text().replace('Swerving','Forged category'))
                with self.assertRaises(ValueError):data.preflight(out)

    def test_wrong_prefix_mapping_and_normal_label_conflicts_are_rejected(self):
        for row in [dict(source(1),class_id='SDP-02'),dict(source(18),has_violation=True)]:
            with self.assertRaises(ValueError):data.validate_splits(dict(train=[row],validation=[],test=[],development=[]))

    def test_only_real_training_rollouts_can_supply_context(self):
        row=source(1);raw=rollout([row]);histories=data.generated_histories(raw,[row],'adapter')
        history=histories[row['source_video_sha256']]
        self.assertEqual(len(history['messages']),4)
        self.assertNotIn('Model reply 2',str(history));self.assertNotIn('SECRET_',str(history))
        for key,value in [('split','validation'),('reference_answers_supplied',True),('adapter_sha256','wrong')]:
            changed=copy.deepcopy(raw);changed[key]=value
            with self.assertRaises(ValueError):data.generated_histories(changed,[row],'adapter')
        held=source(1,2,split='validation')
        with self.assertRaises(ValueError):data.generated_histories(rollout([held]),[row],'adapter')

    def test_evaluation_is_blank_and_does_not_inherit_training_history(self):
        row=data.make_row(source(8),'train',dict(messages=[dict(role='assistant',content='SECRET_HISTORY')]))
        payload=data.inference_input(row,0)
        self.assertNotIn('Phone distraction',str(payload));self.assertNotIn('SDP-08',str(payload));self.assertNotIn('SECRET',str(payload))
        self.assertTrue(all(m['content']=='' for m in payload['row']['messages'] if m['role']=='assistant'))
        with self.assertRaises(ValueError):data.make_row(source(8,split='validation'),'validation',dict(messages=[]))
        with self.assertRaises(ValueError):data.inference_input(row,1,[dict(role='user',content='Q'),dict(role='assistant',content='A')],history_source='reference')

    def test_generated_history_is_used_only_by_followup_training_task(self):
        records=[data.make_row(source(1),'train',dict(messages=[])),data.make_row(source(18),'train')]
        planned=data.schedule(records,epochs=1)
        for item in planned:
            if item['history_mode']=='generated':self.assertEqual(item['task'],1)

    def test_existing_prepared_files_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'target.json';data.save_once(p,b'first');data.save_once(p,b'first')
            with self.assertRaises(ValueError):data.save_once(p,b'second')
            self.assertEqual(p.read_bytes(),b'first')


if __name__=='__main__':unittest.main()
