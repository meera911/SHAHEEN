"""Check v4 coverage, evidence boundaries and transparent development metrics."""
import json
import unittest
from finetune_8b_v4 import OUT,SPLITS,schedule,coverage,metrics
from finetune_sama_8b import order_examples
from finetune_8b_v2_pilot import build_item
from types import SimpleNamespace


class V4Tests(unittest.TestCase):
    def fixtures(self):
        rows=[dict(id=str(i),class_id=f'SDP-{[1,3,4,5,6,7,9,10,11,12,13,14,15,16,17,18,19,20][i%18]:02d}') for i in range(89)]
        natural=[rows[0],rows[1],rows[-1],rows[15],rows[16],rows[17]]
        return rows,natural

    def test_all_category_sources_are_exposed_before_first_selection(self):
        rows,natural=self.fixtures();planned=schedule(rows,natural,96)
        ordered=order_examples(planned,False)
        self.assertEqual(coverage(ordered,32)['direct_classification_sources'],89)
        self.assertEqual(len(planned),384)
        self.assertEqual(planned,schedule(rows,natural,96))
        self.assertEqual({row['id'] for row,turn in ordered[:128] if turn==-1},{row['id'] for row in rows})

    def test_default_legacy_shuffle_is_retained_and_can_be_disabled(self):
        examples=list(range(40));self.assertEqual(order_examples(examples,False),examples)
        self.assertNotEqual(order_examples(examples),examples)
        self.assertEqual(set(order_examples(examples)),set(examples))
        self.assertEqual(examples,list(range(40)))

    def test_full_metrics_keep_excluded_causes_visible(self):
        rows=[dict(reference=f'SDP-{i:02d}',predicted=f'SDP-{i:02d}') for i in [1,2,3,4,5,6,7,8,9,10,11,14,17,18,19]]
        for row in rows:
            if row['reference'] in {'SDP-02','SDP-08'}:row['predicted']='SDP-01'
        result=metrics(rows)
        self.assertEqual((result['correct'],result['videos']),(13,15))
        self.assertEqual((result['visible_category_correct'],result['visible_category_videos']),(13,13))
        self.assertEqual(result['normal_false_positives'],0)

    def test_natural_prompt_has_no_prior_reference_answer_or_current_target(self):
        import torch
        class Tokenizer:
            def __init__(self):self.prefixes=[]
            def encode(self,text,**kwargs):
                if '<IMG_CONTEXT>' in text:self.prefixes.append(text);return list(range(1600))
                return [1,2]
        metadata=SimpleNamespace(patch_token=256,bot_name='BOT',template={'INSTRUCTION':'USER: {input}\nASSISTANT: ',
            'SUFFIX':'END','SEP':'\n'})
        row=dict(class_id='SDP-01',messages=[dict(role='user',content='What happens?'),
            dict(role='assistant',content='EARLIER_REFERENCE_SENTINEL'),dict(role='user',content='Which actor?'),
            dict(role='assistant',content='CURRENT_TARGET_SENTINEL')])
        tokens=Tokenizer();build_item(metadata,tokens,row,1,torch.zeros(1312,8),'menu',history_override=[])
        self.assertNotIn('EARLIER_REFERENCE_SENTINEL',tokens.prefixes[-1])
        self.assertNotIn('CURRENT_TARGET_SENTINEL',tokens.prefixes[-1])
        control=Tokenizer();build_item(metadata,control,row,1,torch.zeros(1312,8),'menu')
        self.assertIn('EARLIER_REFERENCE_SENTINEL',control.prefixes[-1])

    def test_prepared_data_has_no_hidden_cause_or_test_supervision(self):
        design=json.loads((OUT/'data_summary.json').read_text())
        rows=[json.loads(line) for line in (OUT/'train.jsonl').read_text().splitlines()]
        self.assertFalse(design['old_14_video_test_used']);self.assertFalse(design['reference_history_used'])
        self.assertEqual(design['human_verified_scene_annotations'],0)
        self.assertFalse(design['automatic_event_timing_trained'])
        self.assertFalse(any(row['class_id'] in {'SDP-02','SDP-08'} for row in rows))
        self.assertTrue(all(row['messages'][7]['content']=='' for row in rows))
        test_hashes={json.loads(line)['source_video_sha256'] for line in (SPLITS/'test.jsonl').read_text().splitlines()}
        self.assertFalse(test_hashes&{row['source_video_sha256'] for row in rows})
        disputed={row['video_id']:row for row in rows if row['video_id'] in ['19. 1','14. 8']}
        self.assertTrue(all(not row['category_training_eligible'] for row in disputed.values()))


if __name__=='__main__':unittest.main()
