"""Verify classification targets cannot leak through history and splits remain source-separated."""
import copy
import json
import re
import unittest
from types import SimpleNamespace

from finetune_8b_v2_pilot import OUT, build_item, schedule


class Tokenizer:
    def __init__(self):self.vocabulary={}
    def encode(self,text,**kwargs):
        tokens=re.findall(r'<IMG_CONTEXT>|[A-Za-z0-9]+|[^\s]',text)
        for token in tokens:self.vocabulary.setdefault(token,len(self.vocabulary)+1)
        return [self.vocabulary[token] for token in tokens]


class TrainingDataTests(unittest.TestCase):
    def test_classification_prefix_does_not_contain_reference_history_or_target(self):
        import torch
        model=SimpleNamespace(template={'INSTRUCTION':'USER:{input}\nASSISTANT:','SUFFIX':' END','SEP':'\n'},patch_token=256,bot_name='BOT')
        row=dict(id='x',class_id='SDP-01',messages=[dict(role='user',content='What happens?'),dict(role='assistant',content='SECRET_REFERENCE_ANSWER'),
            dict(role='user',content='Which vehicle?'),dict(role='assistant',content='SECRET_VEHICLE'),
            dict(role='user',content='Which violation occurs?'),dict(role='assistant',content='SECRET_LABEL')])
        second=copy.deepcopy(row);second['class_id']='SDP-02';second['messages'][1]['content']='A_DIFFERENT_REFERENCE'
        tokenizer=Tokenizer();visual=torch.zeros(1312,1)
        first=build_item(model,tokenizer,row,-1,visual,'SDP-01: swerving\nSDP-02: unsafe tires')
        other=build_item(model,tokenizer,second,-1,visual,'SDP-01: swerving\nSDP-02: unsafe tires')
        n=first['prefix_length']
        self.assertTrue(torch.equal(first['input_ids'][:n],other['input_ids'][:n]))
        self.assertFalse(torch.equal(first['labels'][n:],other['labels'][n:]))
        self.assertTrue((first['labels'][:n]==-100).all())

    def test_fresh_holdout_and_normal_validation_coverage(self):
        data={s:[json.loads(line) for line in (OUT/(s+'.jsonl')).read_text().splitlines()] for s in ['train','validation','test','development']}
        hashes={s:{r['source_video_sha256'] for r in rows} for s,rows in data.items()}
        for a in hashes:
            for b in hashes:
                if a!=b:self.assertFalse(hashes[a]&hashes[b])
        normal={r['class_id'] for r in data['validation'] if int(r['class_id'][-2:])>=18}
        self.assertEqual(normal,{'SDP-18','SDP-19'})
        planned=schedule(data['train'],24)
        self.assertEqual(len(planned),96)
        self.assertGreater(sum(t==-1 for _,t in planned),30)
        self.assertGreater(sum(int(r['class_id'][-2:])>=18 for r,_ in planned),15)


if __name__=='__main__':unittest.main()
