import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shoulder_context import measured_rule_prompt, measured_rule_question


class MeasuredRulePromptTests(unittest.TestCase):
    measured=dict(source='calibrated_vehicle_tracks',kind='shoulder',actor=32,peer=31,
                  initial_lead=.25,final_lead=1.556)
    rule=dict(id='SDP-05',name_en='Overtaking from the Hard Shoulder',name_ar='التجاوز من كتف الطريق',
              fine='1000',black_points='6')

    def test_qualifying_tracked_motion_and_question_are_both_required(self):
        for text in ['What is the violation type?', 'What is its fine?', 'ما نوع المخالفة؟']:
            self.assertTrue(measured_rule_question(self.measured,text))
        for changes in [dict(kind='island'),dict(peer=None),dict(final_lead=0),dict(final_lead=.1),
                        dict(initial_lead=None),dict(source='upload')]:
            self.assertFalse(measured_rule_question(dict(self.measured,**changes),'What is the violation type?'))
        for question in ['Who is ahead?', 'What is the fine for speeding?']:
            self.assertFalse(measured_rule_question(self.measured,question))

    def test_name_and_amounts_are_scoped_to_requested_catalog_facts(self):
        question='What is the violation type?'
        prompt=measured_rule_prompt(self.measured,self.rule,question,'en')
        self.assertIn(self.rule['name_en'],prompt)
        self.assertIn('1.56 vehicle heights ahead',prompt)
        self.assertTrue(prompt.endswith(question))
        self.assertNotIn('1000',prompt)
        prompt=measured_rule_prompt(self.measured,self.rule,'ما هي الغرامة؟','ar')
        self.assertIn(self.rule['name_ar'],prompt)
        self.assertIn('AED 1000',prompt)
