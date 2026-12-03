import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shoulder_answer_check import measured_answer_supported

RULE=dict(id='SDP-05',name_en='Overtaking from the Hard Shoulder',name_ar='التجاوز من كتف الطريق',fine='1000',black_points='6')


class AnswerCheckTests(unittest.TestCase):
    def accepted(self,q,examples):
        for x in examples:
            with self.subTest(q=q,x=x):self.assertTrue(measured_answer_supported(x,q,RULE))
    def rejected(self,q,examples):
        for x in examples:
            with self.subTest(q=q,x=x):self.assertFalse(measured_answer_supported(x,q,RULE))

    def test_category(self):
        q='What is the violation type?'
        self.accepted(q,['It appears to be overtaking from the hard shoulder.','Possible SDP-05.','ربما تجاوز المركبة من كتف الطريق.','SDP‑۰۵'])
        self.rejected(q,['Speeding','Driving on the shoulder.','No violation occurred.','Speeding (SDP-05).','SDP-05 or SDP-11.',
                         'The vehicle did not overtake on the shoulder.','A shoulder pass. The fine is AED 500.'])

    def test_fee_points_and_conflicts(self):
        self.accepted('What is the fine?',['AED 1,000.','The fine is 1000.','1,000 AED and six black points.','1000'])
        self.accepted('How many black points?',['6','Six black points.','٦ نقاط سوداء'])
        self.accepted('ما هي الغرامة والنقاط؟',['الغرامة ١٬٠٠٠ درهم و٦ نقاط سوداء.','ألف درهم وست نقاط سوداء.','۱۰۰۰ درهم، ۶ نقاط.'])
        self.accepted('What type and fine?',['SDP-05 carries a fine of AED 1,000.'])
        self.rejected('What is the fine?',['AED 1,500','AED 1000 and 8 black points','AED 500 or AED 1,000','1000 USD','Six points.',
                                         'AED 1000.50','1000 AED or 2000','No fine applies.','A fine of two thousand dirhams.'])
        self.accepted('How much does it cost?',['AED1,000','1000AED'])
        self.rejected('What is the fine?',['AED -1000','The fine is not AED 1000.','1000%','1000 AED and twelve black points','AED 1000 plus impoundment','A fine of up to AED 1000','1000 AED, 6 black points and 12 penalty points'])
        self.rejected('What is the type?',['The driver did not use the shoulder to pass.','SDP-05 is incorrect.',
                                          'The driver passed on the shoulder and owes $500.'])
        self.rejected('What is the fine and how many black points?',['AED 1000','6 black points','AED 1000 and no black points.'])
        self.rejected('What is the violation type and the fine?',['AED 1000.'])
        self.assertFalse(measured_answer_supported('1000 AED','Fine?',dict(RULE,fine=None)))
        self.assertFalse(measured_answer_supported('SDP-05','Type?',dict(RULE,id='SDP-11')))


if __name__=='__main__':unittest.main()
