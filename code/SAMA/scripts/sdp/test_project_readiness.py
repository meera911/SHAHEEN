"""Prevent context-free follow-ups from passing the next dataset contract."""
import unittest
from pathlib import Path
import tempfile
from audit_project_readiness import history_contract,write_review_seed


class HistoryContractTests(unittest.TestCase):
    def test_repeated_audit_preserves_manual_review(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'review.csv'
            self.assertTrue(write_review_seed(path,'pending'))
            path.write_text('manually reviewed')
            self.assertFalse(write_review_seed(path,'pending'))
            self.assertEqual(path.read_text(),'manually reviewed')

    def test_standalone_question_is_allowed(self):
        history_contract('Which traffic violation, if any, occurs?',[])

    def test_followup_without_history_is_rejected(self):
        for question in ['And the violation type?','What about the other car?','Why did it stop?']:
            with self.assertRaises(ValueError):history_contract(question,[])

    def test_complete_conversation_is_accepted(self):
        history_contract('And the violation type?',[
            dict(role='user',content='What happens?'),dict(role='assistant',content='A vehicle changes lanes.')])

    def test_empty_answer_or_unpaired_turn_is_rejected(self):
        for history in [[dict(role='user',content='What happens?')],
                [dict(role='user',content='What happens?'),dict(role='assistant',content='')],
                [dict(role='assistant',content='Answer'),dict(role='user',content='Question')]]:
            with self.assertRaises(ValueError):history_contract('And the type?',history)


if __name__=='__main__':unittest.main()
