"""CPU-only checks for automatically scoping SAMA chat to measured shoulder motion."""
import json
import sqlite3
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from shoulder_context import measurement_prompt, observations, passing_sequence_for_question


def episode(actor=4,peer=9):
    return dict(actor=actor,peer=peer,first=6,last=24,evidence=18,initial_lead=-.42,final_lead=.37)


def geometry(*events,kind='shoulder'):
    passes=list(events) if kind=='shoulder' else []
    return dict(state='pass_candidate' if passes else 'insufficient_evidence',
                passes=passes,regions=[dict(kind=kind,name='Road edge',examples=list(events))])


class ShoulderRoutingTests(unittest.TestCase):
    def setUp(self):
        self.db=sqlite3.connect(':memory:')
        self.addCleanup(self.db.close)
        self.db.row_factory=sqlite3.Row
        self.db.execute('CREATE TABLE analyses(id TEXT PRIMARY KEY,origin TEXT)')
        self.db.execute("INSERT INTO analyses VALUES ('current','imported')")
        self.db.execute('CREATE TABLE messages(id INTEGER PRIMARY KEY,analysis_id TEXT,role TEXT,content TEXT,generation TEXT,answer_source TEXT)')
        self.db.execute('CREATE TABLE jobs(id TEXT,user_id INTEGER,analysis_id TEXT,kind TEXT,status TEXT,created_at INTEGER,result TEXT)')

    def add(self,key,findings,owner=1,analysis='current',status='completed',kind='shoulder'):
        self.db.execute('INSERT INTO jobs VALUES (?,?,?,?,?,?,?)',(key,owner,analysis,kind,status,
            self.db.execute('SELECT COUNT(*) FROM jobs').fetchone()[0],json.dumps(findings)))

    def select(self,text):
        return passing_sequence_for_question(self.db,'current',1,text)

    def test_type_and_fees_use_the_measured_sequence(self):
        self.add('measured',geometry(episode()))
        for text in ['What is the violation type?', 'What is the fine?', 'And the fine?',
                     'How many black points?', 'ما نوع المخالفة؟','ما هي الغرامة؟',
                     'What is the fine for overtaking on the hard shoulder?', 'What is the violation type or fine?',
                     'What traffic violation do you see?', 'What violation did the driver commit?']:
            with self.subTest(text=text):
                self.assertEqual(self.select(text),dict(job_id='measured',region=0,event=0))

    def test_unrelated_and_explicit_other_offenses_keep_their_scope(self):
        self.add('measured',geometry(episode()))
        for text in ['Describe the whole video.', 'What color is the bus?', 'What is the fine for speeding?',
                     'How much do I pay for running a red light?', 'Is the person on the shoulder waving?',
                     'ما هي غرامة تجاوز الإشارة الحمراء؟']:
            with self.subTest(text=text):self.assertIsNone(self.select(text))

    def exchange(self,user,assistant,generation=None,analysis='current'):
        self.db.execute("INSERT INTO messages(analysis_id,role,content) VALUES (?,'user',?)",(analysis,user))
        self.db.execute("INSERT INTO messages(analysis_id,role,content,answer_source,generation) VALUES (?,'assistant',?,'sama_model',?)",
                        (analysis,assistant,json.dumps(generation or {})))

    def test_generic_fee_retains_the_previous_topic(self):
        self.add('measured',geometry(episode()))
        self.exchange('What violation did you see?', 'The vehicle was speeding.')
        self.assertIsNone(self.select('And the fine?'))
        self.assertIsNotNone(self.select('What is the fine for overtaking on the hard shoulder?'))
        self.exchange('What was the fine for speeding?', '600 AED.',dict(catalog_prediction=dict(class_id='SDP-01')))
        self.assertIsNone(self.select('How many black points?'))
        self.exchange('What is the violation type?', 'The vehicle overtook traffic on the hard shoulder.')
        self.assertIsNotNone(self.select('How much is the fine?'))
        self.exchange('Was this a phone violation?', 'Yes.',analysis='different')
        self.assertIsNotNone(self.select('How much is the fine?'))

    def test_first_neutral_upload_description_does_not_own_the_next_fee_question(self):
        self.add('measured',geometry(episode()))
        self.db.execute("UPDATE analyses SET origin='upload'")
        self.exchange('Describe the traffic and how the vehicles move in this footage.',
                      'The footage shows a busy highway with multiple lanes of traffic.')
        self.assertIsNotNone(self.select('What is the fine?'))
        self.exchange('Describe the traffic in the video.', 'There is traffic moving in several lanes.')
        self.assertIsNone(self.select('What is the fine?'))

    def test_first_upload_prompt_about_another_offense_preserves_its_scope(self):
        self.add('measured',geometry(episode()))
        self.db.execute("UPDATE analyses SET origin='upload'")
        for prompt in ('Describe the speeding car in this footage.', 'What is the fine for speeding?'):
            with self.subTest(prompt=prompt):
                self.db.execute('DELETE FROM messages')
                self.exchange(prompt,'A white car moves beside the other vehicles.')
                self.assertIsNone(self.select('How much is the fine?'))

    def test_generic_fee_respects_previous_episode_id(self):
        self.add('measured',geometry(episode()))
        window=dict(source='shoulder_geometry',job_id='older',region=0,event=0)
        self.exchange('What type of violation?', 'A pass.',dict(visual_window=window))
        self.assertIsNone(self.select('And the fine?'))
        self.exchange('What type of violation?', 'A pass from the shoulder.',dict(visual_window=window))
        self.assertIsNone(self.select('And the fine?'))
        self.exchange('What type of violation?', 'A pass.',dict(visual_window=dict(window,job_id='measured')))
        self.assertIsNotNone(self.select('And the fine?'))
        self.exchange('What violation?', 'No shoulder pass is visible.',dict(visual_window=dict(window,job_id='measured')))
        self.assertIsNone(self.select('And the fine?'))

    def test_only_current_analysis_owner_and_completed_shoulder_jobs_can_supply_context(self):
        value=geometry(episode())
        self.add('right',value)
        self.add('other-owner',value,owner=2)
        self.add('other-video',value,analysis='other')
        self.add('not-completed',value,status='running')
        self.add('other-kind',value,kind='chat')
        self.assertEqual(self.select('What is the violation type?')['job_id'],'right')
        self.db.execute("DELETE FROM jobs WHERE id='right'")
        self.assertIsNone(self.select('What is the violation type?'))

    def test_latest_completed_job_with_two_actors_or_only_island_is_ambiguous(self):
        self.add('old',geometry(episode()))
        self.add('ambiguous',geometry(episode(4),episode(8)))
        self.assertIsNone(self.select('What is the fine?'))
        self.add('island',geometry(episode(4,None),kind='island'))
        self.assertIsNone(self.select('What is the violation type?'))

    def test_island_prompt_does_not_give_passing_motion_or_fine(self):
        m=observations(dict(actor=9,peak_overlap=.48974),dict(kind='island'),dict(side='right',direction='up'))
        self.assertEqual(m['peak_overlap'],.49)
        self.assertIsNone(m['peer'])
        prompt=measurement_prompt(m)
        self.assertIn('painted island',prompt)
        self.assertNotIn('vehicle heights',prompt)
        self.assertNotIn('AED',prompt)
        self.assertEqual(measurement_prompt(dict(m,source='user')), '')

    def test_nonfinite_offsets_do_not_enter_prompt(self):
        e=dict(episode(),initial_lead=float('nan'),final_lead=float('inf'))
        m=observations(e,dict(kind='shoulder'),dict(side='left',direction='up'))
        self.assertIsNone(m['initial_lead']);self.assertIsNone(m['final_lead'])
        text=measurement_prompt(m)
        self.assertNotIn('vehicle heights',text)
        self.assertNotIn('inf',text.lower())


class ShoulderChatEndpointTests(unittest.TestCase):
    def test_chat_enqueues_only_the_owned_measured_episode_and_correct_fee_intent(self):
        # Use the existing Flask test fixture. It sets an isolated temporary data directory
        # before importing the app, including when this test file runs on its own.
        import test_app
        fixture=test_app.APITests()
        self.assertEqual(test_app.DATA.resolve(),Path(test_app.WORKSPACE.name).resolve())
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        aid='AN-SHOULDER-CHAT-FIXTURE'
        def cleanup_analysis():
            with test_app.db() as db:
                db.execute('DELETE FROM messages WHERE analysis_id=?',(aid,))
                db.execute('DELETE FROM jobs WHERE analysis_id=?',(aid,))
                db.execute('DELETE FROM analyses WHERE id=?',(aid,))
        with test_app.db() as db:
            db.execute('''INSERT INTO analyses(id,user_id,filename,source_path,created_at,status,finding,record,origin)
                          SELECT ?,user_id,filename,source_path,created_at,'completed','unclassified',record,origin
                          FROM analyses WHERE id='AN-001-004' ''',(aid,))
            self.addCleanup(cleanup_analysis)
            payload=dict(calibration=dict(regions=[dict(side='left',direction='up')]))
            db.execute('INSERT INTO jobs(id,user_id,analysis_id,kind,status,stage,payload,result,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?)',
                       ('measured',1,aid,'shoulder','completed','Completed',json.dumps(payload),json.dumps(geometry(episode())),'2026','2026'))
        route='/api/analyses/'+aid+'/chat'
        with patch('app.enqueue',return_value='queued') as queue:
            for text,in_scope,is_fee in [('What is the violation type?',True,False),('What is the fine?',True,True),
                    ('Describe the whole scene.',False,False),('What is the fine for speeding?',False,True)]:
                with self.subTest(text=text):
                    reply=fixture.post(route,dict(question=text))
                    self.assertEqual(reply.status_code,202,reply.json)
                    payload=queue.call_args.args[-1]
                    self.assertEqual(payload['catalog_query'],is_fee)
                    self.assertEqual('visual_window' in payload,in_scope)
                    self.assertEqual('track_measurements' in payload,in_scope)
                    if in_scope:
                        self.assertEqual(payload['visual_window']['job_id'],'measured')
                        self.assertEqual(payload['visual_window']['first'],6)
                        self.assertEqual(payload['track_measurements']['actor'],4)
                        self.assertEqual(payload['track_measurements']['peer'],9)
                    if text=='What is the violation type?':
                        # Complete this simulated model turn before the follow-up asks for its fine.
                        answer='The vehicle overtook traffic on the hard shoulder.'
                        generation=dict(model_output=answer,visual_window=payload['visual_window'],
                                        track_measurements=payload['track_measurements'])
                        with test_app.db() as db:
                            db.execute("INSERT INTO messages(analysis_id,role,content,created_at,answer_source,generation) VALUES (?,'assistant',?,?,'sama_model',?)",
                                       (aid,answer,'2026',json.dumps(generation)))
