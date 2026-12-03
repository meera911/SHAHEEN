"""Ensure referential SAMA questions inherit only the previous exchange's owned evidence."""
import json
import unittest
from unittest.mock import patch


class VisualFollowupTests(unittest.TestCase):
    def setUp(self):
        import test_app
        self.db = test_app.db
        self.fixture = test_app.APITests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.aid = 'AN-FOLLOWUP-FIXTURE'
        with self.db() as db:
            db.execute('''INSERT INTO analyses(id,user_id,filename,source_path,created_at,status,finding,record,origin)
                SELECT ?,user_id,filename,source_path,created_at,'completed','unclassified',record,origin
                FROM analyses WHERE id='AN-001-004' ''', (self.aid,))
        self.addCleanup(self.cleanup_analysis)
        self.event = dict(actor=4, peer=9, first=6, last=24, evidence=18, initial_lead=-.42, final_lead=.37)
        self.window = dict(source='shoulder_geometry', job_id='anchor', region=0, event=0, first=6, last=24, key_frame=18)
        self.add_job('anchor', [self.event], '2026-01')
        mock = patch('app.enqueue', return_value='local-fixture')
        self.queue = mock.start()
        self.addCleanup(mock.stop)

    def cleanup_analysis(self):
        with self.db() as db:
            for table in ['messages', 'jobs', 'analyses']:
                field = 'id' if table == 'analyses' else 'analysis_id'
                db.execute(f'DELETE FROM {table} WHERE {field}=?', (self.aid,))

    def add_job(self, key, events, date):
        result = dict(passes=events, regions=[dict(kind='shoulder', examples=events)])
        payload = dict(calibration=dict(regions=[dict(side='left', direction='up')]))
        with self.db() as db:
            db.execute('''INSERT OR REPLACE INTO jobs(id,user_id,analysis_id,kind,status,stage,payload,result,created_at,updated_at)
                VALUES (?,1,?,'shoulder','completed','Completed',?,?,?,?)''',
                (key, self.aid, json.dumps(payload), json.dumps(result), date, date))

    def previous(self, answer='The vehicle passed on the hard shoulder.', measured=True, window=None,
                 question='What violation occurred?', source='sama_model', **overrides):
        generation = dict(engine='SAMA', model_output=answer, visual_window=window or self.window)
        if measured:
            generation['track_measurements'] = dict(source='calibrated_vehicle_tracks', actor=999)
        generation.update(overrides)
        with self.db() as db:
            db.execute("INSERT INTO messages(analysis_id,role,content,created_at) VALUES (?,'user',?,'2026')", (self.aid, question))
            db.execute("INSERT INTO messages(analysis_id,role,content,created_at,answer_source,generation) VALUES (?,'assistant',?,'2026',?,?)",
                       (self.aid, answer, source, json.dumps(generation)))

    def ask(self, question, **kwargs):
        reply = self.fixture.post('/api/analyses/'+self.aid+'/chat', dict(question=question, **kwargs))
        self.assertEqual(reply.status_code, 202, reply.json)
        return self.queue.call_args.args[-1]

    def test_reference_preserves_exact_older_window_and_reloads_measurements(self):
        self.add_job('newer', [dict(self.event, actor=20, peer=30, first=36, evidence=48, last=54)], '2026-02')
        for question in ['Which vehicle is ahead at the end?', 'Where does it pass the other car?', 'أي مركبة في المقدمة عند نهاية المقطع؟']:
            with self.subTest(question=question):
                self.previous()
                payload = self.ask(question)
                self.assertEqual(payload['visual_window'], self.window)
                self.assertEqual(payload['track_measurements']['actor'], 4)
                self.assertEqual(payload['track_measurements']['peer'], 9)
                self.assertFalse(payload['catalog_query'])

    def test_visual_only_context_measurement_opt_out_and_explicit_selection(self):
        selector = dict(job_id='anchor', region=0, event=0)
        selected = self.ask('What happened here?', shoulder_sequence=selector)
        self.assertTrue(selected['visual_window']['explicit_selection'])
        self.assertNotIn('track_measurements', selected)
        self.previous(window=selected['visual_window'], measured=False)
        followup = self.ask('Which vehicle was ahead?')
        self.assertEqual(followup['visual_window'], selected['visual_window'])
        self.assertNotIn('track_measurements', followup)
        self.previous()
        followup = self.ask('Which vehicle was ahead?', use_track_measurements=False)
        self.assertEqual(followup['visual_window'], self.window)
        self.assertNotIn('track_measurements', followup)
        self.previous('The white SUV.', question='Which vehicle is ahead?', measured=False)
        self.assertEqual(self.ask('Where does it pass the other car?')['visual_window'], self.window)

    def test_referent_clears_on_topic_change_negative_lookup_or_stale_evidence(self):
        for earlier in [dict(answer='No shoulder pass is visible.'), dict(answer='The car was speeding on the shoulder.'),
                        dict(question='Was the driver speeding?'),
                        dict(answer='The footage is unclear.'), dict(source='supplied_reference'),
                        dict(engine='lookup'), dict(window=dict(self.window, key_frame=17)),
                        dict(catalog_prediction=dict(class_id='SDP-01'))]:
            with self.subTest(earlier=earlier):
                self.previous(**earlier)
                self.assertNotIn('visual_window', self.ask('Where does it pass the other car?'))
        for question in ['Which vehicle is ahead in the other event?', 'Where does it pass a red light?',
                         'Which vehicle passes next?', 'Which vehicle is ahead in the other clip?', 'Describe the whole video.']:
            with self.subTest(question=question):
                self.previous()
                self.assertNotIn('visual_window', self.ask(question))

    def test_short_penalty_answer_keeps_matching_measured_category_and_vehicle_pair(self):
        measured = dict(source='calibrated_vehicle_tracks', kind='shoulder', actor=4, peer=9)
        category = dict(source='calibrated_vehicle_tracks', class_id='SDP-05')
        for peer, predicted_source, keep in [(9,'calibrated_vehicle_tracks',True), (8,'calibrated_vehicle_tracks',False),
                                              (9,'video_classifier',False)]:
            with self.subTest(peer=peer, predicted_source=predicted_source):
                self.previous('AED 1,000.', question='And the fine?', source='sama_model_catalog',
                              catalog_prediction=dict(category, source=predicted_source),
                              track_measurements=dict(measured, peer=peer))
                payload = self.ask('Which vehicle is ahead at the end?')
                self.assertEqual(payload.get('visual_window'), self.window if keep else None)

    def test_consecutive_role_answers_use_the_authenticated_episode(self):
        from shoulder_position import position_evidence
        measured=dict(source='calibrated_vehicle_tracks',kind='shoulder',actor=4,peer=9,
                      initial_lead=-.42,final_lead=.37)
        question='Which vehicle is ahead at the end?'
        evidence=position_evidence(question,measured)
        self.assertEqual(evidence['answer_track'],4)
        self.previous('The shoulder vehicle.',question=question,track_measurements=measured,
                      position_evidence=evidence)
        next_question='Which vehicle was ahead at the start?'
        second=self.ask(next_question)
        self.assertEqual(second['visual_window'],self.window)
        self.assertEqual(second['track_measurements']['peer'],9)
        next_evidence=position_evidence(next_question,second['track_measurements'])
        self.assertEqual(next_evidence['answer_track'],9)
        self.previous('Track 9.',question=next_question,track_measurements=second['track_measurements'],
                      position_evidence=next_evidence)
        third=self.ask('Where does it pass the other car?',use_track_measurements=False)
        self.assertEqual(third['visual_window'],self.window)
        self.assertNotIn('track_measurements',third)
        self.previous('Track 9.',question=next_question,track_measurements=second['track_measurements'],
                      position_evidence=next_evidence)
        self.assertEqual(self.ask('أي مركبة كانت في الخلف عند النهاية؟')['visual_window'],self.window)

    def test_position_conflicts_malformed_metadata_and_old_unverified_color(self):
        from shoulder_position import position_evidence
        q='Which vehicle is ahead at the end?'
        m=dict(source='calibrated_vehicle_tracks',kind='shoulder',actor=4,peer=9,
               initial_lead=-.42,final_lead=.37)
        p=position_evidence(q,m)
        for fields in [dict(position_evidence=42),dict(position_evidence=dict(p,source='lookup')),
                       dict(position_evidence=dict(p,endpoint='start')),dict(position_evidence=dict(p,answer_track=9)),
                       dict(position_evidence=dict(p,answer_track=True)),dict(position_evidence=dict(p,answer_track=4.0)),
                       dict(position_evidence=dict(p,role='wrong')),dict(position_evidence=dict(p,relation='wrong')),
                       dict(position_evidence=dict(p,other_track=44)),dict(position_evidence=dict(p,signed_lead=-.37)),
                       dict(position_evidence=p,track_measurements=None),dict(position_evidence=p,track_measurements=dict(m,actor=7)),
                       dict(position_evidence=p,track_measurements=dict(m,final_lead=-.37)),
                       dict(position_evidence=p,answer='The adjacent vehicle.'),dict(position_evidence=p,answer='I cannot tell.'),
                       dict(answer='The white car.')]:
            with self.subTest(fields=fields):
                kwargs=dict(question=q,track_measurements=m,answer='The shoulder vehicle.')
                kwargs.update(fields)
                self.previous(**kwargs)
                self.assertNotIn('visual_window',self.ask('Who was ahead at the start?'))

    def test_overlapping_other_peer_needs_explicit_anchor(self):
        self.add_job('anchor', [self.event, dict(self.event,peer=12)], '2026-01')
        self.previous()
        self.assertNotIn('visual_window', self.ask('Which vehicle is ahead?'))
        selected = dict(self.window, explicit_selection=True, event=1)
        self.previous(window=selected)
        payload = self.ask('Which vehicle is ahead?')
        self.assertEqual(payload['visual_window'], selected)
        self.assertEqual(payload['track_measurements']['peer'], 12)

    def test_anchor_must_be_owned_completed_and_for_this_analysis(self):
        for field, value in [('analysis_id', 'AN-001-004'), ('status', 'failed'), ('kind', 'chat')]:
            with self.subTest(field=field):
                self.add_job('anchor', [self.event], '2026-01')
                with self.db() as db:
                    db.execute(f'UPDATE jobs SET {field}=? WHERE id=?', (value, 'anchor'))
                self.previous()
                self.assertNotIn('visual_window', self.ask('Which vehicle is ahead?'))
        self.add_job('anchor', [self.event], '2026-01')
        from shoulder_followup import previous_visual_sequence
        self.previous()
        with self.db() as db:
            self.assertIsNone(previous_visual_sequence(db, self.aid, 999))
        with self.db() as db:
            record = json.loads(db.execute('SELECT record FROM analyses WHERE id=?', (self.aid,)).fetchone()['record'])
        if record.get('tracks'):
            self.assertNotIn('visual_window', self.ask('Which vehicle is ahead?', object_id=record['tracks'][0]))
