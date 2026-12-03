import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shoulder_position import (
    position_evidence,
    position_prompt,
    position_answer_supported,
    position_question,
)

M = dict(
    source="calibrated_vehicle_tracks",
    kind="shoulder",
    actor=32,
    peer=31,
    initial_lead=-0.2,
    final_lead=1.556,
)


class EndpointTests(unittest.TestCase):
    def test_endpoint_role_and_relation(self):
        for q, ep, track, rel in [
            ("Which vehicle is ahead at the end?", "end", 32, "ahead"),
            ("At the beginning, which car was in front?", "start", 31, "ahead"),
            ("Who was behind at the start?", "start", 32, "behind"),
            ("Which of the two vehicles is trailing at the end?", "end", 31, "behind"),
            ("Who finishes ahead?", "end", 32, "ahead"),
            ("Which vehicle started in front?", "start", 31, "ahead"),
            ("أي مركبة كانت في المقدمة في نهاية المقطع؟", "end", 32, "ahead"),
            ("في البداية، من كان في الخلف؟", "start", 32, "behind"),
        ]:
            with self.subTest(q=q):
                e = position_evidence(q, M)
                self.assertEqual(position_question(q), dict(endpoint=ep, relation=rel))
                self.assertEqual(
                    (e["endpoint"], e["answer_track"], e["relation"]), (ep, track, rel)
                )
                self.assertTrue(position_prompt(q, e).endswith(q))
                self.assertIn(str(track), position_prompt(q, e, "ar"))

    def test_ungrounded_questions(self):
        for q in [
            "Who was ahead?",
            "Which white car was ahead at the end?",
            "What color was the car ahead at the end?",
            "Who was ahead at the start and at the end?",
            "Which was ahead at the end of the other video?",
            "Was the shoulder car ahead at the end?",
            "Which car is ahead or behind at the end?",
        ]:
            with self.subTest(q=q):
                self.assertIsNone(position_evidence(q, M))
        for change in [
            dict(kind="island"),
            dict(peer=32),
            dict(actor=False),
            dict(final_lead=float("nan")),
            dict(final_lead=0.01),
        ]:
            self.assertIsNone(
                position_evidence("Which car is ahead at the end?", dict(M, **change))
            )

    def test_check_subject_and_wording(self):
        e = position_evidence("Who was ahead at the end?", M)
        for s in [
            "The vehicle on the shoulder.",
            "Track 32.",
            "The shoulder vehicle (track 32) is ahead of track 31.",
            "At the end, the vehicle in front is track 32.",
            "المركبة على كتف الطريق (معرف التتبع ٣٢) هي المتقدمة.",
        ]:
            with self.subTest(s=s):
                self.assertTrue(position_answer_supported(s, e))
        for s in [
            "The white car.",
            "The car ahead of track 32.",
            "The one beside the shoulder vehicle.",
            "المركبة أمام مركبة كتف الطريق.",
            "The blue vehicle (track 32).",
            "The adjacent vehicle is ahead.",
            "The shoulder vehicle, track 31, is ahead.",
            "Track 31 is ahead of track 32.",
            "Track 32 is behind.",
            "At the beginning track 32 is ahead.",
            "Neither vehicle is ahead.",
            "Track 32 is ahead on the adjacent lane.",
            "The truck on the shoulder is ahead.",
            "The shoulder vehicle is ahead of track 32.",
            "السيارة البيضاء على كتف الطريق.",
        ]:
            with self.subTest(s=s):
                self.assertFalse(position_answer_supported(s, e))


if __name__ == "__main__":
    unittest.main()
