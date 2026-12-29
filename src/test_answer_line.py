import unittest

from eval_held_out_em import cut_and_normalize_strs2 as held_out
from eval_triviaqa_em_online import cut_and_normalize_strs2 as online
from eval_triviaqa_em_online_icl import cut_and_normalize_strs2 as in_context


class AnswerLineTest(unittest.TestCase):
    def test_final_answer_with_trailing_whitespace(self):
        for normalize in (held_out, online, in_context):
            for suffix in ("", "\n", "\r\n  \n"):
                with self.subTest(script=normalize.__module__, suffix=suffix):
                    self.assertEqual(normalize("Q: Capital of France?\nA: Paris" + suffix), "a: paris")
                    self.assertEqual(normalize("A: Paris\nQ: Other?" + suffix), "q: other?")
                    self.assertEqual(normalize(suffix), "")
