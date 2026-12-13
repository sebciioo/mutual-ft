"""Testy sędziego-reguły i metryk (bez GPU):  python -m unittest discover -s tests -v"""
import unittest

from src.judge import judge_rule
from src.metrics import distinct_n, extract_answer, gsm8k_clean_solution, gsm8k_gold, is_correct


class TestExtract(unittest.TestCase):
    def test_formats(self):
        self.assertEqual(extract_answer("so 3+4=7\n#### 7"), "7")
        self.assertEqual(extract_answer("The answer is: $1,250.00."), "1250")
        self.assertEqual(extract_answer("thus \\boxed{42}"), "42")
        self.assertEqual(extract_answer("she has 5 apples, then 12"), "12")
        self.assertEqual(extract_answer("#### -3.50"), "-3.5")
        self.assertIsNone(extract_answer("no numbers here"))
        self.assertIsNone(extract_answer(""))

    def test_hash_beats_last_number(self):
        self.assertEqual(extract_answer("#### 18\nCheck: 2 times 9"), "18")

    def test_gold(self):
        ans = "Natalia sold 48/2 = <<48/2=24>>24 clips.\n#### 72"
        self.assertEqual(gsm8k_gold(ans), "72")
        self.assertNotIn("<<", gsm8k_clean_solution(ans))
        self.assertTrue(gsm8k_clean_solution(ans).endswith("#### 72"))
        self.assertTrue(is_correct("72.0", "72"))
        self.assertFalse(is_correct(None, "72"))

    def test_distinct(self):
        self.assertEqual(distinct_n(["a b c", "a b c"], 1), 0.5)
        self.assertEqual(distinct_n([], 2), 0.0)


def _cfg(variant, limit=100):
    return {"seed": 0, "models": {"A": {}, "B": {}}, "loop": {"variant": variant},
            "judge": {"min_words": 1, "max_length_ratio": 3.0, "dedupe": True,
                      "max_pairs_per_prompt": limit}}


RECS = [
    {"id": "1", "prompt": "p1", "gold": "7", "gold_solution": "3+4=7\n#### 7",
     "responses": {"A": ["3 plus 4 #### 7", "x #### 8"], "B": ["3 plus 4 #### 9", "y #### 8"]}},
    {"id": "2", "prompt": "p2", "gold": "5", "gold_solution": "#### 5",
     "responses": {"A": ["it is #### 4", "it is #### 5"], "B": ["it is #### 5", "it is #### 5"]}},
]


class TestJudge(unittest.TestCase):
    def test_categories_cross_variant1(self):
        pairs, s = judge_rule(RECS, _cfg("1"))
        # porównania krzyżowe k x k = 2 x 2 na prompt
        self.assertEqual(s["n_comparisons"], 8)
        self.assertEqual(s["categories"], {"A_only": 2, "B_only": 2, "both_correct": 2, "both_wrong": 2})
        # p1: A0 x {B0, B1} = 2 pary; p2: {B0, B1} x A0, ale B0 == B1 -> dedupe -> 1
        self.assertEqual(s["n_pairs"], {"A": 3, "B": 3})
        self.assertEqual(s["filtered"]["duplicate"], 1)  # wariant 1: liczone raz
        self.assertEqual(pairs["A"], pairs["B"])
        p = pairs["A"][0]
        self.assertEqual(p["chosen"][0]["content"], "3 plus 4 #### 7")
        self.assertEqual(p["prompt"][0]["role"], "user")

    def test_cross_pairs_not_only_same_index(self):
        # przykład z recenzji: A=[dobra, zła], B=[dobra, zła] -> parowanie po indeksie daje 0 par,
        # krzyżowe daje A0 x B1 oraz B0 x A1
        recs = [{"id": "x", "prompt": "p", "gold": "1", "gold_solution": "#### 1",
                 "responses": {"A": ["a good #### 1", "a bad #### 2"], "B": ["b good #### 1", "b bad #### 3"]}}]
        pairs, s = judge_rule(recs, _cfg("1"))
        self.assertEqual(s["n_pairs"]["A"], 2)
        got = {(p["chosen"][0]["content"], p["rejected"][0]["content"]) for p in pairs["A"]}
        self.assertEqual(got, {("a good #### 1", "b bad #### 3"), ("b good #### 1", "a bad #### 2")})

    def test_variant2(self):
        pairs, s = judge_rule(RECS, _cfg("2"))
        self.assertEqual(s["n_pairs"], {"A": 1, "B": 2})
        self.assertTrue(all(p["chosen"][0]["content"] == "it is #### 5" for p in pairs["A"]))   # od B
        self.assertTrue(all(p["chosen"][0]["content"] == "3 plus 4 #### 7" for p in pairs["B"]))  # od A

    def test_prompt_limit(self):
        recs = [{"id": "x", "prompt": "p", "gold": "1", "gold_solution": "#### 1",
                 "responses": {"A": [f"good {i} #### 1" for i in range(4)],
                               "B": [f"bad {i} #### 2" for i in range(4)]}}]
        pairs, s = judge_rule(recs, _cfg("1", limit=3))
        self.assertEqual(s["candidates_after_filters"]["A"], 16)
        self.assertEqual(s["n_pairs"], {"A": 3, "B": 3})
        self.assertEqual(s["dropped_by_prompt_limit"]["A"], 13)
        self.assertEqual(pairs["A"], pairs["B"])  # wariant 1: ta sama próbka dla obu
        again, _ = judge_rule(recs, _cfg("1", limit=3))
        self.assertEqual(pairs, again)            # deterministyczne (ziarno)

    def test_spin(self):
        pairs, s = judge_rule(RECS, _cfg("spin"))
        self.assertEqual(s["n_pairs"], {"A": 4, "B": 3})  # B: 2 identyczne odpowiedzi -> dedupe
        golds = {"3+4=7\n#### 7", "#### 5"}
        self.assertTrue(all(p["chosen"][0]["content"] in golds for p in pairs["A"]))

    def test_length_filter(self):
        cfg = _cfg("1")
        cfg["judge"]["max_length_ratio"] = 1.5
        recs = [{"id": "1", "prompt": "p", "gold": "1", "gold_solution": "#### 1",
                 "responses": {"A": ["a b c d e f #### 1"], "B": ["#### 2"]}}]
        pairs, s = judge_rule(recs, cfg)
        self.assertEqual(s["n_pairs"]["A"], 0)
        self.assertEqual(s["filtered"]["length_ratio"], 1)


if __name__ == "__main__":
    unittest.main()
