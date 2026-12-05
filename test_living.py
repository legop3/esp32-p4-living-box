import tempfile
import unittest
from pathlib import Path
from feedback import Preferences
from corpus import build_corpus

class Test(unittest.TestCase):
    def test_feedback(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"p.json"
            p=Preferences(path)
            p.update("I like funny stories.",1)
            self.assertGreater(p.score("I like funny stories."),0)
            self.assertEqual(p.score("I like funny stories."),Preferences(path).score("I like funny stories."))
            for _ in range(10):
                p.update("I like funny stories.",-1)
            self.assertLess(p.score("I like funny stories."),0)
    def test_corpus(self):
        a,b=build_corpus()
        self.assertGreater(len(a),2000)
        self.assertTrue(b)
        self.assertFalse(set(str(x) for x in a)&set(str(x) for x in b))
if __name__=="__main__":
    unittest.main()
