"""Smoke test using the real project's public synthetic fixture generator."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"/"rag_app"))
from portfolio_demo import create_documents

class SyntheticFixtureTests(unittest.TestCase):
    def test_create_seven_fictional_documents(self):
        with TemporaryDirectory() as folder:
            output=Path(folder)/"docs"
            result=create_documents(output)
            self.assertEqual(len(result), 7)
            self.assertEqual(len(list(output.glob("*.txt"))), 7)

if __name__=="__main__":
    unittest.main()
