import unittest
from engine import ResearchAgent, Source, parse_sources, DEMO_SOURCES

class ResearchTests(unittest.TestCase):
    def setUp(self):
        self.agent=ResearchAgent()
    def test_quotes_are_exact(self):
        result=self.agent.search("chronological validation forecasting",DEMO_SOURCES)
        self.assertGreater(len(result["evidence"]),0)
        for passage in result["evidence"]:
            self.assertIn(passage["quote"],DEMO_SOURCES[passage["source_id"]-1].text)
    def test_no_evidence(self):
        result=self.agent.search("zebra spaghetti banana",DEMO_SOURCES)
        self.assertEqual(result["status"],"insufficient_evidence")
        self.assertFalse(result["evidence"])
    def test_parser(self):
        result=parse_sources("## One\nA sentence about science.\n## Two\nA sentence about AI.")
        self.assertEqual(len(result),2)
        self.assertEqual(result[1].title,"Two")
    def test_invalid_format(self):
        with self.assertRaises(ValueError):
            parse_sources("Missing heading")
    def test_ranking(self):
        sources=[Source("Unrelated","Photosynthesis converts sunlight to chemical energy."),Source("Relevant","Time series forecasting uses lagged observations.")]
        result=self.agent.search("time series forecasting",sources)
        self.assertEqual(result["evidence"][0]["source_title"],"Relevant")

if __name__=="__main__":
    unittest.main()
