"""Offline tests (no API keys needed) – run with:  python -m unittest discover tests"""
import os
import sys
import unittest
from datetime import date
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("GROQ_API_KEY", "test-key")
os.environ.setdefault("NEWS_API_KEY", "test-key")

import langchain_config as lc  # noqa: E402
from langchain_core.language_models.fake_chat_models import FakeListChatModel  # noqa: E402
from langchain_core.output_parsers import StrOutputParser  # noqa: E402

SAMPLE = [
    {"title": "Chipmaker posts record revenue", "description": "AI demand lifts sales.",
     "source": {"name": "Reuters"}, "publishedAt": "2026-12-18T10:00:00Z",
     "url": "https://example.com/a"},
    {"title": None, "description": None, "source": None, "publishedAt": "", "url": ""},
]


class TestArticleProcessing(unittest.TestCase):
    def test_formats_articles(self):
        text = lc.summarize_articles(SAMPLE)
        self.assertIn("Article 1\nTitle: Chipmaker posts record revenue", text)
        self.assertIn("Source: Reuters", text)
        self.assertIn("URL: https://example.com/a", text)

    def test_missing_fields_use_fallbacks(self):
        text = lc.summarize_articles(SAMPLE)
        self.assertIn("Title: Unavailable", text)
        self.assertIn("Description unavailable", text)
        self.assertIn("Unknown source", text)

    def test_no_articles_gives_empty_string(self):
        self.assertEqual(lc.summarize_articles([]), "")

    def test_newsapi_parameters(self):
        with patch.object(lc, "_get_newsapi") as client:
            client.return_value.get_everything.return_value = {"articles": SAMPLE}
            arts = lc.get_news_articles("semiconductor industry", page_size=5,
                                        from_date=date(2026, 12, 1), domains="reuters.com")
            kwargs = client.return_value.get_everything.call_args.kwargs
        self.assertEqual(len(arts), 2)
        self.assertEqual(kwargs["q"], "semiconductor industry")
        self.assertEqual(kwargs["language"], "en")
        self.assertEqual(kwargs["page_size"], 5)
        self.assertEqual(kwargs["from_param"], "2026-12-01")
        self.assertEqual(kwargs["domains"], "reuters.com")


class TestChain(unittest.TestCase):
    def test_prompt_contains_query_and_articles(self):
        rendered = lc.prompt.format(query="EV market", summaries="Article 1 ...")
        self.assertIn("Research Query: EV market", rendered)
        self.assertIn("Do not invent facts", rendered)

    def test_chain_runs_end_to_end_with_fake_llm(self):
        fake = FakeListChatModel(responses=["1. Executive summary: test"])
        chain = lc.prompt | fake | StrOutputParser()
        out = chain.invoke({"query": "AI", "summaries": lc.summarize_articles(SAMPLE)})
        self.assertEqual(out, "1. Executive summary: test")

    def test_build_llm_chain_uses_selected_model(self):
        chain = lc.build_llm_chain("llama-3.1-8b-instant")
        self.assertEqual(chain.steps[1].model_name, "llama-3.1-8b-instant")


class TestStreamlitApp(unittest.TestCase):
    def setUp(self):
        from streamlit.testing.v1 import AppTest
        self.app_path = os.path.join(os.path.dirname(lc.__file__), "app.py")
        self.AppTest = AppTest

    def test_empty_query_shows_warning(self):
        at = self.AppTest.from_file(self.app_path).run()
        at.button[0].click().run()
        self.assertIn("Please enter a research query.", [w.value for w in at.warning])

    def test_full_flow_with_mocks(self):
        fake = FakeListChatModel(responses=["### Executive summary\nMocked summary"])
        with patch("langchain_config.missing_keys", return_value=[]), \
             patch("langchain_config.get_news_articles", return_value=SAMPLE), \
             patch("langchain_config.build_llm_chain",
                   return_value=lc.prompt | fake | StrOutputParser()):
            at = self.AppTest.from_file(self.app_path).run()
            at.text_input[0].input("Semiconductor industry").run()
            at.button[0].click().run()
        self.assertFalse(at.exception)
        self.assertTrue(any("Mocked summary" in m.value for m in at.markdown))

    def test_no_articles_message(self):
        with patch("langchain_config.missing_keys", return_value=[]), \
             patch("langchain_config.get_news_articles", return_value=[]):
            at = self.AppTest.from_file(self.app_path).run()
            at.text_input[0].input("xqzv unrelated nonsense").run()
            at.button[0].click().run()
        self.assertTrue(any("No relevant news articles found" in w.value for w in at.warning))


if __name__ == "__main__":
    unittest.main()
