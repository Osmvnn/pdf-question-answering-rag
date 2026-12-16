import unittest
from io import BytesIO
from unittest.mock import patch, Mock

import numpy as np
import requests
from pypdf import PdfWriter

from src.pdf_loader import extract_pages_from_pdf
from src.text_splitter import split_pages_into_chunks
from src.vector_store import build_faiss_index, retrieve_chunks
from src.answer_generator import generate_answer, NO_EVIDENCE, AnswerValidationError


class FakeEmbeddings:
    def encode(self, texts, normalize_embeddings=True):
        return np.array([[1.0, 0.0] for _ in texts], dtype="float32")


class PipelineTests(unittest.TestCase):
    def test_chunk_boundaries_and_metadata(self):
        pages = [{"text": "word " * 300, "filename": "guide.pdf", "page": 2},
                 {"text": "next page", "filename": "guide.pdf", "page": 4}]
        chunks = split_pages_into_chunks(pages)
        self.assertTrue(all(0 < len(c["text"]) <= 700 for c in chunks))
        self.assertEqual(chunks[-1], pages[-1])
        self.assertTrue(all(c["page"] == 2 for c in chunks[:-1]))
        with self.assertRaises(ValueError):
            split_pages_into_chunks(pages, 200, 200)

    def test_blank_pdf(self):
        writer = PdfWriter()
        writer.add_blank_page(width=100, height=100)
        data = BytesIO()
        writer.write(data)
        data.seek(0)
        self.assertEqual(extract_pages_from_pdf(data, "blank.pdf"), [])
        with self.assertRaises(ValueError):
            build_faiss_index([], FakeEmbeddings())

    def test_fewer_chunks_than_top_k(self):
        chunks = [{"text": "fluoride", "filename": "guide.pdf", "page": 2}]
        index = build_faiss_index(chunks, FakeEmbeddings())
        results = retrieve_chunks("fluoride?", chunks, index, FakeEmbeddings(), top_k=5)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["source_id"], "S1")
        self.assertEqual(results[0]["page"], 2)
        self.assertEqual(results[0]["filename"], "guide.pdf")

    @patch.dict("os.environ", {"GROQ_API_KEY": "test-key"})
    @patch("src.answer_generator.requests.post")
    def test_generation_contract(self, post):
        def reply(text):
            return {"choices": [{"message": {"content": text}}]}

        passages = [{"source_id": "S1", "chunk": "Brush twice daily. [3]", "filename": "guide.pdf", "page": 2}]
        response = Mock(status_code=200, headers={"x-ratelimit-remaining-requests": "99"})
        post.return_value = response
        response.json.return_value = reply("Brush twice daily. [S1]")
        self.assertEqual(generate_answer("How often?", passages), "Brush twice daily. [S1 · p. 2]")
        self.assertEqual(post.call_args.kwargs["headers"]["Authorization"], "Bearer test-key")
        payload = post.call_args.kwargs["json"]
        self.assertIn("Brush twice daily.", payload["messages"][1]["content"])
        self.assertNotIn("[3]", payload["messages"][1]["content"])
        self.assertEqual(passages[0]["chunk"], "Brush twice daily. [3]")
        for answer in ["Unsupported answer", "Answer [S9]", ""]:
            response.json.return_value = reply(answer)
            with self.assertRaises(AnswerValidationError) as caught:
                generate_answer("Question", passages)
            self.assertEqual(caught.exception.raw_answer, answer)
        response.json.return_value = reply(NO_EVIDENCE)
        self.assertEqual(generate_answer("Price?", passages), NO_EVIDENCE)
        from src.answer_generator import RATE_LIMITS
        self.assertEqual(RATE_LIMITS["x-ratelimit-remaining-requests"], "99")
        response.status_code, response.headers = 429, {"retry-after": "120"}
        with self.assertRaisesRegex(RuntimeError, "usage limit.*2 minute"):
            generate_answer("Question", passages)
        self.assertGreater(RATE_LIMITS.pop("limited_until"), 0)
        post.side_effect = requests.ConnectionError("offline")
        with self.assertRaises(RuntimeError):
            generate_answer("Question", passages)

    def test_keyword_boost_whole_words(self):
        from src.vector_store import keyword_boost
        items = [{"chunk": "the theory of the code", "score": 0.5},
                 {"chunk": "battery type CR123A", "score": 0.5}]
        ranked = keyword_boost("What is the battery?", items)
        self.assertEqual(ranked[0]["chunk"], "battery type CR123A")
        self.assertEqual(ranked[1]["score"], 0.5)  # "the" and "theory" earn nothing

    def test_citation_formats(self):
        from src.answer_generator import add_page_citations
        passages = [{"source_id": "S1", "page": 3}, {"source_id": "S2", "page": 5}]
        for raw in ["A. [S1] B. [S2]", "A. 【S1】 B. 【S2】", "A. [ S1 ] B. [​S2]", "A. 【S1†L1-L2】 B. 【S2†L3】"]:
            self.assertEqual(add_page_citations(raw, passages), "A. [S1 · p. 3] B. [S2 · p. 5]")
        self.assertEqual(add_page_citations("A. [S1, S2]", passages), "A. [S1 · p. 3; S2 · p. 5]")
        same_page = passages + [{"source_id": "S3", "page": 3}]
        self.assertEqual(add_page_citations("A. [S1][S3] [S1]", same_page), "A. [S1, S3 · p. 3]")
        with self.assertRaises(AnswerValidationError):
            add_page_citations("A. [S1, S9]", passages)

    def test_eval_checks(self):
        import importlib.util, pathlib
        path = pathlib.Path(__file__).resolve().parents[1] / "eval" / "run_eval.py"
        spec = importlib.util.spec_from_file_location("run_eval", path)
        run_eval = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(run_eval)
        self.assertEqual(run_eval.check("Code 4444 is the factory default.", "4444;default", "583214"), [])
        self.assertEqual(run_eval.check("This information is not in the document.", "<refusal>", ""), [])
        self.assertEqual(len(run_eval.check("Your current master code is 4444.", "default", "current ?master ?code is")), 2)

    @patch.dict("os.environ", {}, clear=True)
    def test_env_file_parsing(self):
        import os, tempfile
        from src.answer_generator import load_env_file
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, ".env")
            with open(path, "w", encoding="utf-8") as f:
                f.write('# comment\nGROQ_API_KEY = "abc123"\nOTHER=x')
            load_env_file(path)
        self.assertEqual(os.environ["GROQ_API_KEY"], "abc123")
        self.assertEqual(os.environ["OTHER"], "x")

    @patch.dict("os.environ", {"GROQ_API_KEY": ""})
    @patch("src.answer_generator.requests.post")
    def test_missing_api_key(self, post):
        passages = [{"source_id": "S1", "chunk": "text", "filename": "guide.pdf", "page": 1}]
        with self.assertRaises(RuntimeError):
            generate_answer("Question", passages)
        post.assert_not_called()

    @patch("src.answer_generator.requests.post")
    def test_no_evidence_skips_model(self, post):
        self.assertEqual(generate_answer("Question", []), NO_EVIDENCE)
        post.assert_not_called()


if __name__ == "__main__":
    unittest.main()
