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

    def test_hybrid_search_finds_exact_terms(self):
        from src.vector_store import bm25_scores
        texts = ["the theory of the code", "battery type CR123A", "MasterCode: 4-10 digits"]
        scores = bm25_scores("What is the battery?", texts)
        self.assertGreater(scores[1], 0)
        self.assertEqual(scores[0], 0)  # "the" and "theory" earn nothing
        self.assertGreater(bm25_scores("How long is the Master Code?", texts)[2], 0)
        # The fake embeddings rank all chunks equally, so the keyword match must win.
        chunks = [{"text": t, "filename": "g.pdf", "page": n} for n, t in enumerate(texts, 1)]
        index = build_faiss_index(chunks, FakeEmbeddings())
        top = retrieve_chunks("battery type?", chunks, index, FakeEmbeddings(), top_k=1)
        self.assertEqual(top[0]["page"], 2)
        followup = retrieve_chunks("how many digits?", chunks, index, FakeEmbeddings(), top_k=1,
                                   context="battery type")
        self.assertEqual(len(followup), 1)

    def test_page_limit(self):
        writer = PdfWriter()
        for _ in range(3):
            writer.add_blank_page(width=100, height=100)
        data = BytesIO()
        writer.write(data)
        with self.assertRaisesRegex(ValueError, "3 pages; the limit is 2"):
            extract_pages_from_pdf(BytesIO(data.getvalue()), "big.pdf", max_pages=2)

    @patch("src.pdf_loader.ocr_page", return_value="scanned text")
    def test_ocr_for_pages_without_text(self, ocr):
        writer = PdfWriter()
        writer.add_blank_page(width=100, height=100)
        data = BytesIO()
        writer.write(data)
        pages = extract_pages_from_pdf(BytesIO(data.getvalue()), "scan.pdf")
        self.assertEqual(pages, [{"text": "scanned text", "filename": "scan.pdf", "page": 1}])

    @patch.dict("os.environ", {"GROQ_API_KEY": "test-key"})
    @patch("src.answer_generator.requests.post")
    def test_streaming_and_follow_up(self, post):
        lines = ['data: {"choices":[{"delta":{"role":"assistant"}}]}', "",
                 'data: {"choices":[{"delta":{"content":"Brush "}}]}',
                 'data: {"choices":[{"delta":{"content":"daily – [​S1]"}}]}', "data: [DONE]"]
        post.return_value = Mock(status_code=200, headers={},
                                 iter_lines=Mock(return_value=iter(l.encode() for l in lines)))
        seen = []
        passages = [{"source_id": "S1", "chunk": "Brush daily.", "filename": "g.pdf", "page": 2}]
        answer = generate_answer("And how often?", passages, on_token=seen.append,
                                 previous=("How do I brush?", "Gently. [S3 · p. 9]"))
        self.assertEqual(answer, "Brush daily – [S1 · p. 2]")  # UTF-8, hidden space removed
        self.assertEqual(seen, ["Brush ", "Brush daily – [​S1]"])
        sent = post.call_args.kwargs
        self.assertTrue(sent["json"]["stream"] and sent["stream"])
        prompt = sent["json"]["messages"][1]["content"]
        self.assertIn("EARLIER QUESTION (context only, not evidence): How do I brush?", prompt)
        self.assertNotIn("S3", prompt)  # old citations would point at the wrong passages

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
