import unittest

from rag import REFUSAL, Retriever, answer, load_chunks


class TestRag(unittest.TestCase):
    def setUp(self):
        self.retriever = Retriever(load_chunks())

    def test_twenty_plus_documents(self):
        self.assertGreaterEqual(len({c["doc"] for c in self.retriever.chunks}), 20)

    def test_chunk_size(self):
        self.assertTrue(all(len(c["text"].split()) <= 60 for c in load_chunks(60)))

    def test_retrieval(self):
        hits = self.retriever.search("password with echo turned off")
        self.assertEqual(hits[0]["doc"], "getpass")

    def test_refusal(self):
        text, _ = answer("What is the capital of Australia?", self.retriever)
        self.assertEqual(text, REFUSAL)


if __name__ == "__main__":
    unittest.main()
