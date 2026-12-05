import unittest

from chunking import chunk_text


class ChunkTextTests(unittest.TestCase):
    def test_chunks_overlap_and_stop_at_end(self):
        self.assertEqual(chunk_text("abcdefghij", chunk_size=4, overlap=1), ["abcd", "defg", "ghij"])

    def test_whitespace_and_empty_text(self):
        self.assertEqual(chunk_text("  hello\n world  "), ["hello world"])
        self.assertEqual(chunk_text(" \n "), [])

    def test_invalid_overlap(self):
        with self.assertRaises(ValueError):
            chunk_text("text", chunk_size=4, overlap=4)


if __name__ == "__main__":
    unittest.main()