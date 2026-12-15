#!/usr/bin/env python3
"""Bounded decoding and restart checkpoints for large derived artifacts."""
import json
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from motoko_core.json_projection import JSONProjection, ProjectionError


class ProjectionTests(unittest.TestCase):
    def test_large_index_is_projected_without_retaining_prior_files(self):
        source = {"id": "synthetic", "files": [
            {"path": f"file-{n}.org", "chunks": [{"chunk": i, "text": "雪 \"quoted\" \\ Ω"} for i in range(5)]}
            for n in range(2000)], "summary": "fixture"}
        text = json.dumps(source, ensure_ascii=False)
        patterns = [("files", "*", "chunks", "*"), ("files", "*")]
        parser = JSONProjection(patterns)
        rows, max_state = [], 0
        for start in range(0, len(text), 113):
            rows.extend(parser.feed(text[start:start + 113], max_records=7))
            state = parser.checkpoint()
            max_state = max(max_state, len(json.dumps(state)))
            parser = JSONProjection(patterns, state)
        while not parser.state["done"]:
            rows.extend(parser.feed(final=True, max_records=7))
        self.assertEqual(len(rows), 12001)
        self.assertEqual(rows[0]["value"], source["files"][0]["chunks"][0])
        self.assertEqual(rows[-1], {"path": [], "value": {"id": "synthetic", "files": [], "summary": "fixture"}})
        self.assertLess(max_state, 3000)

    def test_every_character_boundary_and_number_resume(self):
        text = '{"rows":[123456,1.25e-10,true,false,null,"a\\u2603b"],"last":-99}'
        parser = JSONProjection([("rows", "*")])
        rows = []
        for char in text:
            rows.extend(parser.feed(char))
            parser = JSONProjection([("rows", "*")], parser.checkpoint())
        rows.extend(parser.feed(final=True))
        self.assertEqual([r["value"] for r in rows[:-1]], json.loads(text)["rows"])
        self.assertEqual(rows[-1]["value"]["last"], -99)

    def test_invalid_input_is_never_relabelled_as_a_valid_projection(self):
        for text in ('{"x":1,"x":2}', '{"a":1,}', '[1,]', '1 2', '{"x":NaN}',
                     '{"x":1e999}', '{"x":01}', '{"x" 1}', '["unterminated]', '[[[[',
                     '{"x":"\\ud800"}'):
            with self.subTest(text=text), self.assertRaises(ProjectionError):
                JSONProjection([]).feed(text, final=True)

    def test_streamed_string_checkpoints_preserve_escapes_and_validate_syntax(self):
        source = {"rows": [{"content": 'Snow 雪 🌨 \\ \" \t\n', "role": "user"}, {"content": "", "role": "assistant"}]}
        for ensure_ascii in (True, False):
            fragments, rows = [], []
            def sink(path, value, start, closed):
                if start:
                    fragments.append("")
                fragments[-1] += value
            parser = JSONProjection([("rows", "*")], string_paths=[("rows", "*", "content")], string_sink=sink)
            for char in json.dumps(source, ensure_ascii=ensure_ascii):
                rows.extend(parser.feed(char))
                parser = JSONProjection([("rows", "*")], parser.checkpoint(),
                    string_paths=[("rows", "*", "content")], string_sink=sink)
            rows.extend(parser.feed(final=True))
            self.assertEqual(fragments, [row["content"] for row in source["rows"]])
            self.assertEqual(rows[0]["value"]["content"], {"_projected_string": True})
        for content in ('"\\ud800"', '"\\udc00"', '"\\q"', '"unterminated', '"\ud800"'):
            with self.subTest(content=repr(content)), self.assertRaises(ProjectionError):
                JSONProjection([], string_paths=[("content",)], string_sink=lambda *args: None).feed(
                    '{"content":' + content + '}', final=True)

    def test_record_budget_and_cancellation_checkpoint(self):
        parser = JSONProjection([("*",)])
        text = json.dumps(list(range(500)))
        rows = parser.feed(text, max_records=3)
        self.assertEqual([r["value"] for r in rows], [0, 1, 2])
        parser = JSONProjection([("*",)], parser.checkpoint())
        self.assertEqual([r["value"] for r in parser.feed(max_records=2)], [3, 4])
        def stop():
            raise InterruptedError("cancelled")
        with self.assertRaises(InterruptedError):
            parser.feed(check=stop)


if __name__ == "__main__":
    unittest.main()
