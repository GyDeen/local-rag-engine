import tempfile
import unittest
from pathlib import Path

from rag_index.chunking import chunk_markdown_file
from rag_index.metadata_extraction import MetadataFieldRule


class MarkdownChunkingTests(unittest.TestCase):
    def make_file(self, text: str, *, filename: str = "guide.md"):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        docs_root = Path(temp_dir.name)
        source = docs_root / filename
        source.write_text(text, encoding="utf-8")
        return docs_root, source

    def chunk_text(
        self,
        text: str,
        *,
        filename: str = "guide.md",
    ) -> tuple[list, str]:
        docs_root, source = self.make_file(text, filename=filename)
        chunks = chunk_markdown_file(
            source,
            docs_root,
            token_counter=lambda value: len(value.split()),
        )
        return chunks, source.read_bytes().decode("utf-8")

    def test_hash_comments_inside_fenced_code_are_not_headings(self):
        chunks, _ = self.chunk_text("""# Guide

## Parameters

```text
# This is a code comment
safe_velocity: 1960
# This is another code comment
```

The comments belong to the Parameters section.
""")

        self.assertEqual(
            [chunk.provenance.section for chunk in chunks],
            ["Guide", "Guide > Parameters"],
        )

    def test_hash_comments_inside_tilde_fences_are_not_headings(self):
        chunks, _ = self.chunk_text("""# Guide

## Parameters

~~~text
# This is a code comment
safe_velocity: 1960
~~~

The code belongs to Parameters.
""")

        self.assertEqual(
            [chunk.provenance.section for chunk in chunks],
            ["Guide", "Guide > Parameters"],
        )

    def test_shorter_backtick_fence_does_not_close_a_longer_fence(self):
        chunks, _ = self.chunk_text(
            "# Guide\n\n## Parameters\n\n````text\nsafe\n```\nstill code\n````\n\nBody text.\n"
        )

        self.assertEqual(
            [chunk.provenance.section for chunk in chunks],
            ["Guide", "Guide > Parameters"],
        )

    def test_backtick_fence_does_not_close_a_tilde_fence(self):
        chunks, _ = self.chunk_text(
            "# Guide\n\n## Parameters\n\n~~~text\nsafe\n```\nstill code\n~~~\n\nBody text.\n"
        )

        self.assertEqual(
            [chunk.provenance.section for chunk in chunks],
            ["Guide", "Guide > Parameters"],
        )

    def test_short_sibling_sections_remain_separate(self):
        chunks, _ = self.chunk_text(
            "# Guide\n\n## Setup\nConnect.\n\n## Recovery\nReset."
        )
        self.assertEqual(
            [chunk.provenance.section for chunk in chunks],
            ["Guide", "Guide > Setup", "Guide > Recovery"],
        )
        self.assertEqual(
            [chunk.text for chunk in chunks],
            ["# Guide", "## Setup\nConnect.", "## Recovery\nReset."],
        )

    def test_manual_labels_follow_structure_and_token_budget(self):
        intro = "**See Also:** Recovery\nPrep.\n\n**Syntax:**"
        code = "```\nrun service\n```"
        warning = "> [!WARNING]\n> Power off."
        docs_root, source = self.make_file(f"{intro}\n{code}\n\n{warning}")
        chunks = chunk_markdown_file(
            source, docs_root, max_chunk_tokens=len(intro), token_counter=len
        )
        self.assertEqual([chunk.text for chunk in chunks], [intro, code, warning])

    def test_token_budget_is_independent_of_character_length(self):
        long_word = "é" * 3000
        text = f"# Guide\n\n{long_word}\n\nalpha beta gamma delta epsilon zeta\n"
        docs_root, source = self.make_file(text)
        chunks = chunk_markdown_file(
            source,
            docs_root,
            max_chunk_tokens=5,
            token_counter=lambda value: len(value.split()) + 2,
        )
        self.assertTrue(any(long_word in chunk.text for chunk in chunks))
        for chunk in chunks:
            self.assertNotIn("oversized", chunk.attributes)
            self.assertEqual(chunk.token_count, len(chunk.text.split()) + 2)
            self.assertLessEqual(chunk.token_count, 5)
            self.assertEqual(
                chunk.text,
                source.read_bytes().decode("utf-8")[
                    chunk.provenance.start_offset : chunk.provenance.end_offset
                ],
            )

    def test_fitting_code_block_stays_whole_without_blank_lines(self):
        block = "```python\r\nx = 1\r\ny = 2\r\n```"
        text = (
            "# Guide\r\n\r\nIntroduction to this particular example.\r\n"
            f"{block}\r\nAfter the code sample."
        )
        docs_root, source = self.make_file(text)
        chunks = chunk_markdown_file(
            source,
            docs_root,
            max_chunk_tokens=55,
            token_counter=lambda value: len(value) + 2,
        )
        self.assertEqual(sum(block in chunk.text for chunk in chunks), 1)

    def test_huge_protected_blocks_split_under_token_ceiling_and_cover_unicode(self):
        text = (
            "# Guide\r\n\r\n"
            "| key | value |\r\n| --- | --- |\r\n"
            + "| 設定 | "
            + "長" * 250
            + " |\r\n"
            + "> [!NOTE]\r\n> "
            + ("café data " * 80)
            + "\r\n"
            + "```text\r\n"
            + "界" * 300
            + "\r\n```\r\n"
        )
        docs_root, source = self.make_file(text)

        def count(value):
            return len(value) + 2

        chunks = chunk_markdown_file(
            source,
            docs_root,
            max_chunk_tokens=42,
            token_counter=count,
            overlap_tokens=8,
        )
        source_text = source.read_bytes().decode("utf-8")
        covered = set()
        previous_end = -1
        for chunk in chunks:
            self.assertLessEqual(count(chunk.text), 42)
            self.assertTrue(
                chunk.text.endswith(
                    source_text[
                        chunk.provenance.start_offset : chunk.provenance.end_offset
                    ]
                )
            )
            self.assertGreater(
                chunk.provenance.end_offset, chunk.provenance.start_offset
            )
            self.assertGreater(chunk.provenance.end_offset, previous_end)
            previous_end = chunk.provenance.end_offset
            covered.update(
                range(chunk.provenance.start_offset, chunk.provenance.end_offset)
            )
        for index, char in enumerate(source_text):
            if not char.isspace():
                self.assertIn(index, covered)

    def test_custom_metadata_and_explicit_rules_survive_generic_extraction(self):
        text = "# Guide\n\nPriority: 3\nEnabled: true\nSee Also: A-2\n\nBody.\n"
        docs_root, source = self.make_file(text)
        chunks = chunk_markdown_file(
            source,
            docs_root,
            max_chunk_tokens=50,
            token_counter=lambda value: len(value.split()) + 2,
            metadata_fields={
                "priority": MetadataFieldRule(labels=["Priority"], type="integer"),
                "enabled": MetadataFieldRule(labels=["Enabled"], type="boolean"),
            },
            document_metadata={
                "priority": 0,
                "enabled": False,
                "see_also": "caller value",
                "warnings": False,
                "alarm_codes": 0,
                "oversized": "caller value",
            },
        )
        metadata = chunks[0].attributes
        self.assertEqual(metadata["priority"], 0)
        self.assertIs(metadata["enabled"], False)
        self.assertEqual(metadata["see_also"], "caller value")
        self.assertIs(metadata["warnings"], False)
        self.assertEqual(metadata["alarm_codes"], 0)
        self.assertEqual(metadata["oversized"], "caller value")
        self.assertNotIn("related_commands", metadata)

    def test_alarm_and_see_also_text_does_not_generate_metadata(self):
        docs_root, source = self.make_file(
            "# A123456 Alarm\n\n**See Also:** Recovery\n\n> [!WARNING]\n> Stop."
        )
        [chunk] = chunk_markdown_file(
            source, docs_root, max_chunk_tokens=200, token_counter=len
        )
        self.assertEqual(chunk.attributes, {})
        self.assertEqual(chunk.provenance.document_title, "A123456 Alarm")

    def test_fitting_table_and_callout_stay_whole(self):
        text = (
            "# Guide\n\nBefore.\n"
            "| key | value |\n| --- | --- |\n| mode | safe |\n"
            "> [!NOTE]\n> Keep power off.\n"
            "After."
        )
        docs_root, source = self.make_file(text)
        max_tokens = 17

        def count(value):
            return len(value.split()) + 2

        chunks = chunk_markdown_file(
            source,
            docs_root,
            max_chunk_tokens=max_tokens,
            token_counter=count,
        )
        for block in (
            "| key | value |\n| --- | --- |\n| mode | safe |",
            "> [!NOTE]\n> Keep power off.",
        ):
            self.assertLessEqual(count(block), max_tokens)
            self.assertEqual(sum(block in chunk.text for chunk in chunks), 1)

    def test_split_rows_keep_labels_offsets_and_escaped_pipes(self):
        header = r"Part \| code | Limit"
        rows = [f"X{i} | {i} rpm" for i in range(8)]
        text = "\r\n".join(["# Specs", header, ":--- | ---:", *rows, "", "End."])
        docs, source = self.make_file(text)
        chunks = chunk_markdown_file(
            source, docs, max_chunk_tokens=58, token_counter=len
        )
        table_chunks = [c for c in chunks if any(row in c.text for row in rows)]
        self.assertGreater(len(table_chunks), 1)
        for chunk in table_chunks:
            rendered = chunk.text
            self.assertIn(r"Part \| code", rendered)
            self.assertIn("Limit", rendered)
            self.assertEqual(chunk.token_count, len(rendered))
            self.assertLessEqual(chunk.token_count, 58)
            self.assertTrue(
                chunk.text.endswith(
                    text[chunk.provenance.start_offset : chunk.provenance.end_offset]
                )
            )
        self.assertEqual(
            [row for c in table_chunks for row in rows if row in c.text], rows
        )
        self.assertEqual(chunks[-1].text, "End.")

    def test_oversized_cell_keeps_column_on_every_fragment(self):
        text = "| ID | Description |\n| --- | --- |\n| X | " + "語" * 90 + " |"
        docs, source = self.make_file(text)
        chunks = chunk_markdown_file(
            source, docs, max_chunk_tokens=38, token_counter=len, overlap_tokens=3
        )
        fragments = [c for c in chunks if "語" in c.text]
        self.assertGreater(len(fragments), 1)
        for chunk in fragments:
            self.assertTrue(chunk.text.startswith("Description: "))
            self.assertTrue(
                chunk.text.endswith(
                    text[chunk.provenance.start_offset : chunk.provenance.end_offset]
                )
            )
            self.assertEqual(chunk.token_count, len(chunk.text))
            self.assertLessEqual(chunk.token_count, 38)

    def test_pipe_text_inside_code_and_headerless_rows_do_not_invent_labels(self):
        table = "| key | value |\n| --- | --- |\n" + "| abc | def |\n" * 12
        headerless = "| x | y |\n" * 12
        for text in ("~~~~markdown\n" + table + "~~~~", headerless):
            docs, source = self.make_file(text)
            chunks = chunk_markdown_file(
                source, docs, max_chunk_tokens=40, token_counter=len
            )
            self.assertGreater(len(chunks), 1)
            self.assertTrue(
                all(
                    c.text == text[c.provenance.start_offset : c.provenance.end_offset]
                    for c in chunks
                )
            )

    def test_nonmonotonic_counts_at_preferred_boundary(self):
        text = "Done. abcdefghijk"
        docs_root, source = self.make_file(text)

        def count(value):
            return 11 if value == "Done." else len(value) + 2

        chunks = chunk_markdown_file(
            source,
            docs_root,
            max_chunk_tokens=10,
            token_counter=count,
        )
        self.assertEqual(chunks[0].text, "Done. ab")
        self.assertEqual("".join(chunk.text for chunk in chunks), text)
        self.assertTrue(all(count(chunk.text) <= 10 for chunk in chunks))

    def test_h1_inside_code_does_not_become_document_title(self):
        text = "```markdown\n# Example code\n```\n\nBody.\n"
        chunks, _ = self.chunk_text(text)
        self.assertEqual(chunks[0].provenance.document_title, "Guide")


if __name__ == "__main__":
    unittest.main()
