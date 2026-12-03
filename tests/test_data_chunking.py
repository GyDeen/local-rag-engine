import tempfile
import unittest
from pathlib import Path

from rag_engine.engine.vector_store.data_chunking import (
    OVERSIZED_CHUNK_THRESHOLD,
    chunk_markdown_file,
)
from rag_engine.engine.vector_store.metadata_extraction import MetadataFieldRule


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
        chunk_size: int = 1000,
        overlap: int = 0,
        filename: str = "guide.md",
    ) -> tuple[list, str]:
        docs_root, source = self.make_file(text, filename=filename)
        chunks = chunk_markdown_file(
            source,
            docs_root,
            chunk_size=chunk_size,
            overlap=overlap,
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

        self.assertEqual([chunk.section for chunk in chunks], ["Guide > Parameters"])

    def test_hash_comments_inside_tilde_fences_are_not_headings(self):
        chunks, _ = self.chunk_text("""# Guide

## Parameters

~~~text
# This is a code comment
safe_velocity: 1960
~~~

The code belongs to Parameters.
""")

        self.assertEqual([chunk.section for chunk in chunks], ["Guide > Parameters"])

    def test_shorter_backtick_fence_does_not_close_a_longer_fence(self):
        chunks, _ = self.chunk_text(
            "# Guide\n\n## Parameters\n\n````text\nsafe\n```\nstill code\n````\n\nBody text.\n"
        )

        self.assertEqual([chunk.section for chunk in chunks], ["Guide > Parameters"])

    def test_backtick_fence_does_not_close_a_tilde_fence(self):
        chunks, _ = self.chunk_text(
            "# Guide\n\n## Parameters\n\n~~~text\nsafe\n```\nstill code\n~~~\n\nBody text.\n"
        )

        self.assertEqual([chunk.section for chunk in chunks], ["Guide > Parameters"])

    def test_oversized_protected_block_is_split_at_line_boundaries(self):
        code_lines = "\n".join(f"process_item({index}, 1960)" for index in range(140))
        text = (
            "# Guide\n\n**Syntax:**\n\n```text\n"
            f"{code_lines}\n```\n\nAfter the block.\n"
        )
        chunks, source = self.chunk_text(text, chunk_size=1000, overlap=100)

        self.assertGreater(len(chunks), 2)
        for chunk in chunks:
            size = chunk.end_offset - chunk.start_offset
            self.assertLessEqual(size, OVERSIZED_CHUNK_THRESHOLD)
            self.assertTrue(source[chunk.start_offset : chunk.end_offset].strip())
            if chunk.start_offset > 0:
                self.assertTrue(source[chunk.start_offset - 1].isspace())
            if chunk.end_offset < len(source):
                self.assertTrue(source[chunk.end_offset].isspace())

        all_text = "\n".join(
            source[chunk.start_offset : chunk.end_offset] for chunk in chunks
        )
        self.assertIn("process_item(0, 1960)", all_text)
        self.assertIn("process_item(139, 1960)", all_text)
        self.assertIn("After the block.", all_text)

    def test_single_line_larger_than_threshold_is_flagged_oversized(self):
        long_line = "x" * 3000
        chunks, text = self.chunk_text(
            f"# Guide\n\n```text\n{long_line}\n```\n\nEnd.\n"
        )

        oversized = [chunk for chunk in chunks if chunk.metadata.get("oversized")]
        self.assertEqual(len(oversized), 1)
        # The oversized piece is emitted with its fence and the surrounding
        # context, so the span is deliberately longer than the long line itself.
        span = text[oversized[0].start_offset : oversized[0].end_offset]
        self.assertIn(long_line, span)
        self.assertIn("```text", span)
        self.assertIn("End.", span)

    def test_token_budget_is_independent_of_character_length(self):
        long_word = "é" * 500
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
            self.assertLessEqual(len(chunk.text), 1000)
            self.assertLessEqual(len(chunk.text.split()) + 2, 5)
            self.assertEqual(
                chunk.text,
                source.read_bytes().decode("utf-8")[
                    chunk.start_offset : chunk.end_offset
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
            self.assertEqual(
                chunk.text, source_text[chunk.start_offset : chunk.end_offset]
            )
            self.assertGreater(chunk.end_offset, chunk.start_offset)
            self.assertGreater(chunk.end_offset, previous_end)
            previous_end = chunk.end_offset
            covered.update(range(chunk.start_offset, chunk.end_offset))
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
        metadata = chunks[0].metadata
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
        self.assertEqual(chunk.metadata, {"document_title": "A123456 Alarm"})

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
        self.assertEqual(chunks[0].metadata["document_title"], "Guide")


if __name__ == "__main__":
    unittest.main()
