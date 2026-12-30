import shutil
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from tagger import (
    ignore_firmware_release_docs,
    strip_firmware_release_readme_sections,
)


class TestFirmwareReleaseDocExclusions(unittest.TestCase):
    def test_selected_firmware_copy_excludes_protocol_and_workflow_docs(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "QATCH_Q-1_FW_py_v2.7b18"
            docs = source / "docs"
            workflows = docs / "workflows"
            workflows.mkdir(parents=True)

            (docs / "Serial Communication Protocol.md").write_text("protocol")
            readme_content = (
                "# QATCH\n\n"
                "## Project Settings\n\nKeep this.\n\n"
                "## Serial Protocol Reference\n\n"
                "[Protocol](Serial%20Communication%20Protocol.md)\n\n"
                "## Additional Supporting documentation\n\n"
                "![Quad](workflows/quad-measurement-messaging-workflow.png)\n\n"
                "## License and Citations\n\nKeep this too.\n"
            )
            (docs / "README.md").write_text(readme_content)
            (workflows / "quad-measurement-messaging-workflow.png").write_bytes(
                b"quad"
            )
            (workflows / "multiplex-flux-messaging-workflow.png").write_bytes(
                b"flux"
            )

            destination = root / "tag" / source.name
            shutil.copytree(source, destination, ignore=ignore_firmware_release_docs)

            copied_docs = destination / "docs"
            strip_firmware_release_readme_sections(copied_docs)
            self.assertFalse(
                (copied_docs / "Serial Communication Protocol.md").exists()
            )
            self.assertFalse((copied_docs / "workflows").exists())
            packaged_readme = (copied_docs / "README.md").read_text()
            self.assertIn("Project Settings", packaged_readme)
            self.assertIn("License and Citations", packaged_readme)
            self.assertNotIn("Serial Protocol Reference", packaged_readme)
            self.assertNotIn("Additional Supporting documentation", packaged_readme)
            self.assertEqual((docs / "README.md").read_text(), readme_content)
            self.assertTrue((docs / "Serial Communication Protocol.md").exists())
            self.assertTrue(
                (workflows / "quad-measurement-messaging-workflow.png").exists()
            )
            self.assertTrue(
                (workflows / "multiplex-flux-messaging-workflow.png").exists()
            )

            archive = shutil.make_archive(str(root / "package"), "zip", destination)
            with ZipFile(archive) as package:
                entries = package.namelist()
            self.assertFalse(
                any(
                    entry.endswith(
                        (
                            "Serial Communication Protocol.md",
                            "quad-measurement-messaging-workflow.png",
                            "multiplex-flux-messaging-workflow.png",
                        )
                    )
                    or "/workflows/" in entry
                    for entry in entries
                )
            )

    def test_flat_firmware_copy_excludes_root_level_docs(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "QATCH_Q-1_FW_py_v2.7b18"
            source.mkdir()
            excluded_files = (
                "Serial Communication Protocol.md",
                "quad-measurement-messaging-workflow.png",
                "multiplex-flux-messaging-workflow.png",
            )
            for name in excluded_files:
                (source / name).write_bytes(b"release-only")
            readme_content = (
                "# QATCH\n\n"
                "## Project Settings\n\nKeep this.\n\n"
                "## Serial Protocol Reference\n\n"
                "[Protocol](Serial%20Communication%20Protocol.md)\n\n"
                "## Additional Supporting documentation\n\n"
                "![Quad](quad-measurement-messaging-workflow.png)\n\n"
                "## License and Citations\n\nKeep this too.\n"
            )
            (source / "README.md").write_text(readme_content)

            destination = root / "tag" / source.name
            shutil.copytree(source, destination, ignore=ignore_firmware_release_docs)
            strip_firmware_release_readme_sections(destination)

            self.assertTrue((destination / "README.md").exists())
            self.assertEqual((source / "README.md").read_text(), readme_content)
            packaged_readme = (destination / "README.md").read_text()
            self.assertIn("Project Settings", packaged_readme)
            self.assertIn("License and Citations", packaged_readme)
            self.assertNotIn("Serial Protocol Reference", packaged_readme)
            self.assertNotIn("Additional Supporting documentation", packaged_readme)
            self.assertFalse(
                any((destination / name).exists() for name in excluded_files)
            )

            archive = shutil.make_archive(
                str(root / "flat-package"), "zip", destination
            )
            with ZipFile(archive) as package:
                entries = package.namelist()
            self.assertFalse(any(entry.endswith(excluded_files) for entry in entries))

    def test_non_firmware_docs_are_not_filtered(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            docs = Path(temp_dir) / "docs"
            names = {"Serial Communication Protocol.md", "workflows"}

            self.assertEqual(ignore_firmware_release_docs(str(docs), names), set())


if __name__ == "__main__":
    unittest.main()
