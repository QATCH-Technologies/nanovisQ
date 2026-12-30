import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from openpyxl import Workbook, load_workbook

from move_docs import move_docs
from tools.export_release_docs import create_single_sheet_workbook, export_sheet
from tools.fetch_formulation_csv import latest_csv_info, stage_latest_csv
from tools.prepare_release import prepare_release
from tools.verify_release_timestamp import release_asset_date
from QATCH.core.constants import Constants


class PrepareReleaseTests(unittest.TestCase):
    def test_updates_version_fields_and_prepares_firmware_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            constants = root / "QATCH" / "core" / "constants.py"
            firmware = root / "QATCH_Q-1_FW_py_dev" / "src" / "main.cpp"
            constants.parent.mkdir(parents=True)
            firmware.parent.mkdir(parents=True)
            constants.write_bytes(
                b'class Constants:\r\n'
                b'    app_version = "v2.7r15"\r\n'
                b'    app_date = "2026-12-15"\r\n'
                b'    best_fw_version = app_version  # keep comment\r\n'
            )
            firmware.write_bytes(
                b'#define CODE_VERSION "v2.7r15"\r\n'
                b'#define RELEASE_DATE "2026-12-15"\r\n'
            )
            (firmware.parent / "firmware-source.cpp").write_text("source")

            prepare_release(root, "v2.7r16", "v2.7r14", "2026-12-17")

            constants_text = constants.read_bytes()
            firmware_text = firmware.read_bytes()
            self.assertIn(b'app_version = "v2.7r16"', constants_text)
            self.assertIn(b'app_date = "2026-12-17"', constants_text)
            self.assertIn(
                b'best_fw_version = "v2.7r14"  # keep comment', constants_text
            )
            self.assertIn(b'#define CODE_VERSION "v2.7r14"', firmware_text)
            self.assertIn(b'#define RELEASE_DATE "2026-12-17"', firmware_text)
            self.assertTrue(
                (root / "QATCH_Q-1_FW_py_v2.7r14" / "src" / "firmware-source.cpp").is_file()
            )

    def test_rejects_invalid_version_before_modifying_sources(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(ValueError):
                prepare_release(root, "not-a-version", "v2.7r15", "2026-12-17")


class WorkbookExportTests(unittest.TestCase):
    def test_creates_workbook_containing_only_requested_sheet(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "release.xlsx"
            output = root / "SW Changes.xlsx"
            workbook = Workbook()
            workbook.active.title = "SW Changes"
            workbook.create_sheet("FW Changes")
            workbook.create_sheet("Release Notes")
            workbook.save(source)

            create_single_sheet_workbook(source, "FW Changes", output)

            exported = load_workbook(output, read_only=True)
            try:
                self.assertEqual(exported.sheetnames, ["FW Changes"])
            finally:
                exported.close()

    def test_exports_sheet_to_the_filename_expected_by_move_docs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "release.xlsx"
            output = root / "pdfs"
            workbook = Workbook()
            workbook.active.title = "SW Changes"
            workbook.save(source)

            def fake_soffice(command, **_kwargs):
                output_dir = Path(command[command.index("--outdir") + 1])
                input_workbook = Path(command[-1])
                (output_dir / f"{input_workbook.stem}.pdf").write_bytes(b"pdf")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with patch("tools.export_release_docs.subprocess.run", side_effect=fake_soffice):
                export_sheet(source, "SW Changes", output, "soffice")

            self.assertEqual(
                (output / "QATCH Release Notes - SW Changes.pdf").read_bytes(),
                b"pdf",
            )


class FormulationCsvTests(unittest.TestCase):
    def test_selects_latest_valid_dated_csv_in_zip(self):
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as archive_file:
            archive_file.writestr("latest/formulation_data_12012025.csv", "old")
            archive_file.writestr("latest/formulation_data_03042026.csv", "new")
            archive_file.writestr("latest/readme.txt", "ignore")
        data.seek(0)

        with zipfile.ZipFile(data) as archive_file:
            info, filename = latest_csv_info(archive_file)

        self.assertEqual(filename, "formulation_data_03042026.csv")
        self.assertEqual(info.filename, "latest/formulation_data_03042026.csv")

    def test_selects_latest_two_digit_year_when_multiple_csvs_are_present(self):
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as archive_file:
            archive_file.writestr("latest/formulation_data_120125.csv", "old")
            archive_file.writestr("latest/formulation_data_030426.csv", "new")
        data.seek(0)

        with zipfile.ZipFile(data) as archive_file:
            info, filename = latest_csv_info(archive_file)

        self.assertEqual(filename, "formulation_data_030426.csv")
        self.assertEqual(info.filename, "latest/formulation_data_030426.csv")

    def test_accepts_single_csv_without_a_date_in_its_filename(self):
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as archive_file:
            archive_file.writestr("latest/Latest Formulation.csv", "latest")
        data.seek(0)

        with zipfile.ZipFile(data) as archive_file:
            info, filename = latest_csv_info(archive_file)

        self.assertEqual(filename, "Latest Formulation.csv")
        self.assertEqual(info.filename, "latest/Latest Formulation.csv")

    def test_rejects_duplicate_latest_dates(self):
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as archive_file:
            archive_file.writestr("a/formulation_data_03042026.csv", "one")
            archive_file.writestr("b/formulation_data_03042026.csv", "two")
        data.seek(0)

        with zipfile.ZipFile(data) as archive_file:
            with self.assertRaises(ValueError):
                latest_csv_info(archive_file)

    def test_stages_newest_csv_and_preserves_other_destination_files(self):
        archive_data = io.BytesIO()
        with zipfile.ZipFile(archive_data, "w") as archive_file:
            archive_file.writestr(
                "latest/formulation_data_12012025.csv", "old data"
            )
            archive_file.writestr(
                "latest/formulation_data_03042026.csv", "latest data"
            )
        archive_bytes = archive_data.getvalue()

        class FakeResponse(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                self.close()

        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary)
            stale = destination / "formulation_data_01012025.csv"
            stale.write_text("stale")
            other = destination / "keep.txt"
            other.write_text("keep")
            with patch(
                "tools.fetch_formulation_csv.urllib.request.urlopen",
                return_value=FakeResponse(archive_bytes),
            ) as request:
                staged = stage_latest_csv(
                    "https://www.dropbox.com/scl/fo/example?rlkey=test&dl=0",
                    destination,
                )

            self.assertEqual(staged.name, "formulation_data_03042026.csv")
            self.assertEqual(staged.read_text(), "latest data")
            self.assertFalse(stale.exists())
            self.assertEqual(other.read_text(), "keep")
            self.assertIn("rlkey=test", request.call_args.args[0].full_url)
            self.assertIn("dl=1", request.call_args.args[0].full_url)

    def test_stages_single_arbitrarily_named_csv_under_consumer_pattern(self):
        archive_data = io.BytesIO()
        with zipfile.ZipFile(archive_data, "w") as archive_file:
            archive_file.writestr("latest/Latest Formulation.csv", "latest data")

        class FakeResponse(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                self.close()

        with tempfile.TemporaryDirectory() as temporary:
            with patch(
                "tools.fetch_formulation_csv.urllib.request.urlopen",
                return_value=FakeResponse(archive_data.getvalue()),
            ):
                staged = stage_latest_csv(
                    "https://www.dropbox.com/scl/fo/example?rlkey=test&dl=0",
                    temporary,
                )

            self.assertEqual(staged.name, "formulation_data_latest.csv")
            self.assertEqual(staged.read_text(), "latest data")


class MoveDocsTests(unittest.TestCase):
    def test_ci_paths_move_each_pdf_to_existing_process_destinations(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "incoming"
            target = root / "trunk"
            source.mkdir()
            (target / "docs").mkdir(parents=True)
            (target / "docs" / "Release Notes old.pdf").write_bytes(b"old")
            (target / "QATCH_Q-1_FW_py_dev" / "docs").mkdir(parents=True)
            (target / f"QATCH_Q-1_FW_py_{Constants.best_fw_version}").mkdir()

            for name in (
                "QATCH Release Notes - SW Changes.pdf",
                "QATCH Release Notes - FW Changes.pdf",
                "QATCH Release Notes - Release Notes.pdf",
            ):
                (source / name).write_bytes(name.encode())

            move_docs(source, target, interactive=False)

            self.assertTrue(
                (target / "QATCH" / "SW Change Control Doc.pdf").is_file()
            )
            self.assertTrue(
                (
                    target
                    / "QATCH_Q-1_FW_py_dev"
                    / "docs"
                    / "FW Change Control Doc.pdf"
                ).is_file()
            )
            self.assertTrue(
                (
                    target
                    / f"QATCH_Q-1_FW_py_{Constants.best_fw_version}"
                    / "FW Change Control Doc.pdf"
                ).is_file()
            )
            self.assertTrue(
                (target / "docs" / f"Release Notes {Constants.app_version}.pdf").is_file()
            )
            self.assertEqual(list(source.iterdir()), [])


class ReleaseTimestampTests(unittest.TestCase):
    def test_uses_the_utc_date_from_installer_checksum(self):
        with patch(
            "tools.verify_release_timestamp.release_asset_last_modified",
            return_value=(True, "Thu, 17 Dec 2026 00:30:00 GMT"),
        ):
            self.assertEqual(
                release_asset_date("QATCH-Technologies/nanovisQ", "v2.7r16").isoformat(),
                "2026-12-17",
            )

    def test_falls_back_to_targets_timestamp_only_when_checksum_is_missing(self):
        with patch(
            "tools.verify_release_timestamp.release_asset_last_modified",
            side_effect=[
                (False, None),
                (True, "Wed, 16 Dec 2026 23:30:00 GMT"),
            ],
        ):
            self.assertEqual(
                release_asset_date("QATCH-Technologies/nanovisQ", "v2.7r16").isoformat(),
                "2026-12-16",
            )


if __name__ == "__main__":
    unittest.main()
