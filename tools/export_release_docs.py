import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

from openpyxl import load_workbook


SHEETS = ("SW Changes", "FW Changes", "Release Notes")
SOURCE_NAMES = {
    "SW Changes": "QATCH Release Notes - SW Changes.pdf",
    "FW Changes": "QATCH Release Notes - FW Changes.pdf",
    "Release Notes": "QATCH Release Notes - Release Notes.pdf",
}


def create_single_sheet_workbook(workbook_path, sheet_name, output_path):
    workbook = load_workbook(workbook_path)
    try:
        if sheet_name not in workbook.sheetnames:
            raise ValueError(
                f"Workbook is missing the required worksheet {sheet_name!r}."
            )

        for worksheet in list(workbook.worksheets):
            if worksheet.title != sheet_name:
                workbook.remove(worksheet)
        workbook.active = 0
        workbook[sheet_name].sheet_state = "visible"
        workbook.save(output_path)
    finally:
        workbook.close()


def export_sheet(workbook_path, sheet_name, output_path, soffice):
    output_path.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="qatch-release-doc-") as temporary:
        temporary = Path(temporary)
        input_copy = temporary / f"{sheet_name}.xlsx"
        create_single_sheet_workbook(workbook_path, sheet_name, input_copy)
        profile = (temporary / "lo-profile").as_uri()
        result = subprocess.run(
            [
                str(soffice),
                "--headless",
                "--nologo",
                "--nodefault",
                "--nolockcheck",
                f"-env:UserInstallation={profile}",
                "--convert-to",
                "pdf",
                "--outdir",
                str(output_path),
                str(input_copy),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        generated_pdf = output_path / f"{sheet_name}.pdf"
        if result.returncode != 0 or not generated_pdf.is_file():
            detail = (result.stdout + "\n" + result.stderr).strip()
            raise RuntimeError(
                f"LibreOffice failed to export worksheet {sheet_name!r} to PDF. "
                f"Exit code: {result.returncode}. {detail}"
            )

        final_pdf = output_path / SOURCE_NAMES[sheet_name]
        if generated_pdf.stat().st_size == 0:
            raise RuntimeError(f"LibreOffice produced an empty PDF for {sheet_name!r}.")
        generated_pdf.replace(final_pdf)


def export_release_docs(workbook_path, output_path, soffice):
    workbook_path = Path(workbook_path).resolve()
    if not workbook_path.is_file():
        raise FileNotFoundError(f"Release workbook not found: {workbook_path}")
    output_path = Path(output_path).resolve()

    for sheet_name in SHEETS:
        export_sheet(workbook_path, sheet_name, output_path, soffice)
        print(f"Exported {sheet_name} to {SOURCE_NAMES[sheet_name]}.")


def main():
    parser = argparse.ArgumentParser(
        description="Export the three release workbook worksheets as separate PDFs."
    )
    parser.add_argument("--workbook", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--soffice",
        default=shutil.which("soffice") or shutil.which("soffice.exe"),
        help="Path to LibreOffice's soffice executable.",
    )
    args = parser.parse_args()
    if not args.soffice:
        parser.error(
            "LibreOffice soffice was not found; install LibreOffice or pass --soffice."
        )
    export_release_docs(args.workbook, args.output_dir, args.soffice)


if __name__ == "__main__":
    main()
