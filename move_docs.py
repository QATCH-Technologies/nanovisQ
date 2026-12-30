import argparse
import os
import shutil
from pathlib import Path

from QATCH.core.constants import Constants


from_path = os.path.expanduser("~/Downloads")
to_path = os.path.expanduser("~/Documents/QATCH Work/v2.6x branch/trunk")
pattern = "QATCH Release Notes"
sw_version = Constants.app_version
fw_version = Constants.best_fw_version


def move_docs(source_dir=from_path, target_dir=to_path, interactive=True):
    source_dir = Path(source_dir)
    target_dir = Path(target_dir)
    files = [f for f in os.listdir(source_dir) if f.startswith(pattern)]
    print(files)

    if len(files) != 3:
        message = f"Expecting 3 files, found {len(files)}. No changes made."
        print(message)
        if interactive:
            input("Press enter key to close.")
            return
        raise ValueError(message)
    if not interactive:
        expected_files = {
            "QATCH Release Notes - SW Changes.pdf",
            "QATCH Release Notes - FW Changes.pdf",
            "QATCH Release Notes - Release Notes.pdf",
        }
        if set(files) != expected_files:
            raise ValueError(
                f"Expected exactly {sorted(expected_files)} in {source_dir}; "
                f"found {sorted(files)}."
            )

    for filename in files:
        source = source_dir / filename
        sheet = filename.split("-")[-1].strip()
        if "FW Changes" in sheet:
            move_fw_changes(source, target_dir)
        elif "Release Notes" in sheet:
            move_release_notes(source, target_dir, strict=not interactive)
        elif "SW Changes" in sheet:
            move_sw_changes(source, target_dir)
        else:
            message = f"Unknown file: {filename}"
            print(message)
            if not interactive:
                raise ValueError(message)

    if interactive:
        input("Press enter to close.")


def move_fw_changes(path, target_dir=Path(to_path)):
    destinations = (
        target_dir / "QATCH_Q-1_FW_py_dev" / "docs" / "FW Change Control Doc.pdf",
        target_dir
        / f"QATCH_Q-1_FW_py_{fw_version}"
        / "FW Change Control Doc.pdf",
    )
    for index, destination in enumerate(destinations):
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            destination.unlink()
        elif index == 0:
            print(f"FW Changes file was missing. Is this the right place?\n{destination}")
        if index == 0:
            shutil.copy(path, destination)
        else:
            shutil.move(path, destination)
    print("Moved FW Changes")


def move_release_notes(path, target_dir=Path(to_path), strict=False):
    destination_dir = target_dir / "docs"
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / f"Release Notes {sw_version}.pdf"
    files = [f for f in destination_dir.iterdir() if f.name.startswith("Release Notes")]
    if len(files) == 1:
        files[0].unlink()
    elif strict:
        raise ValueError(
            f"Expected exactly one existing Release Notes PDF in {destination_dir}, "
            f"found {len(files)}."
        )
    else:
        print(
            "Release Notes file was missing or ambiguous. Is this the right place?\n"
            f"{destination_dir}"
        )
    shutil.move(path, destination)
    print("Moved Release Notes")


def move_sw_changes(path, target_dir=Path(to_path)):
    destination = target_dir / "QATCH" / "SW Change Control Doc.pdf"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()
    else:
        print(
            "SW Changes file was missing. Is this the right place?\n"
            f"{destination}"
        )
    shutil.move(path, destination)
    print("Moved SW Changes")


def main():
    parser = argparse.ArgumentParser(
        description="Move release PDFs to their application locations."
    )
    parser.add_argument("--from-path", type=Path, default=Path(from_path))
    parser.add_argument("--to-path", type=Path, default=Path(to_path))
    parser.add_argument(
        "--ci",
        action="store_true",
        help="Run without local interactive prompts.",
    )
    args = parser.parse_args()
    move_docs(args.from_path, args.to_path, interactive=not args.ci)


if __name__ == "__main__":
    main()
