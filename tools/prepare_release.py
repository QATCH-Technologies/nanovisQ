import argparse
import re
import shutil
from datetime import date
from pathlib import Path


VERSION_RE = re.compile(r"v\d+\.\d+[br]\d+\Z")

CONSTANT_PATTERNS = {
    "app_version": re.compile(
        r"^(?P<prefix>[ \t]*app_version[ \t]*=[ \t]*)['\"][^'\"]*['\"]"
        r"(?P<suffix>[ \t]*(?:#.*)?\r?)$",
        re.MULTILINE,
    ),
    "app_date": re.compile(
        r"^(?P<prefix>[ \t]*app_date[ \t]*=[ \t]*)['\"][^'\"]*['\"]"
        r"(?P<suffix>[ \t]*(?:#.*)?\r?)$",
        re.MULTILINE,
    ),
    "best_fw_version": re.compile(
        r"^(?P<prefix>[ \t]*best_fw_version[ \t]*=[ \t]*)[^#\r\n]+?"
        r"(?P<suffix>[ \t]*(?:#.*)?\r?)$",
        re.MULTILINE,
    ),
}

FIRMWARE_PATTERNS = {
    "CODE_VERSION": re.compile(
        r'^(?P<prefix>[ \t]*#define[ \t]+CODE_VERSION[ \t]+")[^"]*'
        r'(?P<suffix>"[ \t]*(?://.*)?\r?)$',
        re.MULTILINE,
    ),
    "RELEASE_DATE": re.compile(
        r'^(?P<prefix>[ \t]*#define[ \t]+RELEASE_DATE[ \t]+")[^"]*'
        r'(?P<suffix>"[ \t]*(?://.*)?\r?)$',
        re.MULTILINE,
    ),
}


def replace_one(content, pattern, value, path, field):
    matches = list(pattern.finditer(content))
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one {field} field in {path}, found {len(matches)}."
        )
    match = matches[0]
    return (
        content[: match.start()]
        + match.group("prefix")
        + value
        + match.group("suffix")
        + content[match.end() :]
    )


def read_text(path):
    with path.open("r", encoding="utf-8", newline="") as source:
        return source.read()


def write_text(path, content):
    with path.open("w", encoding="utf-8", newline="") as destination:
        destination.write(content)


def prepare_release(root, sw_version, fw_version, build_date):
    for label, version in (("software", sw_version), ("firmware", fw_version)):
        if not VERSION_RE.fullmatch(version):
            raise ValueError(
                f"Invalid {label} version {version!r}; expected v<major>.<minor>b<number> "
                "or v<major>.<minor>r<number>."
            )
    try:
        date.fromisoformat(build_date)
    except ValueError as error:
        raise ValueError(
            f"Invalid build date {build_date!r}; expected YYYY-MM-DD."
        ) from error

    constants_path = root / "QATCH" / "core" / "constants.py"
    firmware_path = root / "QATCH_Q-1_FW_py_dev" / "src" / "main.cpp"

    constants = read_text(constants_path)
    firmware = read_text(firmware_path)

    for field, value in (
        ("app_version", f'"{sw_version}"'),
        ("app_date", f'"{build_date}"'),
        ("best_fw_version", f'"{fw_version}"'),
    ):
        constants = replace_one(
            constants, CONSTANT_PATTERNS[field], value, constants_path, field
        )
    for field, value in (
        ("CODE_VERSION", fw_version),
        ("RELEASE_DATE", build_date),
    ):
        firmware = replace_one(
            firmware, FIRMWARE_PATTERNS[field], value, firmware_path, field
        )

    write_text(constants_path, constants)
    write_text(firmware_path, firmware)
    prepare_firmware_source(root, fw_version)
    print(f"Prepared software {sw_version}, firmware {fw_version}, date {build_date}.")


def prepare_firmware_source(root, fw_version):
    source = root / "QATCH_Q-1_FW_py_dev"
    destination = root / f"QATCH_Q-1_FW_py_{fw_version}"
    if not source.is_dir():
        raise FileNotFoundError(f"Firmware development source is missing: {source}")
    if destination.exists():
        if not destination.is_dir():
            raise NotADirectoryError(
                f"Expected a firmware source directory at {destination}."
            )
        return destination

    shutil.copytree(
        source,
        destination,
        ignore=shutil.ignore_patterns(
            ".pio", "build", "sketch", "__pycache__", "*.pyc"
        ),
    )
    print(f"Prepared versioned firmware source folder: {destination.name}.")
    return destination


def main():
    parser = argparse.ArgumentParser(
        description="Populate the release version/date fields in the existing source files."
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--sw-version", required=True)
    parser.add_argument("--fw-version", required=True)
    parser.add_argument("--date", required=True)
    args = parser.parse_args()
    prepare_release(args.root.resolve(), args.sw_version, args.fw_version, args.date)


if __name__ == "__main__":
    main()
