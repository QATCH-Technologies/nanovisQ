import argparse
import io
import os
import re
import shutil
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path, PurePosixPath


CSV_NAME = re.compile(
    r"formulation_data_(\d{2})(\d{2})(\d{2}|\d{4})\.csv\Z",
    re.IGNORECASE,
)


def dropbox_download_url(shared_url):
    parsed = urllib.parse.urlsplit(shared_url)
    query = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    query = [(key, value) for key, value in query if key.lower() != "dl"]
    query.append(("dl", "1"))
    return urllib.parse.urlunsplit(
        (
            parsed.scheme,
            parsed.netloc,
            parsed.path,
            urllib.parse.urlencode(query),
            parsed.fragment,
        )
    )


def latest_csv_info(archive):
    csv_files = [
        info
        for info in archive.infolist()
        if not info.is_dir() and PurePosixPath(info.filename).suffix.lower() == ".csv"
    ]
    if not csv_files:
        raise FileNotFoundError(
            "The Dropbox folder archive contains no CSV files."
        )
    if len(csv_files) == 1:
        info = csv_files[0]
        return info, PurePosixPath(info.filename).name

    candidates = []
    for info in csv_files:
        filename = PurePosixPath(info.filename).name
        match = CSV_NAME.fullmatch(filename)
        if not match:
            continue
        date_format = "%m%d%y" if len(match.group(3)) == 2 else "%m%d%Y"
        try:
            file_date = datetime.strptime("".join(match.groups()), date_format).date()
        except ValueError as error:
            raise ValueError(
                f"Invalid date in formulation CSV filename {filename!r}; "
                "expected MMDDYY or MMDDYYYY."
            ) from error
        candidates.append((file_date, filename, info))

    if not candidates:
        raise FileNotFoundError(
            "The Dropbox folder archive contains multiple CSV files, but none use "
            "the formulation_data_MMDDYY.csv or formulation_data_MMDDYYYY.csv format."
        )
    candidates.sort(key=lambda item: (item[0], item[1]))
    newest_date = candidates[-1][0]
    newest = [item for item in candidates if item[0] == newest_date]
    if len(newest) != 1:
        names = ", ".join(item[1] for item in newest)
        raise ValueError(f"Multiple formulation CSV files have the newest date: {names}")
    return newest[0][2], newest[0][1]


def stage_latest_csv(shared_url, destination_dir):
    request = urllib.request.Request(
        dropbox_download_url(shared_url),
        headers={"User-Agent": "nanovisQ-release-build"},
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            data = response.read()
    except (urllib.error.URLError, TimeoutError, OSError):
        raise RuntimeError(
            "Unable to download the formulation CSV folder from Dropbox. "
            "Check the FORMULATION_CSV_SHARE_URL secret and its access."
        ) from None

    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise RuntimeError(
            "The Dropbox shared link did not return a ZIP archive. "
            "Use the folder's shared link with download access enabled."
        ) from None

    with archive:
        info, filename = latest_csv_info(archive)
        if not CSV_NAME.fullmatch(filename):
            filename = "formulation_data_latest.csv"
        destination_dir = Path(destination_dir)
        destination_dir.mkdir(parents=True, exist_ok=True)
        for existing in destination_dir.glob("formulation_data_*.csv"):
            existing.unlink()
        destination = destination_dir / filename
        with archive.open(info) as source, destination.open("wb") as target:
            shutil.copyfileobj(source, target)

    if not destination.is_file() or destination.stat().st_size == 0:
        raise RuntimeError(f"Downloaded formulation CSV is empty: {destination}")
    print(f"Staged {filename} for make_data_db.py.")
    return destination


def main():
    parser = argparse.ArgumentParser(
        description="Download the sole CSV or newest dated CSV from a shared Dropbox folder."
    )
    parser.add_argument("--destination-dir", type=Path, required=True)
    args = parser.parse_args()
    shared_url = os.environ.get("FORMULATION_CSV_SHARE_URL")
    if not shared_url:
        parser.error(
            "Set the FORMULATION_CSV_SHARE_URL GitHub Actions secret to the Dropbox folder link."
        )
    stage_latest_csv(shared_url, args.destination_dir)


if __name__ == "__main__":
    main()
