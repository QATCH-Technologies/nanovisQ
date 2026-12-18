import argparse
import urllib.error
import urllib.request
from datetime import date, timezone
from email.utils import parsedate_to_datetime


def release_asset_last_modified(repository, tag, asset_name):
    url = f"https://github.com/{repository}/releases/download/{tag}/{asset_name}"
    try:
        for method in ("HEAD", "GET"):
            headers = {"User-Agent": "nanovisQ-release-build"}
            if method == "GET":
                headers["Range"] = "bytes=0-0"
            request = urllib.request.Request(url, method=method, headers=headers)
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    return True, response.headers.get("Last-Modified")
            except urllib.error.HTTPError as error:
                if error.code == 404:
                    return False, None
                if method == "HEAD" and error.code in (405, 501):
                    continue
                raise
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return False, None
        raise RuntimeError(
            f"Unable to read the Last-Modified timestamp for release asset {asset_name}."
        ) from None
    except (urllib.error.URLError, TimeoutError, OSError):
        raise RuntimeError(
            f"Unable to read the Last-Modified timestamp for release asset {asset_name}."
        ) from None


def release_asset_date(repository, tag):
    last_modified = None
    for asset_name in ("installer.checksum", "targets.csv"):
        found, last_modified = release_asset_last_modified(repository, tag, asset_name)
        if found:
            if not last_modified:
                raise RuntimeError(
                    f"Release asset {asset_name} did not return a Last-Modified header."
                )
            break
    if not last_modified:
        raise RuntimeError(
            "Neither installer.checksum nor targets.csv returned a Last-Modified header."
        )
    try:
        timestamp = parsedate_to_datetime(last_modified)
    except (TypeError, ValueError) as error:
        raise RuntimeError(
            f"Release asset {asset_name} returned an invalid Last-Modified header."
        ) from error
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    return timestamp.astimezone(timezone.utc).date()


def verify_release_timestamp(repository, tag, expected_date):
    try:
        expected = date.fromisoformat(expected_date)
    except ValueError as error:
        raise ValueError(f"Invalid expected date {expected_date!r}.") from error

    actual = release_asset_date(repository, tag)
    if actual != expected:
        raise RuntimeError(
            f"Release asset date is {actual.isoformat()} UTC, but app_date is "
            f"{expected.isoformat()}. The release will remain restricted; do not activate it."
        )
    print(f"Release asset UTC date matches app_date: {actual.isoformat()}.")


def main():
    parser = argparse.ArgumentParser(
        description="Confirm updater-visible release timestamps match app_date."
    )
    parser.add_argument("--repository", required=True, help="owner/repository")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--expected-date", required=True)
    args = parser.parse_args()
    verify_release_timestamp(args.repository, args.tag, args.expected_date)


if __name__ == "__main__":
    main()
