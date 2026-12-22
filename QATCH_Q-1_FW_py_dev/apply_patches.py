import os
import shutil
import subprocess
from os.path import join, isfile
from pathlib import Path

Import("env")

FRAMEWORK_DIR = env.PioPlatform().get_package_dir("framework-arduinoteensy")
patchflag_path = join(FRAMEWORK_DIR, ".patching-done")
use_gnu_patch = os.environ.get("QATCH_PATCH_USE_GNU", "").lower() in {"1", "true", "yes"}


def _find_patch_executable():
    patch_executable = shutil.which("patch")
    if patch_executable:
        return patch_executable

    git_executable = shutil.which("git")
    if git_executable:
        git_root = Path(git_executable).resolve().parent.parent
        for name in ("patch.exe", "patch"):
            candidate = git_root / "usr" / "bin" / name
            if candidate.is_file():
                return str(candidate)

    raise RuntimeError("Could not find patch.exe on PATH or in the Git for Windows installation.")

# patch file only if we didn't do it before
if not isfile(patchflag_path):
    files = {"usb_desc.h"   :   "usb_desc.patch",
             "usb_seremu.c" :   "usb_seremu.patch"}
    for orig,patch in files.items():
        original_file = join(FRAMEWORK_DIR, "cores", "teensy4", orig)
        patched_file = join("patches", patch)

        assert isfile(original_file) and isfile(patched_file)

        if use_gnu_patch:
            ci_patch_file = Path(__file__).resolve().parent / "patches" / patch
            result = subprocess.run(
                [
                    _find_patch_executable(),
                    "--batch",
                    "--forward",
                    original_file,
                    str(ci_patch_file),
                ],
                check=False,
            )
            if result.returncode:
                raise RuntimeError(
                    f"Failed to apply {patch} with patch.exe (exit code {result.returncode})."
                )
        else:
            env.Execute('"C:\Program Files\Beyond Compare 4\Patch.exe" "%s" "%s"' % (original_file, patched_file))
        # env.Execute("touch " + patchflag_path)


    def _touch(path):
        with open(path, "w") as fp:
            fp.write("")

    env.Execute(lambda *args, **kwargs: _touch(patchflag_path))