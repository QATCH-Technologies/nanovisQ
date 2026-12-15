# import ctypes
# from ctypes import wintypes as w

import logging
import os
import shutil
import sys
import requests
import json
import ctypes
import subprocess
import traceback
import tempfile
from typing import Optional

# from datetime import date
from io import StringIO, open
from ctypes import wintypes
from PyQt5 import QtGui, QtCore, QtWidgets
from PyQt5.QtCore import QWinEventNotifier
from PyQt5.QtWidgets import QApplication

import win32api
import win32con
import win32com.client
import win32event

# NOTE: When changing version, also modify `version.rc` file
INSTALLER_VERSION = "v1.0.3.4"

ELEVATED_INSTALL_FLAG = "--qatch-elevated-install"
elevated_install_settings = None
if ELEVATED_INSTALL_FLAG in sys.argv:
    ctypes.windll.kernel32.SetConsoleTitleW(
        "QATCH nanovisQ SW Installer - command line"
    )
    print("Preparing to install...")
    # print("ARGS:", sys.argv)
    # input("Press enter to continue...")
    elevated_arg_index = sys.argv.index(ELEVATED_INSTALL_FLAG)
    if elevated_arg_index + 1 >= len(sys.argv):
        raise ValueError(f"{ELEVATED_INSTALL_FLAG} requires a JSON payload.")
    elevated_install_settings = json.loads(sys.argv[elevated_arg_index + 1])
    del sys.argv[elevated_arg_index : elevated_arg_index + 2]

ELEVATED_UNINSTALL_FLAG = "--qatch-elevated-uninstall"
elevated_uninstall_settings = None
if ELEVATED_UNINSTALL_FLAG in sys.argv:
    ctypes.windll.kernel32.SetConsoleTitleW(
        "QATCH nanovisQ SW Uninstaller - command line"
    )
    print("Preparing to uninstall...")
    elevated_arg_index = sys.argv.index(ELEVATED_UNINSTALL_FLAG)
    if elevated_arg_index + 1 >= len(sys.argv):
        raise ValueError(f"{ELEVATED_UNINSTALL_FLAG} requires a JSON payload.")
    elevated_uninstall_settings = json.loads(sys.argv[elevated_arg_index + 1])
    del sys.argv[elevated_arg_index : elevated_arg_index + 2]

ALL_USERS_LOGON_SCRIPT_NAME = "QATCH nanovisQ Working Directory.cmd"
INSTALLER_EXECUTABLE_NAME = "QATCH.installer.exe"
LOGGED_DATA_DIRECTORY_NAME = "logged_data"

CHECKSUM_METHOD = "hashlib"  # enter 'hashlib' or 'certutil'

if CHECKSUM_METHOD == "hashlib":
    import hashlib

app = QApplication(sys.argv)

frozen = "not"
if getattr(sys, "frozen", False):
    # we are running in a bundle
    frozen = "ever so"
    bundle_dir = sys._MEIPASS
else:
    # we are running in a normal Python environment
    bundle_dir = os.path.dirname(os.path.abspath(__file__))

bundled_icon = os.path.join(bundle_dir, "favicon.ico")
install_icon = os.path.join(bundle_dir, "installer.ico")

log_stream = StringIO()
Log = logging.getLogger(__name__)


class QatchInstaller(QtWidgets.QMessageBox):

    COPY_PROGRESS_DELAY = 250
    COPY_PROGRESS_LIMIT = 49
    SLOW_PROGRESS_WARNING_MS = 7000

    # Current user installation paths
    cu_install_root = os.path.expandvars("%USERPROFILE%")
    cu_install_root = os.path.join(cu_install_root, "QATCH nanovisQ")
    cu_ini_file = os.path.join(cu_install_root, "desktop.ini")

    # All users installation paths
    au_install_root = os.path.expandvars("%PROGRAMFILES%")
    au_install_root = os.path.join(au_install_root, "QATCH nanovisQ")
    au_ini_file = os.path.join(au_install_root, "desktop.ini")

    # Source of global install preferences file (All Users preferred, if exists)
    global_install_prefs = os.path.join(au_install_root, "install-preferences.json")
    install_type = 1
    if not os.path.exists(global_install_prefs):
        # Fallback to Current User install preferences file (if exists)
        global_install_prefs = os.path.join(cu_install_root, "install-preferences.json")
        install_type = 0
    # else, no "install-preferences.json" files exist. Use default `app_data_path`.

    app_data_path = os.path.expandvars("%LOCALAPPDATA%")
    app_data_path = os.path.join(app_data_path, "QATCH")
    app_data_path = os.path.join(app_data_path, "nanovisQ")

    logged_data_path = os.path.join(
        os.path.expanduser("~"),
        "Documents",
        "QATCH nanovisQ",
        LOGGED_DATA_DIRECTORY_NAME,
    )

    # Pull temp_data/app_data_path from global install preferences (if exists)
    try:
        if os.path.exists(global_install_prefs):
            with open(global_install_prefs) as f:
                _prefs = json.load(f)
        app_data_path = os.path.expandvars(_prefs["temp_data"])
        logged_data_path = os.path.expandvars(_prefs["logged_data"])
    except:
        # On error: silently use the default path already defined
        pass

    def __init__(self):

        super(QtWidgets.QDialog, self).__init__()
        self.setup_logging()

        # ctypes.windll.kernel32.SetConsoleTitleW("QATCH nanovisQ SW Installer - command line")

        # user32 = ctypes.WinDLL('user32')
        # user32.GetForegroundWindow.argtypes = ()
        # user32.GetForegroundWindow.restype = w.HWND
        # user32.ShowWindow.argtypes = w.HWND,w.BOOL
        # user32.ShowWindow.restype = w.BOOL

        # # From https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-showwindow
        # SW_MAXIMIZE = 3
        # SW_MINIMIZE = 6

        # hWnd = user32.GetForegroundWindow()
        # user32.ShowWindow(hWnd, SW_MINIMIZE)

        Log.debug("=== DEBUG INFORMATIONS ===")
        Log.debug(f"we are {frozen} frozen")
        Log.debug(f"bundle dir is {bundle_dir}")
        Log.debug(f"sys.argv[0] is {sys.argv[0]}")
        Log.debug(f"sys.executable is {sys.executable}")
        Log.debug(f"os.getcwd is {os.getcwd()}")

        self.is_finished = False
        self.relaunch_started = False
        self.relaunch_finished = False
        self.ok_button = None

    def setup_logging(self):
        log_format_file = logging.Formatter(
            fmt="%(asctime)s %(levelname)s %(module)s %(funcName)s %(message)s",
            datefmt=None,
        )
        log_format_console = logging.Formatter(
            fmt="%(asctime)s\t%(levelname)s\t%(message)s",
            datefmt="%Y-%m-%d %I:%M:%S %p",
        )
        log_format_buffer = logging.Formatter(
            fmt="%(levelname)s\t%(message)s", datefmt=None
        )

        Log.setLevel(logging.DEBUG)

        log_path = os.path.join(os.getcwd(), f"{self.__class__.__name__}.log")
        fallback_log_path = None
        try:
            file_handler = logging.FileHandler(log_path)
        except PermissionError:
            program_data_path = os.environ.get("PROGRAMDATA", r"C:\ProgramData")
            fallback_log_path = os.path.join(
                program_data_path, "QATCH", "QatchInstaller.log"
            )
            os.makedirs(os.path.dirname(fallback_log_path), exist_ok=True)
            file_handler = logging.FileHandler(fallback_log_path)
        file_handler.setFormatter(log_format_file)
        file_handler.setLevel(logging.DEBUG)
        Log.addHandler(file_handler)

        if sys.stdout is None:
            sys.stdout = open(os.devnull, "w")
            sys.stderr = open(os.devnull, "w")

        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(log_format_console)
        console_handler.setLevel(logging.INFO)
        Log.addHandler(console_handler)

        buffer_handler = logging.StreamHandler(log_stream)
        buffer_handler.setFormatter(log_format_buffer)
        buffer_handler.setLevel(logging.WARNING)
        Log.addHandler(buffer_handler)

        if fallback_log_path is not None:
            Log.warning(
                f"Permission denied writing installer log at {log_path}; "
                f"using fallback at {fallback_log_path}."
            )

        # Logger.d("Added handlers successfully")
        Log.debug("Added logging handlers")

    def run(self):
        if elevated_install_settings is not None:
            try:
                self.install_type = elevated_install_settings["install_type"]
                self.logged_data_path = elevated_install_settings["logged_data"]
                self.app_data_path = elevated_install_settings["temp_data"]
                self.save_install_preferences(elevated_install_settings["preferences"])
                if elevated_install_settings["install"]:
                    bundle_path = elevated_install_settings.get("bundle_path")
                    self.install_offline(
                        search_for_bundles=bundle_path is None,
                        skip_settings=True,
                        bundle_path=bundle_path,
                    )
                Log.info("Elevated install process finished.")
            except Exception as e:
                Log.error("[ADMIN] ERROR:", e)
            finally:
                return

        if elevated_uninstall_settings is not None:
            try:
                self.uninstall(elevated_settings=elevated_uninstall_settings)
                Log.info("Elevated uninstall process finished.")
            except Exception:
                Log.exception("Elevated uninstall failed.")
                self.setIcon(QtWidgets.QMessageBox.Critical)
                self.setWindowIcon(QtGui.QIcon(install_icon))
                self.setWindowTitle("QATCH nanovisQ | Uninstall Error")
                self.setText(
                    "Elevated uninstall failed. See details for more information."
                )
                self.setDetailedText(log_stream.getvalue())
                self.setStandardButtons(QtWidgets.QMessageBox.Ok)
                self.exec_()
            finally:
                return

        while True:

            if self.is_finished:
                handle = win32api.OpenProcess(win32con.SYNCHRONIZE, False, self.app_pid)

                Log.warning(
                    "Waiting for main app to close before closing the installer..."
                )
                try:
                    wait_result = win32event.WaitForSingleObject(
                        handle, win32event.INFINITE
                    )
                    if wait_result != win32event.WAIT_OBJECT_0:
                        raise RuntimeError(
                            f"Unexpected process wait result: {wait_result}"
                        )
                finally:
                    win32api.CloseHandle(handle)

                Log.warning("Process has closed; installer closing...")

                os._exit(0)

            self.response = None
            self.exception = None

            try:
                if self.get_installed_versions():
                    action = self.choose_installation_action()
                    if action is None:
                        break
                    if action == "Modify":
                        if not self.show_installation_settings(on_modify=True):
                            break
                        continue
                    if action == "Remove":
                        self.uninstall()
                        continue

                # self.app = QApplication(sys.argv)
                # box = QtWidgets.QMessageBox(None)
                self.setWindowIcon(QtGui.QIcon(install_icon))
                self.setIconPixmap(
                    QtGui.QIcon(install_icon).pixmap(QtCore.QSize(90, 90))
                )
                self.setWindowTitle("QATCH nanovisQ Installation Wizard")
                # self.setGeometry(left, top, width, height)
                self.setText(
                    "<b>Thank you for using QATCH nanovisQ<sup>®</sup> software!</b><br/><br/>"
                    +
                    # "How would you like to modify QATCH nanovisQ?<br/><br/>" +
                    "Please select an option to proceed.<br/><br/>"
                )

                self.setDetailedText("")
                self.setStandardButtons(
                    QtWidgets.QMessageBox.Yes
                    | QtWidgets.QMessageBox.No
                    | QtWidgets.QMessageBox.Cancel
                )
                self.setDefaultButton(QtWidgets.QMessageBox.Yes)

                # Create radio buttons
                self.install_options = QtWidgets.QGroupBox("Install options")
                self.online = QtWidgets.QRadioButton("Check online for latest versions")
                self.offline = QtWidgets.QRadioButton("Install from a software bundle")
                self.online.setChecked(True)

                self.install_layout = QtWidgets.QVBoxLayout(self.install_options)
                self.install_layout.addWidget(self.online)
                self.install_layout.addWidget(self.offline)

                # Add them to the layout
                self.layout().addWidget(self.install_options, 1, 2, 1, 1)

                # Add version label to button row
                self.button_label = QtWidgets.QLabel(INSTALLER_VERSION)
                self.button_label.setContentsMargins(0, 10, 0, 0)
                self.button_label.setEnabled(False)

                # Find the row where buttons are (usually last row)
                row_count = self.layout().rowCount()
                self.layout().addWidget(
                    self.button_label, row_count - 1, 0, QtCore.Qt.AlignLeft
                )

                install = self.button(QtWidgets.QMessageBox.Yes)
                install.setText("Next")
                uninstall = self.button(QtWidgets.QMessageBox.No)
                uninstall.setText("Uninstall")
                uninstall.setVisible(False)
                cancel = self.button(QtWidgets.QMessageBox.Cancel)
                self.exec_()
                # QtWidgets.QMessageBox.question(self, "QATCH Installer", "Would you like to install or uninstall the QATCH nanovisQ software from this computer?", )

                self.install_options.setVisible(False)

                if self.clickedButton() == install:
                    if self.online.isChecked():
                        self.install_online()
                    else:
                        self.install_offline()

                if self.clickedButton() == uninstall:
                    self.uninstall()

                if self.clickedButton() == cancel:
                    break

                if self.relaunch_started:
                    # Wait for exit, this app will close when child does
                    # See `self.on_elevated_process_finished(exit_code)`
                    while not self.relaunch_finished:
                        QApplication.processEvents()
                    break  # exit app

                # Garbage collect combobox
                widgetAt = self.findChild(QtWidgets.QGroupBox)
                self.install_options.hide()
                self.layout().removeWidget(widgetAt)
                widgetAt.deleteLater()

                # Garbage collect version label
                widgetsAt = self.findChildren(QtWidgets.QLabel)
                for w in widgetsAt:
                    if w == self.button_label:
                        widgetAt = w
                        break
                self.button_label.hide()
                self.layout().removeWidget(widgetAt)
                widgetAt.deleteLater()

            except Exception as e:
                # Log.error("An unhandled exception occurred:")
                # Log.error(f"{e.__class__.__name__}: {e}")

                limit = None
                t, v, tb = sys.exc_info()
                from traceback import format_tb

                a_list = ["Traceback (most recent call last):"]
                a_list = a_list + format_tb(tb, limit)
                a_list.append(f"{t.__name__}: {str(v)}")
                for line in a_list:
                    Log.error(line)

                # box = QtWidgets.QMessageBox(None)
                self.setIcon(QtWidgets.QMessageBox.Critical)
                self.setWindowIcon(QtGui.QIcon(install_icon))
                self.setWindowTitle("QATCH nanovisQ | Unhandled Exception")
                self.setText(
                    "An unhandled exception has occurred during execution.\nSee details for more information."
                )
                self.setDetailedText(log_stream.getvalue())
                self.setStandardButtons(QtWidgets.QMessageBox.Ok)
                self.exec_()

            # Clear log_stream (if not empty) for next instance
            if log_stream.getvalue() != "":
                log_stream.truncate(0)
                log_stream.seek(0)

    def get_installed_versions(self):
        return list(self.get_installed_version_paths())

    def get_installed_version_paths(self):
        entries = []

        for install_root, label_suffix in (
            (self.cu_install_root, ""),
            (self.au_install_root, " (All Users)"),
        ):
            if os.path.isdir(install_root):
                entries.extend(
                    (
                        f"{entry}{label_suffix}",
                        os.path.join(install_root, entry),
                    )
                    for entry in os.listdir(install_root)
                    if os.path.isdir(os.path.join(install_root, entry))
                    and not entry.startswith(".qatch-install-")
                )

        return dict(entries)

    @staticmethod
    def all_users_logon_script_path():
        startup_folder = win32com.client.Dispatch("WScript.Shell").SpecialFolders(
            "AllUsersStartup"
        )
        if not startup_folder:
            raise OSError("Could not locate the All Users Startup folder.")
        return os.path.join(startup_folder, ALL_USERS_LOGON_SCRIPT_NAME)

    def install_all_users_logon_script(self):
        script_path = self.all_users_logon_script_path()
        startup_folder = os.path.dirname(script_path)
        os.makedirs(startup_folder, exist_ok=True)

        portable_working_directory = self.get_portable_working_directory()
        script_contents = (
            "@echo off\r\n"
            "setlocal\r\n"
            f'set "working_directory={portable_working_directory}"\r\n'
            'set "pause_required="\r\n'
            'if not exist "%working_directory%\\." (\r\n'
            '    mkdir "%working_directory%" >nul 2>&1\r\n'
            "    if errorlevel 1 (\r\n"
            "        echo Failed to create your local QATCH user data environment.\r\n"
            '        set "pause_required=1"\r\n'
            "    ) else (\r\n"
            "        echo Your local QATCH user data environment has been created.\r\n"
            '        set "pause_required=1"\r\n'
            "    )\r\n"
            ")\r\n"
            'set "write_test=%working_directory%\\.qatch-write-test-%RANDOM%-%RANDOM%.tmp"\r\n'
            '>"%write_test%" echo write test passed\r\n'
            'if exist "%write_test%" (\r\n'
            '    type "%write_test%"\r\n'
            '    del /q "%write_test%" >nul 2>&1\r\n'
            ") else (\r\n"
            "    echo write test failed\r\n"
            '    set "pause_required=1"\r\n'
            ")\r\n"
            "if defined pause_required pause\r\n"
        )
        with open(script_path, "w", encoding="utf-8", newline="") as script_file:
            script_file.write(script_contents)
        Log.info(f"Installed All Users sign-in script: {script_path}")

    def copy_frozen_installer_to_install_root(self):
        if not getattr(sys, "frozen", False):
            Log.info("Skipping installer copy because this process is not frozen.")
            return

        install_root = (
            self.au_install_root if self.install_type else self.cu_install_root
        )
        installer_path = os.path.join(install_root, INSTALLER_EXECUTABLE_NAME)
        source_path = os.path.abspath(sys.executable)
        if os.path.exists(installer_path) and os.path.samefile(
            source_path, installer_path
        ):
            Log.info(f"Installer is already in its install root: {installer_path}")
            return

        os.makedirs(install_root, exist_ok=True)
        if os.path.exists(installer_path):
            win32api.SetFileAttributes(installer_path, win32con.FILE_ATTRIBUTE_NORMAL)
        shutil.copy2(source_path, installer_path)
        Log.info(f"Copied installer executable to {installer_path}")

    @staticmethod
    def installer_is_running_from_root(install_root):
        if not getattr(sys, "frozen", False):
            return False
        installed_path = os.path.join(install_root, INSTALLER_EXECUTABLE_NAME)
        try:
            return os.path.samefile(sys.executable, installed_path)
        except OSError:
            return os.path.normcase(
                os.path.abspath(sys.executable)
            ) == os.path.normcase(os.path.abspath(installed_path))

    @staticmethod
    def remove_install_root_contents_except_deferred_files(install_root):
        deferred_paths = {
            os.path.normcase(
                os.path.abspath(os.path.join(install_root, INSTALLER_EXECUTABLE_NAME))
            ),
            os.path.normcase(
                os.path.abspath(os.path.join(install_root, "QatchInstaller.log"))
            ),
        }
        failed_paths = []

        try:
            entries = os.listdir(install_root)
        except OSError:
            Log.exception(f"Could not list install-root contents: {install_root}")
            return [install_root]

        for name in entries:
            path = os.path.join(install_root, name)
            if os.path.normcase(os.path.abspath(path)) in deferred_paths:
                if os.path.lexists(path):
                    Log.info(f"Deferring removal of in-use installer file: {path}")
                continue

            try:
                if os.path.islink(path):
                    os.remove(path)
                else:
                    win32api.SetFileAttributes(path, win32con.FILE_ATTRIBUTE_NORMAL)
                    if os.path.isdir(path):
                        QatchInstaller.recursive_remove(path)
                    else:
                        os.remove(path)
            except (OSError, win32api.error):
                Log.exception(f"Could not remove install-root entry: {path}")

            if os.path.lexists(path):
                failed_paths.append(path)
                Log.error(f"Install-root entry remains after uninstall: {path}")

        return failed_paths

    @staticmethod
    def schedule_install_root_cleanup(install_root, parent_process_id=None):
        powershell_path = os.path.join(
            os.environ.get("SystemRoot", r"C:\Windows"),
            "System32",
            "WindowsPowerShell",
            "v1.0",
            "powershell.exe",
        )
        if not os.path.isfile(powershell_path):
            raise FileNotFoundError(
                f"Could not locate PowerShell for deferred cleanup: {powershell_path}"
            )

        cleanup_script = """param(
    [string]$ProcessIds,
    [string]$InstallRoot,
    [string]$InstallerPath,
    [string]$InstallerLogPath,
    [string]$CleanupLogPath
)
$ErrorActionPreference = 'Stop'
try {
    foreach ($processIdText in $ProcessIds.Split(',')) {
        $processId = 0
        if ([int]::TryParse($processIdText, [ref]$processId)) {
            Wait-Process -Id $processId -ErrorAction SilentlyContinue
        }
    }
    Start-Sleep -Milliseconds 500
    foreach ($path in @($InstallerPath, $InstallerLogPath)) {
        if (Test-Path -LiteralPath $path) {
            Remove-Item -LiteralPath $path -Force -ErrorAction Stop
        }
    }
    if (Test-Path -LiteralPath $InstallRoot) {
        Remove-Item -LiteralPath $InstallRoot -Force -ErrorAction Stop
    }
    Remove-Item -LiteralPath $PSCommandPath -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $CleanupLogPath -Force -ErrorAction SilentlyContinue
} catch {
    $_ | Out-File -LiteralPath $CleanupLogPath -Encoding utf8 -Append
    throw
}
"""
        script_fd, script_path = tempfile.mkstemp(
            prefix="qatch-uninstall-", suffix=".ps1"
        )
        log_fd, cleanup_log_path = tempfile.mkstemp(
            prefix="qatch-uninstall-", suffix=".log"
        )
        os.close(log_fd)

        try:
            with os.fdopen(script_fd, "w", encoding="utf-8", newline="") as script_file:
                script_file.write(cleanup_script)
            process_ids = [os.getpid()]
            if parent_process_id is not None:
                process_ids.append(parent_process_id)
            subprocess.Popen(
                [
                    powershell_path,
                    "-NoProfile",
                    "-NonInteractive",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-WindowStyle",
                    "Hidden",
                    "-File",
                    script_path,
                    ",".join(str(process_id) for process_id in process_ids),
                    install_root,
                    os.path.join(install_root, INSTALLER_EXECUTABLE_NAME),
                    os.path.join(install_root, "QatchInstaller.log"),
                    cleanup_log_path,
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        except OSError:
            for path in (script_path, cleanup_log_path):
                if os.path.exists(path):
                    os.remove(path)
            raise

    def remove_all_users_logon_script(self):
        script_path = self.all_users_logon_script_path()
        if os.path.exists(script_path):
            os.remove(script_path)
            Log.info(f"Removed All Users sign-in script: {script_path}")

    def choose_installation_action(self):
        dialog = QtWidgets.QMessageBox(self)
        dialog.setWindowIcon(QtGui.QIcon(install_icon))
        dialog.setWindowTitle("QATCH nanovisQ Installation Wizard")
        dialog.setIcon(QtWidgets.QMessageBox.Question)
        dialog.setText("<b>What would you like to do?</b>")
        dialog.setInformativeText("Choose how you would like to proceed.")
        install = dialog.addButton("Install", QtWidgets.QMessageBox.AcceptRole)
        modify = dialog.addButton("Modify", QtWidgets.QMessageBox.ActionRole)
        remove = dialog.addButton("Remove", QtWidgets.QMessageBox.RejectRole)
        dialog.addButton(QtWidgets.QMessageBox.Cancel)
        dialog.setDefaultButton(install)
        dialog.exec_()

        clicked = dialog.clickedButton()
        if clicked == install:
            return "Install"
        if clicked == modify:
            return "Modify"
        if clicked == remove:
            return "Remove"
        return None

    def show_installation_settings(
        self,
        on_modify: bool = False,
        bundle_path: Optional[str] = None,
        defer_elevation: bool = False,
    ):
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowIcon(QtGui.QIcon(install_icon))
        dialog.setWindowTitle("QATCH nanovisQ | Installation Settings")

        layout = QtWidgets.QVBoxLayout(dialog)
        form = QtWidgets.QFormLayout()
        layout.addLayout(form)

        install_for = QtWidgets.QComboBox(dialog)
        install_for.addItems(["Current User", "All Users"])
        install_for.setCurrentIndex(self.install_type)
        install_for.currentIndexChanged.connect(
            lambda: self.change_install_type(install_for, form)
        )
        form.addRow("Install for:", install_for)

        folder_paths = []

        def add_directory_setting(label, initial_path, read_only=False):
            row = QtWidgets.QWidget(dialog)
            row.setSizePolicy(
                QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred
            )
            row_layout = QtWidgets.QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            path = QtWidgets.QLineEdit(initial_path, row)
            path.setMinimumWidth(500)
            path.setReadOnly(read_only)
            browse = QtWidgets.QPushButton("Browse...", row)
            browse.clicked.connect(
                lambda: self.browse_for_directory(
                    dialog, path, label, label == "User data directory"
                )
            )
            browse.setDisabled(read_only)
            row_layout.addWidget(path)
            row_layout.addWidget(browse)
            form.addRow(label + ":", row)
            folder_paths.append(path)

        add_directory_setting(
            "Installation directory", self.cu_install_root, read_only=True
        )
        add_directory_setting("User data directory", self.logged_data_path)
        add_directory_setting("Temporary data directory", self.app_data_path)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel,
            parent=dialog,
        )
        self.ok_button = buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok)
        self.ok_button.setText("Install")
        if install_for.currentIndex():
            shield_icon = QApplication.style().standardIcon(
                QtWidgets.QStyle.StandardPixmap.SP_VistaShield
            )
            self.ok_button.setIcon(shield_icon)

        def accept_install_settings():
            logged_data_path = self.ensure_logged_data_directory(
                dialog, folder_paths[1].text()
            )
            if logged_data_path is None:
                return
            folder_paths[1].setText(logged_data_path)
            dialog.accept()

        buttons.accepted.connect(accept_install_settings)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        self.change_install_type(install_for, form)
        dialog.resize(max(dialog.sizeHint().width(), 900), dialog.sizeHint().height())
        dialog.exec_()

        if dialog.result() == QtWidgets.QDialog.Accepted:

            install_type_changed = install_for.currentIndex() != self.install_type
            self.install_type = install_for.currentIndex()
            self.logged_data_path = folder_paths[1].text()
            self.app_data_path = folder_paths[2].text()
            needs_elevation = self.install_type == 1 and not self.is_running_as_admin()
            if needs_elevation:
                if defer_elevation:
                    return True
                self.launch_elevated_install(
                    install=not on_modify or install_type_changed,
                    bundle_path=bundle_path,
                )
                return False

            self.save_install_preferences()
            if on_modify and install_type_changed:
                self.install_offline(search_for_bundles=True, skip_settings=True)

            return True
        return False

    @staticmethod
    def is_running_as_admin():
        return bool(ctypes.windll.shell32.IsUserAnAdmin())

    @staticmethod
    def portable_preference_path(path):
        expanded_path = os.path.abspath(os.path.expandvars(path))
        normalized_path = os.path.normcase(expanded_path)

        for variable in (
            "LOCALAPPDATA",
            "APPDATA",
            "USERPROFILE",
            "PROGRAMFILES",
            "PROGRAMDATA",
        ):
            variable_path = os.environ.get(variable)
            if not variable_path:
                continue
            absolute_variable_path = os.path.abspath(variable_path)
            normalized_variable_path = os.path.normcase(absolute_variable_path)
            if normalized_path == normalized_variable_path:
                suffix = ""
            elif normalized_path.startswith(normalized_variable_path + os.path.sep):
                suffix = expanded_path[len(absolute_variable_path) :]
            else:
                continue
            return f"%{variable}%{suffix}"

        return expanded_path

    def get_portable_working_directory(self):
        if elevated_install_settings is not None:
            logged_data_path = elevated_install_settings["preferences"]["logged_data"]
        else:
            logged_data_path = self.portable_preference_path(self.logged_data_path)
        if (
            os.path.basename(os.path.normpath(logged_data_path)).casefold()
            != LOGGED_DATA_DIRECTORY_NAME
        ):
            raise ValueError(
                f"User data directory must end with "
                f"'{LOGGED_DATA_DIRECTORY_NAME}': {logged_data_path}"
            )
        return logged_data_path

    @staticmethod
    def _paths_overlap(first_path, second_path):
        resolved_paths = [
            os.path.normcase(
                os.path.realpath(os.path.abspath(os.path.expandvars(path)))
            )
            for path in (first_path, second_path)
        ]
        try:
            common_path = os.path.commonpath(resolved_paths)
            return common_path in resolved_paths
        except ValueError:
            return False

    def save_install_preferences(self, preferences=None):
        install_root = (
            self.au_install_root if self.install_type else self.cu_install_root
        )
        preferences_path = os.path.join(install_root, "install-preferences.json")
        if preferences is None:
            preferences = {
                "temp_data": self.portable_preference_path(self.app_data_path),
                "logged_data": self.portable_preference_path(self.logged_data_path),
            }
        os.makedirs(install_root, exist_ok=True)
        with open(preferences_path, "w") as preferences_file:
            json.dump(preferences, preferences_file, indent=4)
            preferences_file.write("\n")
        Log.info(f"Saved installation preferences to {preferences_path}")

    def launch_elevated_install(self, install, bundle_path: Optional[str] = None):
        try:
            settings = {
                "install_type": self.install_type,
                "logged_data": self.logged_data_path,
                "temp_data": self.app_data_path,
                "preferences": {
                    "temp_data": self.portable_preference_path(self.app_data_path),
                    "logged_data": self.portable_preference_path(self.logged_data_path),
                },
                "install": install,
                "bundle_path": bundle_path,
            }
            arguments = []
            if not getattr(sys, "frozen", False):
                arguments.append(os.path.abspath(sys.argv[0]))
            arguments.extend((ELEVATED_INSTALL_FLAG, json.dumps(settings)))

            self.elevated_process = ElevatedProcessMonitor(
                arguments, callback=self.on_elevated_process_finished, parent=self
            )

        except Exception as e:
            Log.error(
                f"Could not restart installer with administrator privileges "
                f"(ElevatedProcessMonitor returned {e})."
            )
            QtWidgets.QMessageBox.warning(
                self,
                "QATCH nanovisQ | Administrator privileges required",
                "Administrator privileges were not granted. No installation "
                "settings were applied.",
            )
            return False

        Log.info("Restarted installer with administrator privileges.")
        self.relaunch_started = True
        return True

    def launch_elevated_uninstall(self, uninstall_settings):
        try:
            arguments = []
            if not getattr(sys, "frozen", False):
                arguments.append(os.path.abspath(sys.argv[0]))
            arguments.extend((ELEVATED_UNINSTALL_FLAG, json.dumps(uninstall_settings)))

            self.elevated_process = ElevatedProcessMonitor(
                arguments, callback=self.on_elevated_process_finished, parent=self
            )

        except Exception as e:
            Log.error(
                f"Could not restart installer with administrator privileges "
                f"(ElevatedProcessMonitor returned {e})."
            )
            QtWidgets.QMessageBox.warning(
                self,
                "QATCH nanovisQ | Administrator privileges required",
                "Administrator privileges were not granted. The uninstall "
                "could not continue.",
            )
            return False

        Log.info("Restarted installer with administrator privileges.")
        self.relaunch_started = True
        return True

    def on_elevated_process_finished(self, exit_code):
        Log.debug(f"Elevated process finished: {exit_code}")
        if exit_code != 0:
            self.show_exception(f"Installer Exit Code {exit_code} != 0")
        self.relaunch_finished = True

    def change_install_type(
        self, install_widget: QtWidgets.QComboBox, form_widget: QtWidgets.QFormLayout
    ):

        # 0 = Current User, 1 = All Users
        install_type = install_widget.currentIndex()
        install_at_widget = form_widget.itemAt(3).widget().children()[1]
        logged_data_widget = form_widget.itemAt(5).widget().children()[1]
        app_data_widget = form_widget.itemAt(7).widget().children()[1]

        if install_type == 0:
            # Current User set
            install_at_widget.setText(
                os.path.join(os.path.expandvars("%USERPROFILE%"), "QATCH nanovisQ")
            )
            current_app_data_path = os.path.normcase(
                os.path.normpath(app_data_widget.text())
            )
            all_users_app_data_paths = {
                os.path.normcase(
                    os.path.normpath(
                        os.path.join(
                            os.path.expandvars("%PROGRAMDATA%"),
                            "QATCH",
                            "nanovisQ",
                        )
                    )
                ),
                os.path.normcase(
                    os.path.normpath(
                        os.path.join(
                            os.path.expandvars("%APPDATA%"),
                            "QATCH",
                            "nanovisQ",
                        )
                    )
                ),
            }
            if current_app_data_path in all_users_app_data_paths:
                app_data_widget.setText(
                    os.path.join(
                        os.path.expandvars("%LOCALAPPDATA%"), "QATCH", "nanovisQ"
                    )
                )

        if install_type == 1:
            # All Users set
            install_at_widget.setText(
                os.path.join(os.path.expandvars("%PROGRAMFILES%"), "QATCH nanovisQ")
            )
            current_app_data_path = os.path.normcase(
                os.path.normpath(app_data_widget.text())
            )
            current_user_app_data_path = os.path.normcase(
                os.path.normpath(
                    os.path.join(
                        os.path.expandvars("%LOCALAPPDATA%"),
                        "QATCH",
                        "nanovisQ",
                    )
                )
            )
            if current_app_data_path == current_user_app_data_path:
                app_data_widget.setText(
                    os.path.join(
                        os.path.expandvars("%PROGRAMDATA%"), "QATCH", "nanovisQ"
                    )
                )

        if self.ok_button:
            if install_type:  # all users
                shield_icon = QApplication.style().standardIcon(
                    QtWidgets.QStyle.StandardPixmap.SP_VistaShield
                )
                self.ok_button.setIcon(shield_icon)
            else:
                self.ok_button.setIcon(QtGui.QIcon())

    def ensure_logged_data_directory(self, parent, path):
        path = path.strip()
        if not path:
            QtWidgets.QMessageBox.warning(
                parent,
                "QATCH nanovisQ | User data directory",
                "Please select a folder for user data.",
            )
            return None

        if (
            os.path.basename(os.path.normpath(path)).casefold()
            == LOGGED_DATA_DIRECTORY_NAME
        ):
            return path

        appended_path = os.path.join(path, LOGGED_DATA_DIRECTORY_NAME)
        answer = QtWidgets.QMessageBox.question(
            parent,
            "QATCH nanovisQ | User data directory",
            "The user data folder must end with "
            f"'{LOGGED_DATA_DIRECTORY_NAME}'.\n\n"
            f"Selected folder:\n{path}\n\n"
            f"Append '{LOGGED_DATA_DIRECTORY_NAME}' automatically?\n"
            f"Result:\n{appended_path}\n\n"
            "If you choose No, select a different folder.",
            buttons=QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            defaultButton=QtWidgets.QMessageBox.Yes,
        )
        if answer == QtWidgets.QMessageBox.Yes:
            return appended_path
        return None

    def browse_for_directory(
        self, parent, path_input, label, require_logged_data_directory=False
    ):
        selected_path = QtWidgets.QFileDialog.getExistingDirectory(
            parent, f"Select {label}", path_input.text()
        )
        if selected_path:
            if require_logged_data_directory:
                selected_path = self.ensure_logged_data_directory(parent, selected_path)
                if selected_path is None:
                    return
            path_input.setText(selected_path)

    def on_request_response(self, response):
        if self.worker._cancel:
            response.close()
            self.on_request_cancelled()
            return
        self.response = response
        self.worker_finished = True

    def on_request_cancelled(self):
        self.response = None
        self.request_cancelled = True
        self.worker_finished = True

    def _get_request_response(self, **kwargs) -> requests.Response:
        self.response = None
        self.exception = None
        self.request_cancelled = False
        kwargs.setdefault("timeout", (10, 30))
        self.worker = RequestWorker(**kwargs)
        self.worker.finished.connect(self.on_request_response)
        self.worker.cancelled.connect(self.on_request_cancelled)
        self.worker.exception.connect(self.show_exception)
        self.worker.progress.connect(self.on_request_progress)

        self.worker_finished = False
        self.worker.start()
        while not self.worker_finished:
            QApplication.processEvents()
        self.worker.wait()

        if self.request_cancelled:
            raise UserWarning(False)
        if self.exception is not None:
            raise requests.RequestException(self.exception)
        if self.response is None:
            raise requests.RequestException("Request finished without a response.")
        return self.response

    def on_request_progress(self, message, percentage):
        self.progressBar.setLabelText(message)
        if 0 <= percentage <= 100:
            self.progressBar.setRange(0, 100)
            self.progressBar.setValue(percentage)
        else:
            self.progressBar.setRange(0, 0)
            self.progressBar.setValue(0)

    def on_download_finished(self, status, error_message):
        self.download_status = status
        if status == "failed":
            self.show_exception(error_message)
        self.progressBar.reset()

    def on_launcher_finish(self, success, pid):
        Log.info(f"PID: {pid}")
        self.app_pid = pid
        self.worker_finished = True
        if success and pid > 0:
            self.is_finished = True  # wait in run() for main app to close
        else:
            Log.error(
                "Process either failed to launch, or returned an invalid process handle."
            )
            self.show_exception("Failed to launch application.")

    def create_current_user_environment(self):

        ### create application data directory
        os.makedirs(self.app_data_path, exist_ok=True)

        ### move favicon.ico to data path
        app_data_icon = os.path.join(self.app_data_path, "favicon.ico")
        iconresc = app_data_icon.replace("\\", "/")
        shutil.copy(bundled_icon, app_data_icon)

        ### create software directory in user's home path
        os.makedirs(self.cu_install_root, exist_ok=True)

        try:
            # specify software path as normal to write desktop.ini file (if exists)
            win32api.SetFileAttributes(
                self.cu_install_root, win32con.FILE_ATTRIBUTE_NORMAL
            )

            ### create desktop.ini for custom icon
            with open(self.cu_ini_file, "w") as dini:
                dini.write("[.ShellClassInfo]\n")
                dini.write(f"IconResource={iconresc},0")

            ### specify path as read-only to tell windows to read desktop.ini file
            win32api.SetFileAttributes(
                self.cu_install_root, win32con.FILE_ATTRIBUTE_READONLY
            )

        except Exception as e:
            Log.error(
                "ERROR: Unable to create desktop.ini file and set a custom folder icon."
            )
            Log.error("Error Reason: {e}")

    def create_all_users_environment(self):

        ### create application data directory
        os.makedirs(self.app_data_path, exist_ok=True)

        acl_result = subprocess.run(
            [
                "icacls",
                self.app_data_path,
                "/grant",
                "*S-1-5-32-545:(OI)(CI)M",
                "/T",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        if acl_result.returncode:
            detail = acl_result.stderr.strip() or (
                f"icacls exited with code {acl_result.returncode}"
            )
            raise RuntimeError(
                "Could not grant standard-user write access to the All Users "
                f"application data folder: {detail}"
            )
        Log.info(
            "Granted standard users modify access to the All Users application data folder."
        )

        ### move favicon.ico to data path
        app_data_icon = os.path.join(self.app_data_path, "favicon.ico")
        iconresc = app_data_icon.replace("\\", "/")
        shutil.copy(bundled_icon, app_data_icon)

        ### create software directory in user's home path
        os.makedirs(self.au_install_root, exist_ok=True)

        try:
            # specify software path as normal to write desktop.ini file (if exists)
            win32api.SetFileAttributes(
                self.au_install_root, win32con.FILE_ATTRIBUTE_NORMAL
            )

            ### create desktop.ini for custom icon
            with open(self.au_ini_file, "w") as dini:
                dini.write("[.ShellClassInfo]\n")
                dini.write(f"IconResource={iconresc},0")

            ### specify path as read-only to tell windows to read desktop.ini file
            win32api.SetFileAttributes(
                self.au_install_root, win32con.FILE_ATTRIBUTE_READONLY
            )

        except Exception as e:
            Log.error(
                "ERROR: Unable to create desktop.ini file and set a custom folder icon."
            )
            Log.error("Error Reason: {e}")

    def install_online(self, skip_settings: bool = False):

        # if not skip_settings:
        #     if not self.show_installation_settings():
        #         return  # user cancel

        # if self.install_type:
        #     self.create_all_users_environment()
        # else:
        #     self.create_current_user_environment()

        # Flag to skip offline install step if online step fails or is canceled.
        run_offline_installer = True
        selected_bundle_path = None

        def abort_no_eligible_releases():
            self.progressBar.reset()
            QtWidgets.QMessageBox.warning(
                self,
                "QATCH nanovisQ | Install",
                "No eligible releases are available.",
            )
            raise UserWarning(False)

        try:
            GIT_ROOT = "https://github.com/QATCH-Technologies/nanovisQ/releases"
            SHOW_BETA = False

            # Create progress dialog for version query progress
            self.progressBar = QtWidgets.QProgressDialog(
                f"QATCH nanovisQ", "Cancel", 0, 100, self
            )
            self.progressBar.setWindowIcon(QtGui.QIcon(install_icon))
            self.progressBar.setWindowTitle(f"Download QATCH nanovisQ software")
            self.progressBar.setWindowFlag(QtCore.Qt.WindowContextHelpButtonHint, False)
            self.progressBar.setWindowFlag(QtCore.Qt.WindowStaysOnTopHint, True)
            # self.progressBar.setWindowFlag(QtCore.Qt.Dialog, True)
            # self.progressBar.setCancelButton(None)
            self.progressBar.canceled.disconnect()
            self.progressBar.canceled.connect(self.download_cancel)
            self.progressBar.setFixedSize(
                int(self.progressBar.width() * 1.5),
                int(self.progressBar.height() * 1.1),
            )
            self.progressBar.show()

            response = self._get_request_response(
                url=f"{GIT_ROOT}/latest", allow_redirects=True
            )
            response.raise_for_status()

            latest_tag = None
            if response.history:
                latest_tag = response.url.split("/")[-1]
                Log.debug(f"Latest tag: {latest_tag}")
            else:
                raise requests.HTTPError("No redirect where one was expected.")

            releases = None
            latest_pre_release = False
            if latest_tag and latest_tag.startswith("v"):
                # Get the list of tags available for the latest release
                response = self._get_request_response(
                    url=f"{GIT_ROOT}/download/{latest_tag}/tags.txt"
                )
                response.raise_for_status()

                releases = response.content.decode().splitlines()
                releases.reverse()

                if not SHOW_BETA:
                    for tag in releases.copy():
                        if tag.find("r") == -1 or not tag.startswith("v"):
                            releases.remove(tag)

                if not releases:
                    abort_no_eligible_releases()

                # Get the list of targets available for the latest release
                response = self._get_request_response(
                    url=f"{GIT_ROOT}/download/{releases[0]}/targets.csv"
                )
                response.raise_for_status()

                if response.content.decode().strip().upper() != "ALL":
                    Log.debug(
                        f'Disabling tag "{releases[0]}" in available releases. Not available to all targets.'
                    )
                    if len(releases) == 1:
                        abort_no_eligible_releases()
                    latest_pre_release = True
            else:
                raise requests.HTTPError("Latest tag is not a valid version.")

            # Hide progress dialog for version query progress
            self.progressBar.reset()

            selected_version = None
            if releases and len(releases):
                Log.debug(f"Found releases: {releases}")
                pre_release_label = " (pre-release)"
                latest_label = " (latest)"
                k = 0
                if latest_pre_release:
                    releases[k] += pre_release_label
                    k += 1
                releases[k] += latest_label

                self.setWindowIcon(QtGui.QIcon(install_icon))
                self.setWindowTitle("QATCH nanovisQ | Install Version")
                self.setText("Select a software version to install:")
                self.setIcon(QtWidgets.QMessageBox.Question)
                self.setStandardButtons(
                    QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No
                )
                button1 = self.button(QtWidgets.QMessageBox.Yes)
                button1.setText("Install")
                button2 = self.button(QtWidgets.QMessageBox.No)
                button2.setText("Cancel")
                self.setDefaultButton(QtWidgets.QMessageBox.Yes)
                self.comboBox = QtWidgets.QComboBox(None)
                self.comboBox.addItems(releases)
                if latest_pre_release:
                    c_model = self.comboBox.model()
                    c_item = c_model.item(0)
                    c_item.setFlags(c_item.flags() & ~QtCore.Qt.ItemIsEnabled)
                self.comboBox.setCurrentIndex(k)
                self.layout().addWidget(
                    self.comboBox, 1, 2, 1, 1
                )  # widget, row, col, rowSpan, colSpan
                self.exec_()  # wait for user interaction

                # remove custom combobox widget from layout
                selected_version = self.comboBox.currentText().replace(latest_label, "")
                widgetAt = self.findChild(QtWidgets.QComboBox)
                self.comboBox.hide()
                self.layout().removeWidget(widgetAt)
                widgetAt.deleteLater()

                if self.clickedButton() != button1:
                    Log.warning("User canceled or did not make a selection.")

                    # box = QtWidgets.QMessageBox(None)
                    self.setIcon(QtWidgets.QMessageBox.Critical)
                    self.setWindowIcon(QtGui.QIcon(install_icon))
                    self.setWindowTitle("QATCH nanovisQ | Abort")
                    self.setText("User canceled install. Install aborted.")
                    self.setDetailedText(log_stream.getvalue())
                    self.setStandardButtons(QtWidgets.QMessageBox.Ok)
                    self.exec_()

                    raise UserWarning(False)  # skip download and install
                else:
                    Log.info(f"Selected version to install: {selected_version}")
            else:
                raise requests.HTTPError("No valid releases found on server.")

            # Show progress dialog for download progress
            self.progressBar.show()

            if selected_version:
                # Download bundle to CWD
                response = self._get_request_response(
                    url=f"{GIT_ROOT}/download/{selected_version}/nanovisQ_SW_{selected_version}_exe.zip",
                    stream=True,
                )
                response.raise_for_status()

                file_local = os.path.join(
                    os.getcwd(), f"nanovisQ_SW_{selected_version}_exe.zip"
                )
                selected_bundle_path = file_local
                size = int(response.headers["Content-Length"])
                if os.path.exists(file_local):
                    # Check if the file size matches; if so, ask if they want to download again.
                    if os.path.getsize(file_local) == size:
                        Log.debug(
                            f"Software bundle {selected_version} is already downloaded."
                        )
                        # Hide progress dialog for version query progress
                        self.progressBar.reset()
                        ans = QtWidgets.QMessageBox.question(
                            None,
                            "QATCH nanovisQ | Re-Download",
                            f"This software version is already downloaded:\n{selected_version}\n\nDo you want to download it again?",
                            buttons=QtWidgets.QMessageBox.Yes
                            | QtWidgets.QMessageBox.No
                            | QtWidgets.QMessageBox.Cancel,
                            defaultButton=QtWidgets.QMessageBox.No,
                        )
                        if ans == QtWidgets.QMessageBox.Yes:
                            Log.debug(
                                "User wants to download the software bundle again."
                            )
                            pass  # continue to delete and re-download file
                        if ans == QtWidgets.QMessageBox.No:
                            Log.debug("User wants to use the existing software bundle.")
                            raise UserWarning(
                                True
                            )  # skip download, continue to offline installer
                        if ans == QtWidgets.QMessageBox.Cancel:
                            Log.debug(
                                "User wants to cancel the download and install entirely."
                            )

                            # box = QtWidgets.QMessageBox(None)
                            self.setIcon(QtWidgets.QMessageBox.Critical)
                            self.setWindowIcon(QtGui.QIcon(install_icon))
                            self.setWindowTitle("QATCH nanovisQ | Abort")
                            self.setText("User canceled download. Install aborted.")
                            self.setDetailedText(log_stream.getvalue())
                            self.setStandardButtons(QtWidgets.QMessageBox.Ok)
                            self.exec_()

                            raise UserWarning(False)  # skip download and install
                    self.progressBar.show()

                self.worker = RequestWorker(response=response, file_local=file_local)
                self.download_status = None
                self.worker.download_finished.connect(self.on_download_finished)
                self.worker.progress.connect(self.on_request_progress)

                self.worker.start()
                self.progressBar.exec_()  # wait here until finished downloading

                if self.download_status == "cancelled":
                    Log.debug("User hit cancel on the download progress bar.")

                    # box = QtWidgets.QMessageBox(None)
                    self.setIcon(QtWidgets.QMessageBox.Critical)
                    self.setWindowIcon(QtGui.QIcon(install_icon))
                    self.setWindowTitle("QATCH nanovisQ | Abort")
                    self.setText("User canceled download. Install aborted.")
                    self.setDetailedText(log_stream.getvalue())
                    self.setStandardButtons(QtWidgets.QMessageBox.Ok)
                    self.exec_()

                    raise UserWarning(False)  # skip download and install
                if self.download_status == "failed":
                    run_offline_installer = False
                elif self.download_status != "success":
                    Log.error("Download worker ended without a terminal result.")
                    self.show_exception(
                        "Download did not complete successfully. Install aborted."
                    )
                    run_offline_installer = False
            else:
                raise requests.HTTPError("Selected version to install not specified.")

        except requests.RequestException as http:
            Log.error(f"Requests error: {http}")
            run_offline_installer = False

        except UserWarning as w:
            pass  # user hit cancel (or skipped re-download of existing bundle)
            run_offline_installer = w.args[0]

        finally:
            # Hide progress bar
            self.progressBar.reset()

        # Call offline installer to install downloaded bundle
        if run_offline_installer:
            if selected_bundle_path is None:
                raise RuntimeError(
                    "Online install selected no bundle path. Install aborted."
                )
            self.install_offline(
                search_for_bundles=False,
                skip_settings=False,
                bundle_path=selected_bundle_path,
            )

    def install_offline(
        self,
        search_for_bundles: bool = False,
        skip_settings: bool = False,
        bundle_path: Optional[str] = None,
    ):

        # if not skip_settings:
        #     if not self.show_installation_settings():
        #         return  # user cancel

        # if self.install_type:
        #     self.create_all_users_environment()
        # else:
        #     self.create_current_user_environment()

        copy_src = os.getcwd()
        bundle_filename = None
        found = False

        if bundle_path is not None:
            copy_src = os.path.abspath(bundle_path)
            bundle_filename = os.path.basename(copy_src)
            if (
                os.path.isfile(copy_src)
                and bundle_filename.find("nanovisQ") >= 0
                and bundle_filename.endswith("_exe.zip")
            ):
                found = True
        elif search_for_bundles:
            most_recent = 0
            for file in os.listdir(copy_src):
                if (
                    os.path.isfile(file)
                    and file.find("nanovisQ") >= 0
                    and file.endswith("_exe.zip")
                ):
                    modified_at = os.path.getmtime(file)
                    if modified_at > most_recent:
                        most_recent = modified_at
                        copy_src = os.path.join(os.getcwd(), file)
                        bundle_filename = file
                        found = True

        if not found and bundle_path is None:
            fname = QtWidgets.QFileDialog.getOpenFileName(
                None,
                "Select QATCH software ZIP package...",
                copy_src,
                "Zip files (*.zip)",
            )
            fullfile = os.path.abspath(
                fname[0]
            )  # drop file filter and format slashes to system standard
            file = os.path.basename(fullfile)  # just the filename, no path
            if (
                os.path.isfile(fullfile)
                and file.find("nanovisQ") >= 0
                and file.endswith("_exe.zip")
            ):
                copy_src = fullfile  # already conformed to abspath() format
                bundle_filename = file
                found = True

        if not found:
            # box = QtWidgets.QMessageBox(None)
            self.setIcon(QtWidgets.QMessageBox.Critical)
            self.setWindowIcon(QtGui.QIcon(install_icon))
            if bundle_path is not None:
                Log.error(f"Selected software bundle is unavailable: {bundle_path}")
                self.setWindowTitle("QATCH nanovisQ | Selected Bundle Unavailable")
                self.setText(
                    "The selected software bundle is unavailable. Install aborted."
                )
                self.setDetailedText(
                    "The selected ZIP is no longer available or is not a valid "
                    f'nanovisQ bundle: "{bundle_path}"'
                )
            else:
                Log.error("No software bundle found. Cannot install.")
                self.setWindowTitle("QATCH nanovisQ | No Build Found")
                self.setText("No software bundle found. Cannot install.")
                self.setDetailedText(
                    'Could not find a valid ZIP file containing "nanovisQ" in the filename. Please try again.'
                )
            self.setStandardButtons(QtWidgets.QMessageBox.Ok)
            self.exec_()

            return

        if not skip_settings:
            if not self.show_installation_settings(
                bundle_path=copy_src, defer_elevation=True
            ):
                return  # user cancel

        copy_root = self.au_install_root if self.install_type else self.cu_install_root
        version = bundle_filename[:-4]
        copy_dst = os.path.join(copy_root, version)

        proceed = False
        if elevated_install_settings is None:
            if os.path.exists(copy_dst):
                ans = QtWidgets.QMessageBox.question(
                    None,
                    "QATCH nanovisQ | Re-Install",
                    f"This software version is already installed:\n{version}\n\nDo you want to re-install it?",
                    buttons=QtWidgets.QMessageBox.Yes
                    | QtWidgets.QMessageBox.No
                    | QtWidgets.QMessageBox.Cancel,
                    defaultButton=QtWidgets.QMessageBox.No,
                )
            else:
                ans = QtWidgets.QMessageBox.question(
                    None,
                    "QATCH nanovisQ | Install",
                    f"The following software version is ready to install:\n{version}\n\nDo you want to install it?",
                    buttons=QtWidgets.QMessageBox.Yes
                    | QtWidgets.QMessageBox.No
                    | QtWidgets.QMessageBox.Cancel,
                    defaultButton=QtWidgets.QMessageBox.Yes,
                )

            if ans == QtWidgets.QMessageBox.Yes:
                proceed = True

            if ans == QtWidgets.QMessageBox.No:
                Log.warning("User declined install.")

                # box = QtWidgets.QMessageBox(None)
                self.setIcon(QtWidgets.QMessageBox.Critical)
                self.setWindowIcon(QtGui.QIcon(install_icon))
                self.setWindowTitle("QATCH nanovisQ | Abort")
                self.setText("User declined install. Install aborted.")
                self.setDetailedText(log_stream.getvalue())
                self.setStandardButtons(QtWidgets.QMessageBox.Ok)
                self.exec_()

            if ans == QtWidgets.QMessageBox.Cancel:
                Log.warning("User aborted install.")

                # box = QtWidgets.QMessageBox(None)
                self.setIcon(QtWidgets.QMessageBox.Critical)
                self.setWindowIcon(QtGui.QIcon(install_icon))
                self.setWindowTitle("QATCH nanovisQ | Abort")
                self.setText("User aborted install. Install aborted.")
                self.setDetailedText(log_stream.getvalue())
                self.setStandardButtons(QtWidgets.QMessageBox.Ok)
                self.exec_()

            if not proceed:
                return
        else:
            proceed = True  # silent admin install

        if self.install_type == 1 and not self.is_running_as_admin():
            if not self.launch_elevated_install(install=True, bundle_path=copy_src):
                return
            return

        if self.install_type:
            self.create_all_users_environment()
        else:
            self.create_current_user_environment()

        ## START OF WORKER TASK ###

        self.progressBar = QtWidgets.QProgressDialog(
            f"QATCH nanovisQ", "Cancel", 0, 100, self
        )
        self.progressBar.setWindowIcon(QtGui.QIcon(install_icon))
        self.progressBar.setWindowTitle(f"Installing {version}")
        self.progressBar.setWindowFlag(QtCore.Qt.WindowContextHelpButtonHint, False)
        self.progressBar.setWindowFlag(QtCore.Qt.WindowStaysOnTopHint, True)
        # self.progressBar.setWindowFlag(QtCore.Qt.Dialog, True)
        # self.progressBar.setCancelButton(None)
        self.progressBar.canceled.disconnect()
        self.progressBar.canceled.connect(self.install_cancel)
        self.progressBar.setFixedSize(
            int(self.progressBar.width() * 1.5), int(self.progressBar.height() * 1.1)
        )
        # self.progressBar.show()

        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.update_progress)
        self.timer.setInterval(50)  # set in update_progress
        self.timer.start()

        self.worker = InstallWorker(proceed, copy_src, copy_dst)
        self.worker.finished.connect(self.on_install_worker_finished)
        self.worker.exception.connect(self.show_exception)
        self.worker.progress.connect(self.update_progress)

        self.worker.start()
        self.progressBar.exec_()  # wait here until finished installing

        # self.setWindowFlag(QtCore.Qt.WindowStaysOnTopHint, True)
        if self.worker._cancel:
            self.setIcon(QtWidgets.QMessageBox.Information)
            self.setWindowIcon(QtGui.QIcon(install_icon))
            self.setWindowTitle("QATCH nanovisQ | Canceled")
            self.setText("Installation canceled.")
            self.setDetailedText("")
            self.setStandardButtons(QtWidgets.QMessageBox.Ok)
            self.exec_()

    def download_cancel(self):
        self.update_progress("Canceling installation...", 99)
        cancelButton = self.progressBar.findChild(QtWidgets.QPushButton)
        cancelButton.setEnabled(False)
        self.worker.cancel()

    def install_cancel(self):
        self.update_progress("Canceling installation...", 99)
        cancelButton = self.progressBar.findChild(QtWidgets.QPushButton)
        cancelButton.setEnabled(False)
        self.worker.cancel()

    def show_exception(self, except_str: str = None):
        self.exception = except_str
        self.worker_finished = True

        box = QtWidgets.QMessageBox(None)
        box.setIcon(QtWidgets.QMessageBox.Critical)
        box.setWindowIcon(QtGui.QIcon(install_icon))
        box.setWindowTitle("QATCH nanovisQ | Unhandled Exception")
        box.setText(
            "<b>An unhandled exception has occurred during execution:</b><br/>"
            + f"{except_str}<br/><br/>"
            + "See details for more information."
        )
        box.setDetailedText(log_stream.getvalue())
        box.setStandardButtons(QtWidgets.QMessageBox.Ok)
        box.exec_()

    def on_install_worker_finished(self):
        self.timer.stop()
        self.progressBar.reset()
        self.worker.wait()
        try:
            Log.info("Install worker finished; running post-install checks.")
            self.post_install_check()
        except Exception as error:
            Log.exception("Post-install checks failed.")
            self.show_exception(f"Post-install checks failed: {error}")
        finally:
            self.close()
            self.worker.deleteLater()

    def post_install_check(self):

        success = self.worker.success
        copy_dst = self.worker.copy_dst
        version = os.path.split(copy_dst)[1]
        destination_exists = os.path.exists(copy_dst)
        Log.info(
            f"Post-install check reached: success={success}, "
            f"destination_exists={destination_exists}."
        )

        if success and destination_exists:  # and log_stream.getvalue() == "":
            self.copy_frozen_installer_to_install_root()
            if self.install_type == 1:
                self.install_all_users_logon_script()

            QtWidgets.QMessageBox.information(
                None,
                "QATCH nanovisQ | Install",
                "Installer was successful.",
                buttons=QtWidgets.QMessageBox.Ok,
            )
            # "Installer was successful.\n\nWould you like to launch it now?",
            # buttons=QtWidgets.QMessageBox.Yes|QtWidgets.QMessageBox.No)

            desktop = None
            userdir = os.path.expanduser("~")
            option1 = os.path.join(userdir, "Desktop")
            option2 = os.path.join(userdir, "OneDrive", "Desktop")
            if elevated_install_settings is not None:
                desktop = r"C:\Users\Public\Desktop"
            elif os.path.exists(option1):
                desktop = option1
            elif os.path.exists(option2):
                desktop = option2
            else:
                Log.warning(
                    "Unable to find desktop shortcut. Attempting 'launch.bat' launcher."
                )
            launcher = os.path.join(copy_dst, "launch.bat")
            if desktop == None:
                if not os.path.exists(launcher):
                    launcher = os.path.join(copy_dst, "QATCH nanovisQ.lnk")
                if not os.path.exists(launcher):
                    launcher = os.path.join(copy_dst, "QATCH nanovisQ.exe")
                Log.info("Launching application...")
                os.startfile(
                    launcher,
                    cwd=copy_dst,
                )
            else:
                _cu_install_root = os.path.join(copy_dst, "QATCH nanovisQ.exe")
                linkpath = os.path.join(desktop, "QATCH nanovisQ.lnk")
                shell = win32com.client.Dispatch("WScript.Shell")
                shortcut = shell.CreateShortCut(linkpath)
                shortcut.TargetPath = _cu_install_root
                shortcut.Arguments = (
                    ""  # explicity remove '-m QATCH' if upgrading PY install to EXE
                )
                shortcut.Description = version  # "(C) QATCH Technologies LLC"
                shortcut.IconLocation = f"{_cu_install_root},0"
                portable_working_directory = self.get_portable_working_directory()
                expanded_working_directory = os.path.expandvars(
                    portable_working_directory
                )
                if expanded_working_directory.startswith("%USERPROFILE%"):
                    raise EnvironmentError(
                        "The USERPROFILE environment variable is not set."
                    )
                os.makedirs(
                    expanded_working_directory, exist_ok=True
                )  # must be expanded first
                shortcut.WorkingDirectory = portable_working_directory
                shortcut.save()  # create shortcut link
                shutil.copy(linkpath, copy_dst)  # copy to local build directory too
                os.remove(launcher)  # delete launch.bat
                Log.info(f"Shortcut working directory: {portable_working_directory}")
                if elevated_install_settings is not None:
                    Log.info("Showing elevated-install desktop launch instructions.")
                    QtWidgets.QMessageBox.information(
                        None,
                        "QATCH nanovisQ | Launch",
                        "Use the desktop link to launch the application.",
                    )
                elif (
                    QtWidgets.QMessageBox.question(
                        None,
                        "QATCH nanovisQ | Launch",
                        "Would you like to launch the new version now?",
                        buttons=QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                        defaultButton=QtWidgets.QMessageBox.Yes,
                    )
                    == QtWidgets.QMessageBox.Yes
                ):
                    Log.info("Launching application...")
                    pb = QtWidgets.QProgressDialog(
                        os.path.basename(copy_dst), None, 0, 100, self
                    )
                    pb.setWindowIcon(QtGui.QIcon(install_icon))
                    pb.setWindowTitle(
                        f"Launching {os.path.basename(copy_dst).replace('QATCH', '')}...               "
                    )
                    pb.setWindowFlag(QtCore.Qt.WindowContextHelpButtonHint, False)
                    pb.setWindowFlag(QtCore.Qt.WindowCloseButtonHint, False)
                    pb.setWindowFlag(QtCore.Qt.WindowStaysOnTopHint, True)
                    pb.setCancelButton(None)
                    pb.canceled.disconnect()
                    pb.setFixedSize(
                        int(pb.width() * 1.5), int(pb.height() * 1.1)
                    )  # QApplication.style().pixelMetric(QtWidgets.QStyle.PM_TitleBarHeight))
                    pb.show()
                    pb.setRange(0, 0)
                    # os.startfile(_cu_install_root, cwd=shortcut.WorkingDirectory,)
                    self.launcher = LaunchWorker(
                        filepath=_cu_install_root,
                        cwd=shortcut.WorkingDirectory,
                    )
                    self.launcher.finished.connect(self.on_launcher_finish)
                    self.launcher.finished.connect(self.launcher.deleteLater)
                    self.launcher.exception.connect(self.show_exception)
                    # self.launcher.progress.connect(self.on_request_progress)

                    self.worker_finished = False
                    self.elapsed_timer.restart()
                    while self.elapsed_timer.elapsed() < 3000:
                        # wait at least 3 seconds to avoid quick window flashes
                        QApplication.processEvents()
                    self.launcher.start()
                    while not self.worker_finished:
                        # wait here until thread finished
                        QApplication.processEvents()
                    # os.startfile(_cu_install_root, cwd=shortcut.WorkingDirectory,)
                    # # CREATE_NEW_PROCESS_GROUP prevents it from being killed with parent
                    # DETACHED_PROCESS = 0x00000008
                    # CREATE_NEW_PROCESS_GROUP = 0x00000200
                    # # CREATE_NO_WINDOW = 0x08000000
                    # import subprocess
                    # subprocess.Popen(
                    #     f'START "" /D "{shortcut.WorkingDirectory}" "{_cu_install_root}"', shell=True,
                    #     creationflags=CREATE_NEW_PROCESS_GROUP | DETACHED_PROCESS | subprocess.CREATE_BREAKAWAY_FROM_JOB | subprocess.CREATE_NEW_CONSOLE)
                    # QtCore.QProcess.startDetached(os.path.normpath(_cu_install_root), [], os.path.normpath(shortcut.WorkingDirectory))
                    # def launch_detached(filepath, working_dir=None):
                    #     import ctypes
                    #     if working_dir is None:
                    #         working_dir = os.path.dirname(filepath)

                    #     # ShellExecuteW - more detached than CreateProcess
                    #     result = ctypes.windll.shell32.ShellExecuteW(
                    #         None,           # hwnd
                    #         "open",         # operation
                    #         filepath,       # file
                    #         None,           # parameters
                    #         working_dir,    # directory
                    #         1               # SW_SHOWNORMAL
                    #     )
                    #     return result > 32  # Success if > 32
                    # def launch_detached(filepath, working_dir=None):
                    #     if working_dir is None:
                    #         working_dir = os.path.dirname(os.path.abspath(filepath))

                    #     # Normalize paths
                    #     filepath = os.path.normpath(filepath)
                    #     working_dir = os.path.normpath(working_dir)

                    #     success, pid = QtCore.QProcess.startDetached(filepath, [], working_dir)
                    #     Log.info(f"PID: {pid}")
                    #     self.app_pid = pid
                    #     return success and pid > 0
                    # launch_detached(_cu_install_root, shortcut.WorkingDirectory)
                    # self.elapsed_timer.restart()
                    # while self.elapsed_timer.elapsed() < 3000:
                    #     # wait at least 3 seconds to avoid quick window flashes
                    #     QApplication.processEvents()
                    # self.launcher.start()
                    # while not self.launcher.isRunning():
                    #     # wait here until thread starts
                    #     QApplication.processEvents()
                    # while not self.launcher.isFinished():
                    #     # wait here until thread finished
                    #     QApplication.processEvents()
                    pb.reset()
                    # os._exit(0) # app.quit() # stop installer on app launch
                    # self.is_finished = True
                else:
                    QtWidgets.QMessageBox.information(
                        None,
                        "QATCH nanovisQ | Launch",
                        "Use the desktop link to launch the software when ready.",
                        buttons=QtWidgets.QMessageBox.Ok,
                    )

        else:
            # box = QtWidgets.QMessageBox(None)
            self.setIcon(QtWidgets.QMessageBox.Critical)
            self.setWindowTitle("QATCH nanovisQ | Install Error")
            self.setText(
                "Installer was not successful.\nSee details for more information."
            )
            self.setDetailedText(log_stream.getvalue())
            self.setStandardButtons(QtWidgets.QMessageBox.Ok)
            self.exec_()
            # QtWidgets.QMessageBox.critical(None,
            #                                "QATCH nanovisQ | Install Error",
            #                                "Installer was not successful.\nSee details for warning(s)/error(s).",
            #                                buttons=QtWidgets.QMessageBox.Ok)
            # QtWidgets.QMessageBox.critical(None,
            #                                "QATCH nanovisQ | Warnings and Errors",
            #                                log_stream.getvalue(),
            #                                buttons=QtWidgets.QMessageBox.Ok)

        Log.info("Install finished.")

        if elevated_install_settings is not None:
            os._exit(0)

    def update_progress(self, label_str: str = None, progress_pct: int = None):

        need_repaint = False
        progress_max = self.progressBar.maximum()
        if label_str != None and self.worker._cancel == False:
            need_repaint = True
            self.progressBar.setLabelText(label_str)
        if progress_pct != None:
            need_repaint = True
            self.progressBar.setValue(progress_pct)
        if not hasattr(self, "elapsed_timer"):
            # Create the timer and start it immediately
            self.elapsed_timer = QtCore.QElapsedTimer()
            self.elapsed_timer.start()
        elif self.elapsed_timer.elapsed() > self.COPY_PROGRESS_DELAY:
            current_progress = self.progressBar.value()
            if current_progress <= self.COPY_PROGRESS_LIMIT:
                next_progress = min(current_progress + 1, self.COPY_PROGRESS_LIMIT)
            elif current_progress < progress_max - 1:
                next_progress = current_progress + 1
            else:
                next_progress = current_progress
            if next_progress != current_progress:
                self.progressBar.setValue(next_progress)
                need_repaint = True

        if self.progressBar.value() == progress_max - 1:
            slow_progress_timer = getattr(self, "slow_progress_timer", None)
            if slow_progress_timer is None:
                self.slow_progress_timer = QtCore.QElapsedTimer()
                self.slow_progress_timer.start()
            elif (
                slow_progress_timer.elapsed() >= self.SLOW_PROGRESS_WARNING_MS
                and self.progressBar.labelText()
                != "This is taking longer than usual..."
            ):
                self.progressBar.setLabelText("This is taking longer than usual...")
                need_repaint = True
        else:
            self.slow_progress_timer = None

        if need_repaint:
            self.elapsed_timer.restart()
            self.progressBar.repaint()

    @staticmethod
    def recursive_remove(folder):

        try:
            folders = []
            for root, dirs, files in os.walk(folder):
                for name in files:
                    Log.info(f"Remove file: {os.path.join(root, name)}")
                    os.remove(os.path.join(root, name))
                for name in dirs:
                    folders.append(os.path.join(root, name))
            for name in folders:
                # removedirs handles nested directories
                has_descendants = any(
                    candidate.startswith(name + os.sep) for candidate in folders
                )
                if has_descendants:
                    Log.debug(f"Skip folder: {name} - it will be deleted later")
                else:
                    Log.info(f"Remove folder: {name}")
                    try:
                        os.removedirs(name)
                    except Exception as e:
                        Log.error(f"Error removing folder: {name}")
                        Log.error(f"Error Details: {e}")
            if os.path.exists(folder):
                Log.info(f"Remove folder: {folder}")
                try:
                    os.removedirs(folder)
                except Exception as e:
                    Log.error(f"Error removing folder: {folder}")
                    Log.error(f"Error Details: {e}")

        except Exception as e:
            # Log.error("An unhandled exception occurred:")
            # Log.error(f"{e.__class__.__name__}: {e}")

            limit = None
            t, v, tb = sys.exc_info()
            from traceback import format_tb

            a_list = ["Traceback (most recent call last):"]
            a_list = a_list + format_tb(tb, limit)
            a_list.append(f"{t.__name__}: {str(v)}")
            for line in a_list:
                Log.error(line)

    def uninstall(self, elevated_settings=None):
        elevated_uninstall = elevated_settings is not None
        parent_process_id = None
        if elevated_uninstall:
            parent_process_id = elevated_settings.get("parent_process_id")
            if parent_process_id is not None and (
                isinstance(parent_process_id, bool)
                or not isinstance(parent_process_id, int)
                or parent_process_id <= 0
            ):
                raise ValueError("Invalid parent process ID.")
            for setting_name, attribute_name in (
                ("current_user_root", "cu_install_root"),
                ("all_users_root", "au_install_root"),
            ):
                root = os.path.abspath(elevated_settings[setting_name])
                if os.path.basename(root).casefold() != "qatch nanovisq":
                    raise ValueError(f"Invalid uninstall root: {root}")
                setattr(self, attribute_name, root)
            profiles_root = os.path.dirname(
                os.path.abspath(os.path.expandvars("%PUBLIC%"))
            )
            current_user_profile = os.path.dirname(self.cu_install_root)
            profile_parent = os.path.normcase(os.path.dirname(current_user_profile))
            expected_profiles_root = os.path.normcase(profiles_root)
            if profile_parent != expected_profiles_root:
                raise ValueError(
                    f"Invalid current-user uninstall root: {self.cu_install_root}"
                )
            if os.path.normcase(self.au_install_root) != os.path.normcase(
                os.path.abspath(
                    os.path.join(
                        os.path.expandvars("%PROGRAMFILES%"),
                        "QATCH nanovisQ",
                    )
                )
            ):
                raise ValueError(
                    f"Invalid all-users uninstall root: {self.au_install_root}"
                )
            self.app_data_path = elevated_settings["app_data_path"]
            self.logged_data_path = elevated_settings["logged_data_path"]
            uninstall_data = elevated_settings["uninstall_data"]
            if not isinstance(uninstall_data, bool):
                raise ValueError("Invalid application-data uninstall setting.")
            selected_version = elevated_settings.get("selected_version")
            selected_version_path = elevated_settings.get("selected_version_path")
        else:
            selected_version = None
            selected_version_path = None

        installed_version_paths = self.get_installed_version_paths()
        installed_versions = list(installed_version_paths)
        uninstall_failed_paths = []
        deferred_install_root_cleanup = []
        number_of_builds_installed = len(installed_versions)
        au_versions_installed = any(
            ["(All Users)" in ver for ver in installed_versions]
        )
        Log.info(f"Number of builds found: {number_of_builds_installed}")
        Log.info(f"Admin rights needed: {au_versions_installed}")

        ask_for_specific_version = selected_version is not None
        if not elevated_uninstall and number_of_builds_installed > 1:
            ans = QtWidgets.QMessageBox.question(
                None,
                "QATCH nanovisQ | Uninstall All",
                "<b>Would you like to delete all installed versions?</b><br/>"
                + "If you only want to uninstall a single version, select 'No'.<br/><br/>"
                + f"'Yes': All <b>{number_of_builds_installed}</b> installed versions will be uninstalled.<br/>"
                + "'No': You will be prompted which version to uninstall.",
                buttons=QtWidgets.QMessageBox.Yes
                | QtWidgets.QMessageBox.No
                | QtWidgets.QMessageBox.Cancel,
                defaultButton=QtWidgets.QMessageBox.No,
            )
            if ans == QtWidgets.QMessageBox.Yes:
                if au_versions_installed:
                    Log.warning(
                        'Elevation is required to uninstall "All Users" versions.'
                    )
            if ans == QtWidgets.QMessageBox.No:
                ask_for_specific_version = True
            if ans == QtWidgets.QMessageBox.Cancel:
                Log.warning("Uninstall canceled. No changes were made.")

                # box = QtWidgets.QMessageBox(None)
                self.setIcon(QtWidgets.QMessageBox.Critical)
                self.setWindowIcon(QtGui.QIcon(install_icon))
                self.setWindowTitle("QATCH nanovisQ | Abort")
                self.setText("User canceled uninstall. Uninstall aborted.")
                self.setDetailedText(log_stream.getvalue())
                self.setStandardButtons(QtWidgets.QMessageBox.Ok)
                self.exec_()

                return

        if ask_for_specific_version and elevated_uninstall:
            selected_path = os.path.abspath(selected_version_path)
            valid_roots = {
                os.path.normcase(os.path.abspath(self.cu_install_root)),
                os.path.normcase(os.path.abspath(self.au_install_root)),
            }
            if os.path.normcase(os.path.dirname(selected_path)) not in valid_roots:
                raise ValueError(
                    f"Selected version is outside the uninstall roots: {selected_path}"
                )
            expected_version_name = selected_version.split(" (", 1)[0]
            if os.path.basename(selected_path) != expected_version_name:
                raise ValueError(
                    f"Selected version path does not match {selected_version}."
                )
            _cu_install_root = selected_path
            if selected_version not in installed_versions and os.path.isdir(
                selected_path
            ):
                installed_versions.append(selected_version)
            ans = QtWidgets.QMessageBox.No
        elif ask_for_specific_version:

            def is_all_users_version(index):
                admin = "(All Users)" in self.comboBox.currentText()
                if admin:
                    shield_icon = QApplication.style().standardIcon(
                        QtWidgets.QStyle.StandardPixmap.SP_VistaShield
                    )
                    button1.setIcon(shield_icon)
                else:
                    button1.setIcon(QtGui.QIcon())

            # box = QtWidgets.QMessageBox(None)
            self.setWindowIcon(QtGui.QIcon(install_icon))
            self.setWindowTitle("QATCH nanovisQ | Uninstall Version")
            self.setText("Select a software version to uninstall:")
            self.setIcon(QtWidgets.QMessageBox.Question)
            self.setStandardButtons(
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No
            )
            button1 = self.button(QtWidgets.QMessageBox.Yes)
            button1.setText("Uninstall")
            button2 = self.button(QtWidgets.QMessageBox.No)
            button2.setText("Cancel")
            self.setDefaultButton(QtWidgets.QMessageBox.Yes)
            self.comboBox = QtWidgets.QComboBox(None)
            self.comboBox.addItems(installed_versions)
            self.comboBox.setCurrentIndex(0)
            self.comboBox.currentIndexChanged.connect(is_all_users_version)
            self.layout().addWidget(
                self.comboBox, 1, 2, 1, 1
            )  # widget, row, col, rowSpan, colSpan
            self.exec_()  # wait for user interaction

            # remove custom combobox widget from layout
            selected_version = self.comboBox.currentText()
            widgetAt = self.findChild(QtWidgets.QComboBox)
            self.comboBox.hide()
            self.layout().removeWidget(widgetAt)
            widgetAt.deleteLater()

            if self.clickedButton() != button1:
                Log.warning("User canceled or did not make a selection.")

                # box = QtWidgets.QMessageBox(None)
                self.setIcon(QtWidgets.QMessageBox.Critical)
                self.setWindowIcon(QtGui.QIcon(install_icon))
                self.setWindowTitle("QATCH nanovisQ | Abort")
                self.setText("User canceled uninstall. Uninstall aborted.")
                self.setDetailedText(log_stream.getvalue())
                self.setStandardButtons(QtWidgets.QMessageBox.Ok)
                self.exec_()

                return
            else:
                Log.info(f"Selected version to uninstall: {selected_version}")
                if "(All Users)" in selected_version:
                    _cu_install_root = os.path.join(
                        self.au_install_root, selected_version.split()[0]
                    )
                else:
                    _cu_install_root = os.path.join(
                        self.cu_install_root, selected_version
                    )

            ans = (
                QtWidgets.QMessageBox.No
            )  # do not uninstall data if only uninstalling single version
        else:
            _cu_install_root = self.cu_install_root

            if not elevated_uninstall:
                ans = QtWidgets.QMessageBox.question(
                    None,
                    "QATCH nanovisQ | Uninstall",
                    "<b>Would you like to delete all application data too?</b><br/>"
                    + "If you plan to re-install, you probably want to select 'No'.<br/><br/>"
                    + "This data includes any user profiles, configs, and/or saved preferences.<br/>"
                    + "This data does <B>NOT</B> include any previously logged data or results.",
                    buttons=QtWidgets.QMessageBox.Yes
                    | QtWidgets.QMessageBox.No
                    | QtWidgets.QMessageBox.Cancel,
                    defaultButton=QtWidgets.QMessageBox.No,
                )

        if not elevated_uninstall:
            if ans == QtWidgets.QMessageBox.Yes:
                uninstall_data = True
            if ans == QtWidgets.QMessageBox.No:
                uninstall_data = False
            if ans == QtWidgets.QMessageBox.Cancel:
                Log.warning("Uninstall canceled. No changes were made.")

                # box = QtWidgets.QMessageBox(None)
                self.setIcon(QtWidgets.QMessageBox.Critical)
                self.setWindowIcon(QtGui.QIcon(install_icon))
                self.setWindowTitle("QATCH nanovisQ | Abort")
                self.setText("User canceled uninstall. Uninstall aborted.")
                self.setDetailedText(log_stream.getvalue())
                self.setStandardButtons(QtWidgets.QMessageBox.Ok)
                self.exec_()
                return

            self.setWindowIcon(QtGui.QIcon(install_icon))
            self.setWindowTitle("QATCH nanovisQ | Confirm Uninstall")
            if ask_for_specific_version:
                self.setText(
                    f"Are you sure you want to uninstall version:\n{selected_version}?"
                )
            elif number_of_builds_installed == 1:
                self.setText(
                    f"Are you sure you want to uninstall version:\n{installed_versions[0]}?"
                )
            else:
                self.setText(
                    f"Are you sure you want to uninstall {number_of_builds_installed} versions:\n"
                    + "\n".join(installed_versions)
                    + "?"
                )
            self.setIcon(QtWidgets.QMessageBox.Question)
            self.setStandardButtons(
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No
            )
            self.setDefaultButton(QtWidgets.QMessageBox.Yes)
            uninstall_confirmed = self.button(QtWidgets.QMessageBox.Yes)
            self.exec_()

            if self.clickedButton() != uninstall_confirmed:
                Log.warning(
                    "User did not consent to confirmation request. No changes made."
                )

                # box = QtWidgets.QMessageBox(None)
                self.setIcon(QtWidgets.QMessageBox.Critical)
                self.setWindowIcon(QtGui.QIcon(install_icon))
                self.setWindowTitle("QATCH nanovisQ | Abort")
                self.setText("User canceled uninstall. Uninstall aborted.")
                self.setDetailedText(log_stream.getvalue())
                self.setStandardButtons(QtWidgets.QMessageBox.Ok)
                self.exec_()

                return

        uninstalling_all_users_version = (
            ask_for_specific_version
            and selected_version is not None
            and "(All Users)" in selected_version
        ) or (not ask_for_specific_version and au_versions_installed)

        try:
            # Uninstall application data (if exists, and requested)
            if os.path.exists(self.app_data_path):
                if uninstall_data:
                    if QatchInstaller._paths_overlap(
                        self.logged_data_path, self.app_data_path
                    ):
                        uninstall_failed_paths.append(self.app_data_path)
                        Log.warning(
                            "Skipped application-data cleanup because the logged "
                            "data directory overlaps the application-data directory."
                        )
                        QtWidgets.QMessageBox.warning(
                            self,
                            "QATCH nanovisQ | Application Data Retained",
                            "Application-data cleanup was skipped because the logged "
                            "data directory overlaps it. Your logged data has been "
                            "preserved.",
                        )
                    else:
                        QatchInstaller.recursive_remove(self.app_data_path)
                        if os.path.exists(self.app_data_path):
                            uninstall_failed_paths.append(self.app_data_path)
                        Log.info("Uninstalled application data.")
                else:
                    Log.info("Retaining application data, per user request.")
            else:
                Log.warning("No application data found. Nothing to uninstall here.")

            # Uninstall software files (if exists)
            if os.path.exists(self.cu_install_root) or os.path.exists(
                self.au_install_root
            ):
                if not ask_for_specific_version:  # and number_of_builds_installed > 1:
                    if os.path.exists(self.cu_install_root):
                        # specify software path as normal to write desktop.ini file (if exists)
                        win32api.SetFileAttributes(
                            self.cu_install_root, win32con.FILE_ATTRIBUTE_NORMAL
                        )
                    cu_installed_versions = [
                        ver for ver in installed_versions if "(All Users)" not in ver
                    ]
                    if len(cu_installed_versions) > 0:
                        uninstall_failed_paths.extend(
                            self.uninstall_versions_with_progress(
                                self.cu_install_root, cu_installed_versions
                            )
                        )
                    if self.installer_is_running_from_root(self.cu_install_root):
                        deferred_install_root_cleanup.append(self.cu_install_root)
                        uninstall_failed_paths.extend(
                            QatchInstaller.remove_install_root_contents_except_deferred_files(
                                self.cu_install_root
                            )
                        )
                    else:
                        QatchInstaller.recursive_remove(self.cu_install_root)
                        if os.path.exists(self.cu_install_root):
                            uninstall_failed_paths.append(self.cu_install_root)
                    if os.path.exists(self.au_install_root):
                        # specify software path as normal to write desktop.ini file (if exists)
                        win32api.SetFileAttributes(
                            self.au_install_root, win32con.FILE_ATTRIBUTE_NORMAL
                        )
                    au_installed_versions = [
                        ver for ver in installed_versions if "(All Users)" in ver
                    ]
                    if len(au_installed_versions) > 0:
                        uninstall_failed_paths.extend(
                            self.uninstall_versions_with_progress(
                                self.au_install_root, au_installed_versions
                            )
                        )
                    if self.installer_is_running_from_root(self.au_install_root):
                        deferred_install_root_cleanup.append(self.au_install_root)
                        uninstall_failed_paths.extend(
                            QatchInstaller.remove_install_root_contents_except_deferred_files(
                                self.au_install_root
                            )
                        )
                    else:
                        QatchInstaller.recursive_remove(self.au_install_root)
                        if os.path.exists(self.au_install_root):
                            uninstall_failed_paths.append(self.au_install_root)
                else:
                    if os.path.exists(_cu_install_root):
                        # specify software path as normal to write desktop.ini file (if exists)
                        win32api.SetFileAttributes(
                            _cu_install_root, win32con.FILE_ATTRIBUTE_NORMAL
                        )
                        QatchInstaller.recursive_remove(_cu_install_root)
                        if os.path.exists(_cu_install_root):
                            uninstall_failed_paths.append(_cu_install_root)
                Log.info("Uninstalled software files.")
            else:
                Log.warning("No software files found. Nothing to uninstall here.")

            if uninstalling_all_users_version:
                remaining_all_users_versions = any(
                    "(All Users)" in version
                    for version in self.get_installed_version_paths()
                )
                if not remaining_all_users_versions:
                    self.remove_all_users_logon_script()

            for install_root in deferred_install_root_cleanup:
                try:
                    self.schedule_install_root_cleanup(
                        install_root, parent_process_id=parent_process_id
                    )
                except OSError:
                    Log.exception(
                        f"Could not schedule cleanup for {install_root} after "
                        "the running installer exits."
                    )
                    uninstall_failed_paths.append(install_root)
                else:
                    Log.info(
                        f"Scheduled cleanup for {install_root} after the running "
                        "installer exits."
                    )

        except Exception as e:
            if elevated_uninstall:
                raise

            if "Access is denied" in str(e) or True:

                # box = QtWidgets.QMessageBox(None)
                self.setWindowIcon(QtGui.QIcon(install_icon))
                self.setWindowTitle("QATCH nanovisQ | Elevation Required")
                self.setText(
                    "A user with administrative rights is required to fullfill this action."
                )
                self.setIcon(QtWidgets.QMessageBox.Warning)
                self.setStandardButtons(
                    QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No
                )
                button1 = self.button(QtWidgets.QMessageBox.Yes)
                button1.setText("Proceed")
                shield_icon = QApplication.style().standardIcon(
                    QtWidgets.QStyle.StandardPixmap.SP_VistaShield
                )
                button1.setIcon(shield_icon)
                button2 = self.button(QtWidgets.QMessageBox.No)
                button2.setText("Cancel")
                self.setDefaultButton(QtWidgets.QMessageBox.Yes)
                self.exec_()  # wait for user interaction

                if self.clickedButton() == button1:
                    uninstall_settings = {
                        "current_user_root": self.cu_install_root,
                        "all_users_root": self.au_install_root,
                        "app_data_path": self.app_data_path,
                        "logged_data_path": self.logged_data_path,
                        "uninstall_data": uninstall_data,
                        "selected_version": (
                            selected_version if ask_for_specific_version else None
                        ),
                        "selected_version_path": (
                            _cu_install_root if ask_for_specific_version else None
                        ),
                        "parent_process_id": os.getpid(),
                    }
                    self.launch_elevated_uninstall(uninstall_settings)
                    if self.relaunch_started:
                        # Wait for exit, this app will close when child does
                        # See `self.on_elevated_process_finished(exit_code)`
                        while not self.relaunch_finished:
                            QApplication.processEvents()
                        os._exit(0)  # exit app

                else:
                    Log.warning(
                        "User did not consent to elevation request. No changes made."
                    )

                    # box = QtWidgets.QMessageBox(None)
                    self.setIcon(QtWidgets.QMessageBox.Critical)
                    self.setWindowIcon(QtGui.QIcon(install_icon))
                    self.setWindowTitle("QATCH nanovisQ | Abort")
                    self.setText("User canceled uninstall. Uninstall aborted.")
                    self.setDetailedText(log_stream.getvalue())
                    self.setStandardButtons(QtWidgets.QMessageBox.Ok)
                    self.exec_()

                return

        # Update cached version info
        if ask_for_specific_version:
            if selected_version in installed_versions:
                installed_versions.remove(selected_version)
                number_of_builds_installed -= 1
        else:
            installed_versions = []
            number_of_builds_installed = 0

        # Inspect desktop shortcut and update as necessary
        desktop = None
        require_reinstall = False
        try:
            userdir = os.path.expanduser("~")
            option1 = os.path.join(userdir, "Desktop")
            option2 = os.path.join(userdir, "OneDrive", "Desktop")
            if self.is_running_as_admin():
                desktop = r"C:\Users\Public\Desktop"
            elif os.path.exists(option1):
                desktop = option1
            elif os.path.exists(option2):
                desktop = option2
            else:
                Log.warning(
                    "Unable to find desktop shortcut. Please delete manually (if exists)."
                )
            if desktop != None:
                linkpath = os.path.join(desktop, "QATCH nanovisQ.lnk")
                shell = win32com.client.Dispatch("WScript.Shell")
                shortcut = shell.CreateShortCut(linkpath)
                targetpath = shortcut.TargetPath
                target = os.path.dirname(targetpath)
                if os.path.abspath(target) == os.path.abspath(_cu_install_root):
                    # we just uninstalled the active version, remove desktop link
                    Log.info("Removing desktop shortcut for uninstalled version.")
                    os.remove(linkpath)
                    if number_of_builds_installed > 0:
                        Log.info("Please re-install shortcut to restore.")
                        require_reinstall = True
                elif os.path.exists(targetpath):
                    Log.debug(
                        "Leaving desktop shortcut, it's for another (still installed) version."
                    )
                else:
                    # remove desktop link, target path missing
                    Log.info("Removing desktop shortcut. Target path EXE is missing.")
                    os.remove(linkpath)
                    if number_of_builds_installed > 0:
                        Log.info("Please re-install shortcut to restore.")
                        require_reinstall = True
        except:
            require_reinstall = True

        # Re-install desktop shortcut link (if required)
        if require_reinstall:
            Log.debug(
                "Re-installation is required to restore a working desktop shortcut."
            )

            # box = QtWidgets.QMessageBox(None)
            self.setWindowIcon(QtGui.QIcon(install_icon))
            self.setWindowTitle("QATCH nanovisQ | Restore Shortcut")
            self.setText("Which version should the desktop shortcut launch?")
            self.setIcon(QtWidgets.QMessageBox.Question)
            self.setStandardButtons(
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No
            )
            button1 = self.button(QtWidgets.QMessageBox.Yes)
            button1.setText("Create")
            button2 = self.button(QtWidgets.QMessageBox.No)
            button2.setText("Skip")
            self.setDefaultButton(QtWidgets.QMessageBox.Yes)
            self.comboBox = QtWidgets.QComboBox(None)
            self.comboBox.addItems(installed_versions)
            self.comboBox.setCurrentIndex(number_of_builds_installed - 1)
            self.layout().addWidget(
                self.comboBox, 1, 2, 1, 1
            )  # widget, row, col, rowSpan, colSpan
            self.exec_()  # wait for user interaction

            # remove custom combobox widget from layout
            selected_version = self.comboBox.currentText()
            widgetAt = self.findChild(QtWidgets.QComboBox)
            self.comboBox.hide()
            self.layout().removeWidget(widgetAt)
            widgetAt.deleteLater()

            if self.clickedButton() != button1:
                Log.debug("User skipped or did not make a selection.")
            else:
                Log.info(f"Selected version for shortcut launch: {selected_version}")
                shortcut_executable_path = os.path.join(
                    installed_version_paths[selected_version],
                    "QATCH nanovisQ.exe",
                )
                shortcut.TargetPath = shortcut_executable_path
                shortcut.Arguments = (
                    ""  # explicity remove '-m QATCH' if upgrading PY install to EXE
                )
                shortcut.Description = selected_version  # f"(C) {date.today().year} QATCH Technologies LLC"
                shortcut.IconLocation = f"{shortcut_executable_path},0"
                shortcut.WorkingDirectory = os.path.join(
                    os.path.dirname(desktop), "Documents", "QATCH nanovisQ"
                )
                shortcut.save()
                Log.info(f"Created desktop link for {selected_version}!")

        remaining_paths = sorted(
            {path for path in uninstall_failed_paths if os.path.exists(path)}
        )
        if not remaining_paths:
            # box = QtWidgets.QMessageBox(None)
            self.setIcon(QtWidgets.QMessageBox.Information)
            self.setWindowIcon(QtGui.QIcon(install_icon))
            self.setWindowTitle("QATCH nanovisQ | Uninstall Error")
            self.setText("Uninstaller was successful.")
            self.setStandardButtons(QtWidgets.QMessageBox.Ok)
            self.exec_()
        else:
            # box = QtWidgets.QMessageBox(None)
            self.setIcon(QtWidgets.QMessageBox.Critical)
            self.setWindowIcon(QtGui.QIcon(install_icon))
            self.setWindowTitle("QATCH nanovisQ | Uninstall Error")
            self.setText(
                "Uninstaller was not successful.\nSome requested paths remain."
            )
            details = log_stream.getvalue().strip()
            remaining_paths_text = "Paths that remain after uninstall:\n" + "\n".join(
                remaining_paths
            )
            if details:
                details += "\n\n"
            self.setDetailedText(details + remaining_paths_text)
            self.setStandardButtons(QtWidgets.QMessageBox.Ok)
            self.exec_()
        # QtWidgets.QMessageBox.information(None,
        #                                   "QATCH nanovisQ | Uninstall Error",
        #                                   "Uninstaller finished.\nSee console output for detail(s).",
        #                                   buttons=QtWidgets.QMessageBox.Ok)

        Log.info("Uninstall finished.")

    def uninstall_versions_with_progress(self, install_root, versions):
        progress = QtWidgets.QProgressDialog(
            "Removing installed versions...", None, 0, len(versions), self
        )
        progress.setWindowIcon(QtGui.QIcon(install_icon))
        progress.setWindowTitle("QATCH nanovisQ | Uninstalling")
        progress.setWindowFlag(QtCore.Qt.WindowContextHelpButtonHint, False)
        progress.setCancelButton(None)
        progress.setMinimumDuration(0)

        worker = UninstallWorker(install_root, versions)

        def update_progress(version, completed):
            progress.setLabelText(f"Removing {version}...")
            progress.setValue(completed)

        worker.progress.connect(update_progress)
        worker.finished.connect(progress.reset)
        worker.start()
        progress.exec_()
        worker.wait()

        for failed_path in worker.failed_paths:
            Log.error(f"Could not completely remove installed version: {failed_path}")
        return worker.failed_paths


class ElevatedProcessMonitor:

    def __init__(self, arguments, callback=None, parent=None):
        self.callback = callback

        SEE_MASK_NOCLOSEPROCESS = 0x00000040

        class SHELLEXECUTEINFO(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.DWORD),
                ("fMask", ctypes.c_ulong),
                ("hwnd", wintypes.HWND),
                ("lpVerb", wintypes.LPCWSTR),
                ("lpFile", wintypes.LPCWSTR),
                ("lpParameters", wintypes.LPCWSTR),
                ("lpDirectory", wintypes.LPCWSTR),
                ("nShow", ctypes.c_int),
                ("hInstApp", wintypes.HINSTANCE),
                ("lpIDList", ctypes.c_void_p),
                ("lpClass", wintypes.LPCWSTR),
                ("hkeyClass", wintypes.HKEY),
                ("dwHotKey", wintypes.DWORD),
                ("hIcon", wintypes.HANDLE),
                ("hProcess", wintypes.HANDLE),
            ]

        self.shell_info = SHELLEXECUTEINFO()
        self.shell_info.cbSize = ctypes.sizeof(SHELLEXECUTEINFO)
        self.shell_info.fMask = SEE_MASK_NOCLOSEPROCESS
        self.shell_info.lpVerb = "runas"
        self.shell_info.lpFile = sys.executable
        self.shell_info.lpParameters = subprocess.list2cmdline(arguments)
        self.shell_info.lpDirectory = os.getcwd()
        self.shell_info.nShow = 1

        shell_execute_ex = ctypes.windll.shell32.ShellExecuteExW
        shell_execute_ex.argtypes = [ctypes.POINTER(SHELLEXECUTEINFO)]
        shell_execute_ex.restype = wintypes.BOOL

        if not shell_execute_ex(ctypes.byref(self.shell_info)):
            raise ctypes.WinError(ctypes.get_last_error())

        self.process_handle = self.shell_info.hProcess

        if not self.process_handle:
            raise RuntimeError("Windows did not return a process handle.")

        self.notifier = QWinEventNotifier(self.process_handle, parent)
        self.notifier.activated.connect(self._process_finished)

    def _process_finished(self, handle):
        self.notifier.setEnabled(False)

        exit_code = wintypes.DWORD()
        ctypes.windll.kernel32.GetExitCodeProcess(
            self.process_handle, ctypes.byref(exit_code)
        )

        ctypes.windll.kernel32.CloseHandle(self.process_handle)
        self.process_handle = None

        self.notifier.deleteLater()
        self.notifier = None

        if self.callback:
            self.callback(exit_code.value)


class RequestWorker(QtCore.QThread):
    finished = QtCore.pyqtSignal(requests.Response)
    cancelled = QtCore.pyqtSignal()
    exception = QtCore.pyqtSignal(str)
    progress = QtCore.pyqtSignal(str, int)
    download_finished = QtCore.pyqtSignal(str, str)

    def __init__(self, **kwargs):
        super().__init__()
        self.kwargs = kwargs

        self.success = False
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def update_progress(self, str, pct):
        self.progress.emit(str, pct)

    @staticmethod
    def _remove_partial_download(path):
        if not path or not os.path.exists(path):
            return None
        try:
            os.remove(path)
        except OSError as error:
            Log.error(f"Could not remove partial download {path}: {error}")
            return str(error)
        return None

    def run(self):
        file_local = self.kwargs.get("file_local")
        partial_file = f"{file_local}.part" if file_local else None
        try:
            if self.kwargs.get("response") and self.kwargs.get("file_local"):
                response: requests.Response = self.kwargs.pop("response")
                file_local: str = self.kwargs.pop("file_local")
                partial_file = f"{file_local}.part"
                last_pct = -1
                size = int(response.headers["Content-Length"])
                with open(partial_file, "wb") as f:
                    Log.debug(f"Writing {partial_file}...")
                    curr_size = 0
                    for chunk in response.iter_content(chunk_size=65536):
                        if self._cancel:
                            break
                        if chunk:
                            f.write(chunk)

                            curr_size += len(chunk)
                            pct = min(99, int(100 * curr_size / size))
                            if pct != last_pct or curr_size == size:
                                status_str = f"Download Progress: {curr_size} / {size} bytes ({pct}%)"
                                Log.debug(status_str)
                                # Update progress dialog for download progress
                                self.update_progress(
                                    status_str[: status_str.rfind(" (")], pct
                                )
                                last_pct = pct
                if self._cancel:
                    Log.warning("User canceled software bundle download.")
                    self.update_progress("Canceling download...", 99)
                    cleanup_error = self._remove_partial_download(partial_file)
                    if cleanup_error:
                        self.download_finished.emit(
                            "failed",
                            f"Download was canceled, but its partial file could not "
                            f"be removed: {cleanup_error}",
                        )
                    else:
                        self.download_finished.emit("cancelled", "")
                else:
                    os.replace(partial_file, file_local)
                    Log.info(f"Downloaded {os.path.basename(file_local)}")
                    self.success = True
                    self.download_finished.emit("success", "")
                # self.finished.emit(response)
            else:
                self.update_progress("Checking online software bundles...", -1)
                response = requests.get(**self.kwargs)
                if self._cancel:
                    response.close()
                    self.cancelled.emit()
                else:
                    self.finished.emit(response)
                self._success = True

        except Exception as e:
            if self._cancel and partial_file is None:
                self.cancelled.emit()
                return

            # Log.error("An unhandled exception occurred:")
            # Log.error(f"{e.__class__.__name__}: {e}")

            limit = None
            t, v, tb = sys.exc_info()
            from traceback import format_tb

            a_list = ["Traceback (most recent call last):"]
            a_list = a_list + format_tb(tb, limit)
            a_list.append(f"{t.__name__}: {str(v)}")
            for line in a_list:
                Log.error(line)

            error_message = f"{t.__name__}: {str(v)}"
            if partial_file is not None:
                cleanup_error = self._remove_partial_download(partial_file)
                if cleanup_error:
                    error_message += (
                        f"\nCould not remove partial download {partial_file}: "
                        f"{cleanup_error}"
                    )
                if self._cancel and not cleanup_error:
                    self.download_finished.emit("cancelled", "")
                else:
                    self.download_finished.emit("failed", error_message)
            else:
                self.exception.emit(error_message)


class InstallWorker(QtCore.QThread):
    finished = QtCore.pyqtSignal()
    exception = QtCore.pyqtSignal(str)
    progress = QtCore.pyqtSignal(str, int)
    # missing = QtCore.pyqtSignal()

    def __init__(self, proceed, copy_src, copy_dst):
        super().__init__()

        self.proceed = proceed
        self.copy_src = copy_src
        self.copy_dst = copy_dst

        self.success = False
        self._cancel = False
        self.staging_dst = None

    def cancel(self):
        self._cancel = True

    def update_progress(self, str, pct):
        self.progress.emit(str, pct)

    @staticmethod
    def _promote_staged_install(staging_path, destination_path):
        destination_parent = os.path.dirname(destination_path)
        backup_container = None
        backup_path = None

        if os.path.exists(destination_path):
            backup_container = tempfile.mkdtemp(
                prefix=".qatch-install-backup-", dir=destination_parent
            )
            backup_path = os.path.join(
                backup_container, os.path.basename(destination_path)
            )
            try:
                os.replace(destination_path, backup_path)
            except OSError:
                try:
                    shutil.rmtree(backup_container)
                except OSError as cleanup_error:
                    Log.warning(
                        f"Could not remove empty install backup folder "
                        f"{backup_container}: {cleanup_error}"
                    )
                raise

        try:
            os.replace(staging_path, destination_path)
        except OSError as promotion_error:
            if backup_path is not None:
                try:
                    os.replace(backup_path, destination_path)
                except OSError as rollback_error:
                    raise RuntimeError(
                        f"Could not promote the verified installation: "
                        f"{promotion_error}. The previous version could not be "
                        f"restored and remains at {backup_path}: {rollback_error}"
                    ) from rollback_error

                try:
                    shutil.rmtree(backup_container)
                except OSError as cleanup_error:
                    Log.warning(
                        f"Could not remove empty install backup folder "
                        f"{backup_container}: {cleanup_error}"
                    )
            raise

        if backup_container is not None:
            try:
                shutil.rmtree(backup_container)
            except OSError as cleanup_error:
                Log.warning(
                    f"New version installed, but the previous version backup "
                    f"could not be removed from {backup_path}: {cleanup_error}"
                )

    def run(self):
        checksum_verified = False
        try:
            proceed = self.proceed
            copy_src = self.copy_src
            copy_dst = self.copy_dst
            working_dst = copy_dst

            self.success = False
            if proceed:
                self.update_progress("Preparing installation...", 1)

                destination_parent = os.path.dirname(copy_dst)
                os.makedirs(destination_parent, exist_ok=True)
                self.staging_dst = tempfile.mkdtemp(
                    prefix=".qatch-install-stage-", dir=destination_parent
                )
                working_dst = self.staging_dst
                Log.debug(
                    f"Extracting from {copy_src} to staging folder {working_dst}..."
                )
                self.update_progress("Copying application files...", 2)
                Log.info("Copying new application files...")
                shutil.unpack_archive(copy_src, working_dst)
                # shutil.copytree(copy_src, copy_dst, dirs_exist_ok=True)

            # abort early if cancel pending
            if self._cancel:
                self.success = False

            # if not errors up to this point
            exe_path = os.path.join(working_dst, "QATCH nanovisQ.exe")
            if proceed and not self._cancel and os.path.exists(exe_path):
                self.update_progress("Verifying application checksum...", 51)
                Log.info("Verifying application checksum...")
                checksum_path = os.path.join(working_dst, "app.checksum")
                if not os.path.exists(checksum_path):
                    self.success = False
                    Log.error("No app.checksum file provided. Unable to verify EXE.")
                    Log.error("The staged version will not be installed.")
                    Log.error("Please contact support if this problem persists.")
                    return
                else:
                    # app.checksum file exists, check it
                    with open(checksum_path, "r") as f:
                        expect_md5 = f.readline().strip()
                    # self.update_progress("Verifying application checksum...", 60)

                    ### PRIMARY METHOD: WORKS, BUT FASTER, MAYBE?
                    if CHECKSUM_METHOD == "certutil":
                        calculated_path = os.path.join(copy_dst, "calc.checksum")
                        os.system(
                            f'certutil -hashfile "{exe_path}" MD5 | find /i /v "md5" | find /i /v "certutil" > "{calculated_path}"'
                        )
                        if os.path.exists(calculated_path):
                            with open(calculated_path, "r") as f:
                                actual_md5 = f.readline().strip()

                    ### ALTERNATIVE METHOD: WORKS, BUT SLOWER, MAYBE?
                    if CHECKSUM_METHOD == "hashlib":
                        exe_size = os.stat(exe_path).st_size
                        # self.update_progress("Verifying application (may take a bit)...", 50)
                        step_size = 50 / (exe_size / 8192)
                        this_step = 0
                        upd_inter = int(
                            1 / step_size
                        )  # update interval (1 update per every 1%)
                        with open(exe_path, "rb", buffering=8192) as f:
                            file_hash = hashlib.md5()
                            while chunk := f.read(8192):
                                this_step += 1
                                if this_step % upd_inter == 1:
                                    percentage = min(
                                        99, 50 + int(step_size * this_step)
                                    )
                                    self.update_progress(
                                        "Verifying application checksum...", percentage
                                    )
                                file_hash.update(chunk)
                            actual_md5 = file_hash.hexdigest()
                        # print(step_size)
                        # print(this_step)

                    Log.debug(f"Expect MD5 = {expect_md5}")
                    Log.debug(f"Actual MD5 = {actual_md5}")
                    if expect_md5 == actual_md5:
                        Log.info("App checksum verified!")
                        os.remove(checksum_path)
                        if CHECKSUM_METHOD == "certutil":
                            os.remove(calculated_path)
                        checksum_verified = True
                    else:
                        self.success = False
                        Log.error("App checksum mismatch!")
                        Log.error("The staged version will not be installed.")
                        Log.error("Please contact support if this problem persists.")
                        return

            missing = False
            if not os.path.exists(exe_path):
                missing = True
                self._cancel = True
                self.success = False
                Log.error(f"Missing file: {exe_path}")
                Log.warning(
                    "Is the application in a subfolder of the bundled ZIP file?"
                )

            if missing:
                raise FileNotFoundError(
                    "The application executable could not be found after unpacking "
                    "bundle. Unable to verify build checksum. Installation failed."
                )
            if self._cancel:
                self.update_progress("Canceling installation...", 99)
                self.update_progress("Install canceled.", 100)
            else:
                if checksum_verified:
                    if self.staging_dst is None:
                        raise RuntimeError(
                            "Verified installation has no staging directory."
                        )
                    self.update_progress("Finalizing installation...", 99)
                    self._promote_staged_install(self.staging_dst, copy_dst)
                    self.success = True
                self.update_progress("Install finished and verified!", 100)

        except Exception as e:
            # Log.error("An unhandled exception occurred:")
            # Log.error(f"{e.__class__.__name__}: {e}")

            limit = None
            t, v, tb = sys.exc_info()
            from traceback import format_tb

            a_list = ["Traceback (most recent call last):"]
            a_list = a_list + format_tb(tb, limit)
            a_list.append(f"{t.__name__}: {str(v)}")
            for line in a_list:
                Log.error(line)

            # show exception message box
            self.exception.emit(f"{t.__name__}: {str(v)}")
        finally:
            if self.staging_dst and os.path.isdir(self.staging_dst):
                try:
                    shutil.rmtree(self.staging_dst)
                except OSError as cleanup_error:
                    Log.error(
                        f"Could not remove install staging folder "
                        f"{self.staging_dst}: {cleanup_error}"
                    )
            self.finished.emit()


class UninstallWorker(QtCore.QThread):
    progress = QtCore.pyqtSignal(str, int)

    def __init__(self, install_root, versions):
        super().__init__()
        self.install_root = install_root
        self.versions = versions
        self.failed_paths = []

    def run(self):
        for completed, version in enumerate(self.versions, start=1):
            version_path = os.path.join(self.install_root, version)
            self.progress.emit(version, completed - 1)
            QatchInstaller.recursive_remove(version_path)
            if os.path.exists(version_path):
                self.failed_paths.append(version_path)
            self.progress.emit(version, completed)


class LaunchWorker(QtCore.QThread):
    finished = QtCore.pyqtSignal(bool, int)
    exception = QtCore.pyqtSignal(str)
    # progress = QtCore.pyqtSignal(str, int)
    # missing = QtCore.pyqtSignal()

    def __init__(self, filepath, cwd):
        super().__init__()
        self.filepath = filepath
        self.cwd = cwd

    # def cancel(self):
    #     self._cancel = True

    # def update_progress(self, str, pct):
    #     self.progress.emit(str, pct)

    def run(self):
        success = False
        pid = 0

        try:
            filepath = self.filepath
            working_dir = self.cwd

            if working_dir is None:
                working_dir = os.path.dirname(os.path.abspath(filepath))

            # Normalize paths
            filepath = os.path.normpath(filepath)
            working_dir = os.path.normpath(working_dir)

            success, pid = QtCore.QProcess.startDetached(filepath, [], working_dir)

            # self.finished.emit(success, pid)
            # Log.info(f"PID: {pid}")
            # self.app_pid = pid
            # return success and pid > 0

        except Exception as e:
            # Log.error("An unhandled exception occurred:")
            # Log.error(f"{e.__class__.__name__}: {e}")

            limit = None
            t, v, tb = sys.exc_info()
            from traceback import format_tb

            a_list = ["Traceback (most recent call last):"]
            a_list = a_list + format_tb(tb, limit)
            a_list.append(f"{t.__name__}: {str(v)}")
            for line in a_list:
                Log.error(line)

            # show exception message box
            self.exception.emit(f"{t.__name__}: {str(v)}")

        self.finished.emit(success, pid)


def exception_handler(exc_type, exc_value, exc_traceback):
    traceback.print_exception(exc_type, exc_value, exc_traceback)

    input("\nPress ENTER to close this window...")


sys.excepthook = exception_handler

if __name__ == "__main__":
    QatchInstaller().run()
