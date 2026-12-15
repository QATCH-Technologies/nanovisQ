import atexit
import datetime as dt
import hashlib

# from QATCH.QModel.QModel import QModelPredict
# import joblib
# from QATCH.QModel.q_data_pipeline import QDataPipeline
import os
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from enum import IntEnum, auto, unique
from io import BytesIO
from time import localtime, monotonic, sleep, strftime
from typing import Any, Callable, Dict, List, Optional, Tuple, Union, cast
from xml.dom import minidom

import numpy as np
import pyqtgraph as pg
import pyzipper
from numpy import loadtxt
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QCompleter
from scipy import interpolate
from scipy.interpolate import interp1d
from scipy.signal import argrelextrema, savgol_filter
from traceback import format_tb

from QATCH.common.architecture import Architecture
from QATCH.common.fileManager import FileManager
from QATCH.common.fileStorage import FileStorage, secure_open
from QATCH.common.logger import Logger as Log
from QATCH.common.userProfiles import UserProfiles, UserRoles
from QATCH.core.constants import Constants
from QATCH.models.ModelData import ModelData
from QATCH.processors.CurveOptimizer import (
    DifferenceFactorOptimizer,
    DropEffectCorrectionV1,
    DropEffectCorrectionV2,
    DropEffectCorrectionV3,
)
# from QATCH.QModel.models.qmodel_v7.v7_yolo import QModelV7
from QATCH.QModel.models.qmodel_onyx.onyx import QModelOnyx
from QATCH.QModel.models.static_v4_fusion.v4_fusion import QModelV4Fusion
from QATCH.QModel.models.v6_yolo.v6_yolo import QModelV6YOLO
from QATCH.ui.popUp import PopUp
from QATCH.ui.runInfo import QueryRunInfo

# from scipy.interpolate import UnivariateSpline # unused
# from scipy.optimize import curve_fit # lazy load
# from scipy.signal import argrelextrema # lazy load
# from scipy.signal import savgol_filter # lazy load

# import matplotlib.backends.backend_pdf # lazy load
# import matplotlib.pyplot as plt # lazy load

TAG = "[Analyze]"

# New method calculates shear-rate and viscosity using instantaneous fill velocities.
USE_NEW_FILL_METHOD = True


@unique
class DataSource(IntEnum):
    """
    Enum representing supported data sources with automatic values (internal only)
    """

    resonance_frequency = auto()
    dissipation = auto()
    difference = auto()


# The raw data source to use for performing the initial fill region portion analysis.
INITIAL_FILL_DATA_SOURCE = DataSource.difference

# A shared thread pool used exclusively for heavy background operations
# (e.g., preloading machine learning models, batch processing file I/O).
# Limiting the max_workers to 4 prevents thread exhaustion and memory bloat,
# while sharing a single executor prevents spawning runaway threads on rapid UI clicks.
_LOAD_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="visq-load")


def _shutdown_executor() -> None:
    """
    Ensures the background executor tears down cleanly when the application exits.

    - wait=False: Prevents the main application thread from hanging indefinitely
                  if a background task is currently stuck or executing.
    - cancel_futures=True: Ensures any pending tasks in the queue that haven't
                           started yet are immediately discarded (Requires Python 3.9+).
    """
    _LOAD_EXECUTOR.shutdown(wait=False, cancel_futures=True)


# Register the cleanup handler to fire automatically upon Python interpreter exit
atexit.register(_shutdown_executor)

_DEV_MODE_TTL_SECONDS = 30.0


###############################################################################
# Elaborate on the raw data gathered from the SerialProcess in parallel timing
###############################################################################
class AnalyzeProcess(QtWidgets.QWidget):
    progressValue = QtCore.pyqtSignal(int)
    progressFormat = QtCore.pyqtSignal(str)
    progressUpdate = QtCore.pyqtSignal()
    v4_predict_progress = QtCore.pyqtSignal(int, str)
    v6_predict_progress = QtCore.pyqtSignal(int, str)
    v7_predict_progress = QtCore.pyqtSignal(int, str)

    @staticmethod
    def Lookup_ST(surfactant, concentration):
        ST1 = 72
        return ST1  # always, not used (calculated during Analyze task)

        if concentration <= 123:  # mg/mL
            return ST1

        # See issue #383: Concentration-Based Surface Tension Correction Formula
        correction = np.polyval([0.0016, 0.8026], concentration)
        return round(ST1 / correction, 1)

        # NOTE: The rest of function is not currently used; returning corrected value above
        if concentration > 2:  # mg/mL
            ST1 = 57.5
        return ST1  # always

        if concentration < 0.01:
            ST1 = 71
        else:
            X1 = np.log10(concentration)
            ST1 = np.polyval([-0.9092, -3.5982, 67], X1)
        X2 = np.log10(surfactant / 125)  # NOTE: np.log10(0) = -INF
        if X2 < -6:
            ST2 = ST1
        elif X2 < -5:
            ST2 = ST1 - 1
        elif -5 <= X2 <= -2.8:
            ST2 = ST1 - np.polyval([11.5, 59.5], X2)
        else:  # X2 > -2.8:
            ST2 = ST1 - 27
        # AnalyzeProcess.Lookup_Table("QATCH/resources/lookup_ST.csv", surfactant, concentration)
        return ST2

    @staticmethod
    def Lookup_CA(surfactant, concentration):
        CA = 55
        if concentration > 10:
            CA = CA - 0
        elif concentration >= 1:
            CA = CA - 0
        # AnalyzeProcess.Lookup_Table("QATCH/resources/lookup_CA.csv", surfactant, concentration)
        return CA

    @staticmethod
    def Lookup_DN(
        surfactant, concentration, stabilizer_type="none", stabilizer_concentration=0
    ):
        stabilizer_offset = 0
        if stabilizer_type == "sucrose":  # expect caller `casefold()` stabilizer type
            stabilizer_offset = 0.13 * stabilizer_concentration
        return 1 + 2.62e-4 * concentration + stabilizer_offset

    @staticmethod
    def Lookup_Table(table_path, surfactant, concentration):
        debug = False
        table = loadtxt(table_path, delimiter="\t")
        log_surfactant = np.log10(surfactant)
        # first row values, without A1 cell (empty)
        pcts = np.log10(table[0][1:])
        cons = table[:, 0][1:]  # first col values, without A1 cell (empty)
        data = table[1:, 1:]  # data, without header row/col (for indexing)
        if debug:
            Log.d(data)

        # find surfactant position in table
        s_idx = [None]
        if surfactant in pcts:
            s_idx = np.where(pcts == log_surfactant)
        elif log_surfactant < pcts[0]:
            s_idx = [0, 1]
        elif log_surfactant > pcts[-1]:
            tmp = len(pcts) - 1
            s_idx = [tmp - 1, tmp]
        else:
            tmp = next(i for i, t in enumerate(pcts) if t > log_surfactant)
            s_idx = [tmp - 1, tmp]
        if debug:
            Log.d(s_idx)

        # find concentration position in table
        c_idx = [None]
        if concentration in cons:
            c_idx = np.where(cons == concentration)
        elif concentration < cons[0]:
            c_idx = [0, 1]
        elif concentration > cons[-1]:
            tmp = len(cons) - 1
            c_idx = [tmp - 1, tmp]
        else:
            tmp = next(i for i, t in enumerate(cons) if t > concentration)
            c_idx = [tmp - 1, tmp]
        if debug:
            Log.d(c_idx)

        ret = 0
        if len(c_idx) == 2 and len(s_idx) == 2:
            # most complex case, extrapolate both ways, then average together
            row1 = data[c_idx[0]]
            if debug:
                Log.d(f"row1 = {row1}")
            s_ratio = (log_surfactant - pcts[s_idx[0]]) / (
                pcts[s_idx[1]] - pcts[s_idx[0]]
            )
            if debug:
                Log.d(f"s_ratio = {s_ratio}")
            val1 = row1[s_idx[0]] + (row1[s_idx[1]] - row1[s_idx[0]]) * s_ratio
            if debug:
                Log.d(f"val1 = {val1}")
            row2 = data[c_idx[1]]
            if debug:
                Log.d(f"row2 = {row2}")
            val2 = row2[s_idx[0]] + (row2[s_idx[1]] - row2[s_idx[0]]) * s_ratio
            if debug:
                Log.d(f"val2 = {val2}")
            c_ratio = (concentration - cons[c_idx[0]]) / (
                cons[c_idx[1]] - cons[c_idx[0]]
            )
            if debug:
                Log.d(f"ratio = {c_ratio}")
            ret1 = val1 + (val2 - val1) * c_ratio
            if debug:
                Log.d(f"ret1 = {ret1}")
            col1 = data[:, s_idx[0]]
            if debug:
                Log.d(f"col1 = {col1}")
            val1 = col1[c_idx[0]] + (col1[c_idx[1]] - col1[c_idx[0]]) * c_ratio
            if debug:
                Log.d(f"val1 = {val1}")
            col2 = data[:, s_idx[1]]
            if debug:
                Log.d(f"col2 = {col2}")
            val2 = col2[c_idx[0]] + (col2[c_idx[1]] - col2[c_idx[0]]) * c_ratio
            if debug:
                Log.d(f"val2 = {val2}")
            ret2 = val1 + (val2 - val1) * s_ratio
            if debug:
                Log.d(f"ret2 = {ret2}")
            ret = (ret1 + ret2) / 2
        if len(c_idx) == 2 and len(s_idx) == 1:
            col = data[:, s_idx]
            if debug:
                Log.d(col)
            ratio = (concentration - cons[c_idx[0]]) / (cons[c_idx[1]] - cons[c_idx[0]])
            if debug:
                Log.d(ratio)
            ret = (col[c_idx[0]] + (col[c_idx[1]] - col[c_idx[0]]) * ratio)[0][0]
        if len(c_idx) == 1 and len(s_idx) == 2:
            row = data[c_idx][0]
            if debug:
                Log.d(row)
            ratio = (log_surfactant - pcts[s_idx[0]]) / (
                pcts[s_idx[1]] - pcts[s_idx[0]]
            )
            if debug:
                Log.d(ratio)
            ret = row[s_idx[0]] + (row[s_idx[1]] - row[s_idx[0]]) * ratio
        if len(c_idx) == 1 and len(s_idx) == 1:
            ret = data[c_idx, s_idx][0][0]

        lookup_type = table_path[table_path.rindex("/") + 1 : -4]
        Log.d(f"{lookup_type}({surfactant:1.3f}, {concentration:3.0f}) = {ret:2.2f}")
        return ret

    @staticmethod
    def Model_Data(data_path):
        val = False
        try:
            with secure_open(data_path, "r", "capture") as f:
                csv_headers = next(f)

                if "Ambient" in csv_headers:
                    csv_cols = (2, 4, 6, 7)
                else:
                    csv_cols = (2, 3, 5, 6)

                data = np.loadtxt(
                    f.readlines(), delimiter=",", skiprows=0, usecols=csv_cols
                )
                relative_time = data[:, 0]
                temperature = data[:, 1]
                resonance_frequency = data[:, 2]
                dissipation = data[:, 3]

                if Constants.ModelData_predict:
                    try:
                        dataModel = ModelData()
                        model_result = dataModel.IdentifyPoints(
                            data_path=data_path,
                            times=relative_time,
                            freq=resonance_frequency,
                            diss=dissipation,
                        )
                        if model_result != -1:
                            val = True

                        return val  # if we got here, skip the rest of this method, return now
                    except:
                        Log.e(
                            "Error modeling data... Using 'tensorflow' as a backup (slow)."
                        )

                if Constants.TensorFlow_predict:
                    # raw data
                    xs = relative_time
                    ys = dissipation

                    t_0p5 = (
                        0
                        if (xs[-1] < 0.5)
                        else next((x for x, t in enumerate(xs) if t > 0.5), 0)
                    )
                    t_1p0 = (
                        100
                        if (len(xs) < 500)
                        else next((x for x, t in enumerate(xs) if t > 1.0), 1)
                    )
                    if t_0p5 == t_1p0:
                        t_1p0 = next(
                            (x for x, t in enumerate(xs) if t > xs[t_1p0] + 0.5),
                            t_1p0 + 1,
                        )

                    # t_1p0, done = QtWidgets.QInputDialog.getDouble(None, 'Input Dialog', 'Confirm rough start index:', value=t_1p0)

                    # new maths for resonance and dissipation (scaled)
                    avg = np.average(resonance_frequency[t_0p5:t_1p0])
                    ys = ys * avg / 2
                    # ys_fit = ys_fit * avg / 2
                    ys = ys - np.amin(ys)
                    # ys_fit = ys_fit - np.amin(ys_fit)
                    ys_freq = avg - resonance_frequency
                    # ys_freq_fit = savgol_filter(ys_freq, smooth_factor, 1)

                    # needed for invert curve detection, but use unfitted curves (raw is fine)
                    ys_fit = ys.copy()
                    ys_freq_fit = ys_freq.copy()

                    baseline = np.average(dissipation[t_0p5:t_1p0])
                    diff_factor = (
                        Constants.default_diff_factor
                    )  # 1.0 if baseline < 50e-6 else 1.5
                    # if hasattr(self, "diff_factor"):
                    #     diff_factor = self.diff_factor
                    ys_diff = (
                        ys_freq - diff_factor * ys
                    )  # NOTE: For temporary testing as of Pi Day 2023! (3 places in this file)

                    # Invert difference curve if drop applied to outlet
                    if np.average(np.abs(ys_freq_fit)) < np.average(
                        np.abs(diff_factor * ys_fit)
                    ) and abs(ys_diff[t_1p0:].min()) > 5 * abs(ys_diff[t_1p0:].max()):
                        Log.w(
                            "Inverting DIFFERENCE curve due to negative initial fill deltas"
                        )
                        ys_diff *= -1

                    # ys_diff_fit = savgol_filter(ys_diff, smooth_factor, 1)
                    Log.d(f"Difference factor: {diff_factor:1.3f}x")

                    # model trained with 1000 points
                    lin_xs = np.linspace(xs[0], xs[-1], 1000)
                    lin_ys = np.interp(lin_xs, xs, ys)
                    lin_ys_freq = np.interp(lin_xs, xs, ys_freq)
                    lin_ys_diff = np.interp(lin_xs, xs, ys_diff)

                    # lazy load tensorflow module
                    # hide info/warning logs from tf
                    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
                    import tensorflow as tf

                    # import tensorflow, load model, and predict good or bad
                    model_path = os.path.join(Architecture.get_path(), "QATCH/models/")
                    time_model = tf.keras.models.load_model(
                        os.path.join(model_path, "time_model")
                    )
                    diss_model = tf.keras.models.load_model(
                        os.path.join(model_path, "diss_model")
                    )
                    freq_model = tf.keras.models.load_model(
                        os.path.join(model_path, "freq_model")
                    )
                    diff_model = tf.keras.models.load_model(
                        os.path.join(model_path, "diff_model")
                    )

                    data_time = lin_xs
                    data_diss = lin_ys
                    data_freq = lin_ys_freq
                    data_diff = lin_ys_diff

                    predict_time = (
                        # max(0, min(1, time_model([data_time]).numpy()[0][0]))
                        0
                    )
                    predict_diss = max(0, min(1, diss_model([data_diss]).numpy()[0][0]))
                    predict_freq = max(0, min(1, freq_model([data_freq]).numpy()[0][0]))
                    predict_diff = max(0, min(1, diff_model([data_diff]).numpy()[0][0]))

                    predictors_count = 3  # ignore time
                    predict_data = (
                        predict_time + predict_diss + predict_freq + predict_diff
                    ) / predictors_count
                    val = max(0, min(1, np.round(predict_data).astype(int)))
        except Exception as e:
            # raise e
            Log.e("ERROR: Model encountered an exception while analyzing run data.")
        return val  # true if good

    def __init__(self, parent=None):
        """
        Initialize the AnalyzeProcess widget and configure its UI, internal state, and background worker.

        This constructor sets up initial analysis state (POI markers, step/zoom state, model placeholders, batch/run tracking), prepares lazy-loaded model placeholders, creates and arranges the complete GUI (toolbars, run/device selectors, model selection, parameter controls, progress bar, plotting widgets, POI step indicators, signature dialog, and results views), wires signal/slot connections used throughout the analysis flow, and prepares the background analysis thread and TableView/plot widgets used by the processing pipeline.

        Parameters:
            parent (QWidget | None): Optional parent widget for the AnalyzeProcess window; used to integrate with the hosting application and to read/write session-related state such as signed user metadata.

        Notes:
        - The constructor performs UI layout, installs event filters, and connects many signals to action handlers (e.g., load_run, getPoints, goBack, action_analyze, onClick) so the widget is immediately interactive after construction.
        - Several predictive/modeling modules are only lazily loaded later (on load_run) and are initialized here as placeholders.
        - A QThread is created for running analyzer tasks; the worker itself is started later when analysis is requested.
        """
        super(AnalyzeProcess, self).__init__(None)
        self.parent = parent
        self.stateStep = -1
        self.zoomLevel = 1
        self.xml_path = None
        self.poi_markers = []
        self.sort_order = 1  # by date, default
        self.scan_for_most_recent_run = True
        self.run_timestamps = {}
        self.run_devices = {}
        self.run_names = {}
        self.step_direction = "forwards"
        self.allow_modify = False
        self.moved_markers = [False, False, False, False, False, False]
        self.parent.signed_at = "[NEVER]"
        self.model_result = -1
        self.model_candidates = None
        self.model_engine = "None"
        self.analyzer_task = QtCore.QThread()
        self.dataModel = ModelData()

        self.QModel_v4_modules_loaded = False
        self.QModel_v4_predictor = None

        # QModel Volta Constants
        self.QModel_v6_modules_loaded = False
        self.QModel_v6_predictor = None

        # QModel Onyx Constants
        self.QModel_v7_modules_loaded = False
        self.QModel_v7_predictor = None

        USE_FULLSCREEN = False  # screen.width() == 2880
        
        screen = QtWidgets.QDesktopWidget().availableGeometry()
        pct_width = 75
        pct_height = 75
        self.resize(
            int(screen.width() * pct_width / 100),
            int(screen.height() * pct_height / 100),
        )
        self.move(
            int(screen.width() * (100 - pct_width) / 200),
            int(screen.height() * (100 - pct_width) / 200),
        )

        self.layout = QtWidgets.QVBoxLayout(self)

        # Fixes #30
        self.text_Devices = QtWidgets.QLabel("Show Only:")
        self.cBox_Devices = QtWidgets.QComboBox()
        self.text_Runs = QtWidgets.QLabel("Run:")

        self.btn_Load = QtWidgets.QPushButton("Load")
        self.btn_Back = QtWidgets.QPushButton("Back")
        self.btn_Next = QtWidgets.QPushButton("Next")
        self.text_Loaded = QtWidgets.QLabel("Loaded:")
        self.text_Created = QtWidgets.QLabel("[NONE]")
        self.btn_Info = QtWidgets.QPushButton("Run Info")
        self.cBox_Runs = QtWidgets.QComboBox()
        self.cBox_Runs.setEditable(True)
        self.cBox_Runs.setInsertPolicy(QtWidgets.QComboBox.NoInsert)
        # Configure completer for existing/future items
        # Configure completer for existing/future items
        self._runs_completer = QCompleter(self.cBox_Runs.model(), self)
        self._runs_completer.setCompletionMode(QCompleter.PopupCompletion)
        self._runs_completer.setFilterMode(Qt.MatchContains)
        self._runs_completer.setCaseSensitivity(Qt.CaseInsensitive)
        self.cBox_Runs.setCompleter(self._runs_completer)

        # Enforce selection: clear invalid text on finish
        self.cBox_Runs.lineEdit().editingFinished.connect(self._validate_run)

        # START ANALYZE SIGNATURE CODE:
        # This code also exists in runInfo.py in class QueryRunInfo for "CAPTURE SIGNATURE CODE"
        # This code also exists in VisQAIWindow.py in class VisQAIWindow for to "SIGNATURE CODE"
        # The following method also is duplicated in both files: 'self.switch_user_at_sign_time'
        # There is duplicated logic code within the submit button handler: 'self.action_analyze'
        # The method for handling keystroke shortcuts is also duplicated too: 'self.eventFilter'
        self.signForm = QtWidgets.QDialog(self)
        icon_path = os.path.join(Architecture.get_path(), "QATCH/icons/sign.png")
        self.signForm.setWindowIcon(QtGui.QIcon(icon_path))  # .png
        self.signForm.setWindowTitle("Signature")
        self.signForm.setModal(True)
        layout_sign = QtWidgets.QVBoxLayout()
        layout_curr = QtWidgets.QHBoxLayout()
        signedInAs = QtWidgets.QLabel("Signed in as: ")
        signedInAs.setAlignment(QtCore.Qt.AlignmentFlag.AlignLeft)
        layout_curr.addWidget(signedInAs)
        self.signedInAs = QtWidgets.QLabel("[NONE]")
        self.signedInAs.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
        layout_curr.addWidget(self.signedInAs)
        layout_sign.addLayout(layout_curr)
        line_sep = QtWidgets.QFrame()
        line_sep.setFrameShape(QtWidgets.QFrame.HLine)
        line_sep.setFrameShadow(QtWidgets.QFrame.Sunken)
        layout_sign.addWidget(line_sep)
        layout_switch = QtWidgets.QHBoxLayout()
        self.signerInit = QtWidgets.QLabel(f"Initials: <b>N/A</b>")
        layout_switch.addWidget(self.signerInit)
        switch_user = QtWidgets.QPushButton("Switch User")
        switch_user.clicked.connect(self.switch_user_at_sign_time)
        layout_switch.addWidget(switch_user)
        layout_sign.addLayout(layout_switch)
        self.sign = QtWidgets.QLineEdit()
        self.sign.installEventFilter(self)
        layout_sign.addWidget(self.sign)
        self.sign_do_not_ask = QtWidgets.QCheckBox("Do not ask again this session")
        self.sign_do_not_ask.setEnabled(False)
        dev_mode_enabled = UserProfiles.checkDevMode()[0]
        if dev_mode_enabled:
            auto_sign_key = None
            session_key = None
            if os.path.exists(Constants.auto_sign_key_path):
                with open(Constants.auto_sign_key_path, "r") as f:
                    auto_sign_key = f.readline()
            session_key_path = os.path.join(Constants.user_profiles_path, "session.key")
            if os.path.exists(session_key_path):
                with open(session_key_path, "r") as f:
                    session_key = f.readline()
            if auto_sign_key == session_key and session_key != None:
                self.sign_do_not_ask.setChecked(True)
            else:
                self.sign_do_not_ask.setChecked(False)
                if os.path.exists(Constants.auto_sign_key_path):
                    os.remove(Constants.auto_sign_key_path)
        else:
            self.sign_do_not_ask.hide()
        layout_sign.addWidget(self.sign_do_not_ask)
        self.sign_ok = QtWidgets.QPushButton("OK")
        self.sign_ok.clicked.connect(self.signForm.hide)
        self.sign_ok.clicked.connect(self.action_analyze)
        self.sign_ok.setDefault(True)
        self.sign_ok.setAutoDefault(True)
        self.sign_cancel = QtWidgets.QPushButton("Cancel")
        self.sign_cancel.clicked.connect(self.signForm.hide)
        layout_ok_cancel = QtWidgets.QHBoxLayout()
        layout_ok_cancel.addWidget(self.sign_ok)
        layout_ok_cancel.addWidget(self.sign_cancel)
        layout_sign.addLayout(layout_ok_cancel)
        self.signForm.setLayout(layout_sign)
        layout_sign.setSizeConstraint(QtWidgets.QLayout.SetMinimumSize)
        self.signForm.adjustSize()
        # END ANALYZE SIGNATURE CODE

        self.graphStack = (
            QtWidgets.QStackedWidget()
        )  # must define this here, before connecting "self._update_progress_value" in the next section

        # Progressbar -------------------------------------------------------------
        styleBar = """
                    QProgressBar
                    {
                     border: 0.5px solid #B8B8B8;
                     border-radius: 1px;
                     text-align: center;
                     color: #333333;
                     font-weight: bold;
                    }
                     QProgressBar::chunk
                    {
                     background-color: qlineargradient(spread:pad, x1:0, y1:0, x2:1, y2:1, stop:0 rgba(184, 184, 184, 200), stop:1 rgba(221, 221, 221, 200));
                    }
                 """  # background:url("openQCM/icons/openqcm-logo.png")
        self.progressBar = QtWidgets.QProgressBar()
        self.progressBar.setStyleSheet(styleBar)
        # self.progressBar.setProperty("value", 0)
        self.progressBar.setGeometry(QtCore.QRect(0, 0, 50, 10))
        self.progressBar.setObjectName("progressBar")
        # self.progressBar.setFixedHeight(50)
        self.progressBar.valueChanged.connect(self._update_progress_value)
        self.progressBar.setValue(0)
        self.progressBar.setHidden(True)
        self.tool_Load = QtWidgets.QToolBar()
        self.tool_Load.setIconSize(QtCore.QSize(50, 30))
        self.tool_Load.setStyleSheet("color: #333333;")

        icon_load = QtGui.QIcon()
        icon_path = os.path.join(Architecture.get_path(), "QATCH/icons/load.png")
        icon_load.addPixmap(QtGui.QPixmap(icon_path), QtGui.QIcon.Normal)
        # icon_load.addPixmap(QtGui.QPixmap('QATCH/icons/load-disabled.png'), QtGui.QIcon.Disabled)
        self.tBtn_Load = QtWidgets.QToolButton()
        self.tBtn_Load.setToolButtonStyle(QtCore.Qt.ToolButtonTextUnderIcon)
        self.tBtn_Load.setIcon(icon_load)  # normal and disabled pixmaps
        self.tBtn_Load.setText("Load")
        self.tBtn_Load.clicked.connect(self.load_run)  # main action

        # Create dropdown menu
        menu = QtWidgets.QMenu()
        menu.addAction(
            "Load all new runs",
            lambda: self.load_all_from_folder(Constants.log_prefer_path),
        )
        menu.addAction("Load runs from...", self.load_all_from_folder)

        # Assign menu to button
        self.tBtn_Load.setMenu(menu)

        # Show arrow and make it a dropdown
        self.tBtn_Load.setPopupMode(QtWidgets.QToolButton.MenuButtonPopup)

        # Apply style sheet to preserve arrow, but remove its hover effect
        self.tBtn_Load.setStyleSheet("""
            /* Keep the arrow visible but remove any hover effect */
            QToolButton::menu-indicator {
                background: transparent;
                border: none;
            }

            /* Explicitly cancel hover background/border on arrow */
            QToolButton::menu-indicator:hover {
                background: transparent;
                border: none;
            }
            """)

        self.tool_Load.addWidget(self.tBtn_Load)

        icon_reset = QtGui.QIcon()
        icon_path = os.path.join(Architecture.get_path(), "QATCH/icons/reset.png")
        icon_reset.addPixmap(QtGui.QPixmap(icon_path), QtGui.QIcon.Normal)
        # icon_reset.addPixmap(QtGui.QPixmap('QATCH/icons/load-disabled.png'), QtGui.QIcon.Disabled)
        self.tBtn_Rescan = QtWidgets.QToolButton()
        self.tBtn_Rescan.setToolButtonStyle(QtCore.Qt.ToolButtonTextUnderIcon)
        self.tBtn_Rescan.setIcon(icon_reset)  # normal and disabled pixmaps
        self.tBtn_Rescan.setText("Rescan")
        self.tBtn_Rescan.clicked.connect(self.rescanRuns)
        self.tool_Load.addWidget(self.tBtn_Rescan)

        self.tool_Load.addSeparator()

        icon_predict = QtGui.QIcon()
        icon_path = os.path.join(Architecture.get_path(), "QATCH/icons/qmodel.png")
        icon_predict.addPixmap(QtGui.QPixmap(icon_path), QtGui.QIcon.Normal)
        # icon_predict.addPixmap(QtGui.QPixmap('QATCH/icons/load-disabled.png'), QtGui.QIcon.Disabled)
        self.tBtn_Predict = QtWidgets.QToolButton()
        self.tBtn_Predict.setToolButtonStyle(QtCore.Qt.ToolButtonTextUnderIcon)
        self.tBtn_Predict.setIcon(icon_predict)  # normal and disabled pixmaps
        self.tBtn_Predict.setText("Auto-Fit")
        self.tBtn_Predict.clicked.connect(self._restore_qmodel_predictions)
        self.tool_Load.addWidget(self.tBtn_Predict)

        icon_info = QtGui.QIcon()
        icon_path = os.path.join(Architecture.get_path(), "QATCH/icons/info.png")
        icon_info.addPixmap(QtGui.QPixmap(icon_path), QtGui.QIcon.Normal)
        # icon_info.addPixmap(QtGui.QPixmap('QATCH/icons/load-disabled.png'), QtGui.QIcon.Disabled)
        self.tBtn_Info = QtWidgets.QToolButton()
        self.tBtn_Info.setToolButtonStyle(QtCore.Qt.ToolButtonTextUnderIcon)
        self.tBtn_Info.setIcon(icon_info)  # normal and disabled pixmaps
        self.tBtn_Info.setText("Run Info")
        self.tBtn_Info.clicked.connect(self.getRunInfo)
        self.tool_Load.addWidget(self.tBtn_Info)

        self.tool_Load.addSeparator()

        # define simple layout - only add to central widget if requested
        self.toolLayout = QtWidgets.QVBoxLayout()
        self.toolBar = QtWidgets.QHBoxLayout()

        self.sort_by = QtWidgets.QLabel("Sort by:")
        self.sort_by_name = QtWidgets.QLabel("Name")
        # self.sort_by_name.setStyleSheet("color: #0D4AAF; text-decoration: none; padding-left: 15px;")
        self.sort_by_name.setCursor(
            QtGui.QCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        )
        self.sort_by_name.mousePressEvent = self.action_sort_by_name
        self.sort_by_date = QtWidgets.QLabel("Date")
        # self.sort_by_date.setStyleSheet("color: #0D4AAF; text-decoration: none; padding-left: 15px; font-weight: bold;")
        self.sort_by_date.setCursor(
            QtGui.QCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        )
        self.sort_by_date.mousePressEvent = self.action_sort_by_date

        sort_by_layout = QtWidgets.QHBoxLayout()
        sort_by_layout.setContentsMargins(0, 0, 0, 0)
        sort_by_layout.addWidget(self.sort_by)
        sort_by_layout.addWidget(self.sort_by_name)
        sort_by_layout.addWidget(self.sort_by_date)
        sort_by_layout.addStretch()

        self.sort_by_widget = QtWidgets.QWidget()
        self.sort_by_widget.setLayout(sort_by_layout)

        self.runGrid = QtWidgets.QGridLayout()
        self.runGrid.setContentsMargins(0, 0, 0, 0)
        # row, col, rowspan, colspan
        self.runGrid.addWidget(self.sort_by_widget, 1, 2)
        self.runGrid.addWidget(self.text_Runs, 2, 1)
        self.runGrid.addWidget(self.cBox_Runs, 2, 2)
        self.runGrid.addWidget(self.text_Created, 3, 2)
        # self.toolBar.addWidget(self.text_Runs)
        # self.toolBar.addWidget(self.cBox_Runs)
        self.toolBar.addLayout(self.runGrid)
        self.toolBar.addWidget(self.tool_Load)
        # self.toolBar.addWidget(self.text_Devices)
        # self.toolBar.addWidget(self.cBox_Devices)

        self.sort_by_widget.setFixedHeight(14)
        self.cBox_Runs.setFixedHeight(20)
        self.text_Created.setFixedHeight(14)
        self.sort_by.setStyleSheet("padding-left: 1px;")
        self.text_Created.setStyleSheet("padding-left: 1px;")
        self.text_Runs.setFixedWidth(50)
        self.text_Runs.setStyleSheet("padding-left: 10px;")
        # self.text_Devices.setStyleSheet("padding-left: 0px;")
        # self.cBox_Devices.setFixedHeight(25)
        # self.cBox_Devices.setStyleSheet("padding-right: 5px;")

        self.toolBar.addStretch()

        self.tool_bar = QtWidgets.QToolBar()
        self.tool_bar.setIconSize(QtCore.QSize(50, 30))
        self.tool_bar.setStyleSheet("color: #333333;")

        self.tool_bar.addSeparator()

        icon_cancel = QtGui.QIcon()
        icon_path = os.path.join(Architecture.get_path(), "QATCH/icons/cancel.png")
        icon_cancel.addPixmap(QtGui.QPixmap(icon_path), QtGui.QIcon.Normal)
        # icon_cancel.addPixmap(QtGui.QPixmap('QATCH/icons/cancel-disabled.png'), QtGui.QIcon.Disabled)
        self.tool_Cancel = QtWidgets.QToolButton()
        self.tool_Cancel.setToolButtonStyle(QtCore.Qt.ToolButtonTextUnderIcon)
        self.tool_Cancel.setIcon(icon_cancel)
        self.tool_Cancel.setText("Close")
        self.tool_Cancel.clicked.connect(
            lambda: self.action_cancel(exit_batched_processing_mode=True)
        )
        self.tool_bar.addWidget(self.tool_Cancel)

        self.tool_bar.addSeparator()

        # icon_back = QtGui.QIcon()
        # icon_back.addPixmap(QtGui.QPixmap("QATCH/icons/back.png"), QtGui.QIcon.Normal)
        # icon_back.addPixmap(QtGui.QPixmap('QATCH/icons/back-disabled.png'), QtGui.QIcon.Disabled)
        self.tool_Back = QtWidgets.QToolButton()
        self.tool_Back.setToolButtonStyle(QtCore.Qt.ToolButtonTextUnderIcon)
        self.tool_Back.setArrowType(QtCore.Qt.LeftArrow)
        # self.tool_Back.setIcon(icon_back)
        self.tool_Back.setText("Back")
        self.tool_Back.clicked.connect(self.action_back)
        self.tool_bar.addWidget(self.tool_Back)

        # icon_next = QtGui.QIcon()
        # icon_next.addPixmap(QtGui.QPixmap("QATCH/icons/next.png"), QtGui.QIcon.Normal)
        # icon_next.addPixmap(QtGui.QPixmap('QATCH/icons/next-disabled.png'), QtGui.QIcon.Disabled) # not provided
        self.tool_Next = QtWidgets.QToolButton()
        self.tool_Next.setToolButtonStyle(QtCore.Qt.ToolButtonTextUnderIcon)
        self.tool_Next.setArrowType(QtCore.Qt.RightArrow)
        # self.tool_Next.setIcon(icon_next)
        self.tool_Next.setText("Next")
        self.tool_Next.clicked.connect(self.action_next)
        self.tool_bar.addWidget(self.tool_Next)

        self.tool_bar.addSeparator()

        icon_modify = QtGui.QIcon()
        icon_path = os.path.join(Architecture.get_path(), "QATCH/icons/modify.png")
        icon_modify.addPixmap(QtGui.QPixmap(icon_path), QtGui.QIcon.Normal)
        # icon_modify.addPixmap(QtGui.QPixmap('QATCH/icons/modify-disabled.png'), QtGui.QIcon.Disabled)
        self.tool_Modify = QtWidgets.QToolButton()
        self.tool_Modify.setToolButtonStyle(QtCore.Qt.ToolButtonTextUnderIcon)
        self.tool_Modify.setIcon(icon_modify)
        self.tool_Modify.setText("Modify")
        self.tool_Modify.setCheckable(True)
        self.tool_Modify.clicked.connect(self.action_modify)
        self.tool_bar.addWidget(self.tool_Modify)

        icon_analyze = QtGui.QIcon()
        icon_path = os.path.join(Architecture.get_path(), "QATCH/icons/start.png")
        icon_analyze.addPixmap(QtGui.QPixmap(icon_path), QtGui.QIcon.Normal)
        # icon_analyze.addPixmap(QtGui.QPixmap('QATCH/icons/analyze-disabled.png'), QtGui.QIcon.Disabled)
        self.tool_Analyze = QtWidgets.QToolButton()
        self.tool_Analyze.setToolButtonStyle(QtCore.Qt.ToolButtonTextUnderIcon)
        self.tool_Analyze.setIcon(icon_analyze)  # normal and disabled pixmaps
        self.tool_Analyze.setText("Analyze")
        self.tool_Analyze.clicked.connect(
            self.action_analyze
        )  # TODO: skip ahead to analyze (if pois are all set)
        self.tool_bar.addWidget(self.tool_Analyze)

        self.tool_bar.addSeparator()

        self.toolBar.addWidget(self.tool_bar)

        # self.toolBar.addStretch()

        # self.tool_Advanced = QtWidgets.QLabel("Advanced Settings")
        # self.tool_Advanced.setStyleSheet("color: #0D4AAF; text-decoration: none; padding-left: 50px;")
        # self.tool_Advanced.setCursor(QtGui.QCursor(QtCore.Qt.PointingHandCursor))
        # self.tool_Advanced.mousePressEvent = self.action_advanced
        # self.toolBar.addWidget(self.tool_Advanced)

        icon_advanced = QtGui.QIcon()
        icon_path = os.path.join(Architecture.get_path(), "QATCH/icons/advanced.png")
        icon_advanced.addPixmap(QtGui.QPixmap(icon_path), QtGui.QIcon.Normal)
        # icon_advanced.addPixmap(QtGui.QPixmap('QATCH/icons/advanced-disabled.png'), QtGui.QIcon.Disabled)
        self.tool_Advanced = QtWidgets.QToolButton()
        self.tool_Advanced.setToolButtonStyle(QtCore.Qt.ToolButtonTextUnderIcon)
        # normal and disabled pixmaps
        self.tool_Advanced.setIcon(icon_advanced)
        self.tool_Advanced.setText("Advanced")
        self.tool_Advanced.clicked.connect(self.action_advanced)
        self.tool_bar.addWidget(self.tool_Advanced)

        self.tool_bar.addSeparator()

        icon_user = QtGui.QIcon()
        icon_path = os.path.join(Architecture.get_path(), "QATCH/icons/user.png")
        icon_user.addPixmap(QtGui.QPixmap(icon_path), QtGui.QIcon.Normal)
        icon_user.addPixmap(QtGui.QPixmap(icon_path), QtGui.QIcon.Disabled)
        self.tool_User = QtWidgets.QToolButton()
        self.tool_User.setToolButtonStyle(QtCore.Qt.ToolButtonTextUnderIcon)
        self.tool_User.setIcon(icon_user)  # normal and disabled pixmaps
        self.tool_User.setText("Anonymous")
        self.tool_User.setEnabled(False)
        # self.tool_User.clicked.connect(self.action_user)
        self.tool_bar.addWidget(self.tool_User)

        # self.toolBar.addWidget(self.tool_bar_2)

        self.toolBar.setContentsMargins(10, 10, 5, 5)
        self.toolBarWidget = QtWidgets.QWidget()
        self.toolBarWidget.setObjectName("toolBarWidget")
        self.toolBarWidget.setLayout(self.toolBar)
        self.toolBarWidget.setStyleSheet(
            "#toolBarWidget, QToolButton { background: #DDDDDD; }"
        )

        self.toolLayout.addWidget(self.toolBarWidget)
        self.toolLayout.addWidget(self.progressBar)

        self.gridLayout = QtWidgets.QGridLayout()
        self.gridLayout.setObjectName("gridLayout")

        # Devices ------------------------------------------------------
        self.l0 = QtWidgets.QLabel()
        self.l0.setStyleSheet("background: #008EC0; padding: 1px;")

        # Fixing issue #30
        self.l0.setText("<font color=#ffffff >Run Selection</font> </a>")
        if USE_FULLSCREEN:
            self.l0.setFixedHeight(50)
        # else:
        #    self.l0.setFixedHeight(15)
        self.gridLayout.addWidget(self.l0, 1, 1, 1, 4)

        self.gridLayout.addWidget(self.text_Devices, 2, 1)
        # row, col, rowspan, colspan
        self.gridLayout.addWidget(self.cBox_Devices, 2, 2, 1, 2)

        # Fixes #30
        self.showRunsFromAllDevices = QtWidgets.QCheckBox("Show all available runs")
        self.showRunsFromAllDevices.setChecked(True)
        self.showRunsFromAllDevices.clicked.connect(self.showRunsFromAllDevices_clicked)
        self.cBox_Devices.setEnabled(False)

        self.gridLayout.addWidget(self.showRunsFromAllDevices, 3, 2, 1, 2)

        # Parameters ------------------------------------------------------
        self.l1 = QtWidgets.QLabel()
        self.l1.setStyleSheet("background: #008EC0; padding: 1px;")
        self.l1.setText("<font color=#ffffff >Parameters</font> </a>")
        if USE_FULLSCREEN:
            self.l1.setFixedHeight(50)
        # else:
        #    self.l1.setFixedHeight(15)
        self.gridLayout.addWidget(self.l1, 4, 1, 1, 4)

        self.gridLayout.addWidget(QtWidgets.QLabel("Difference Factor:"), 5, 1)
        self.validFactor = QtGui.QDoubleValidator(
            0.5, 2, 3
        )  # allow exponential notation
        self.tbox_diff_factor = QtWidgets.QLineEdit()
        self.tbox_diff_factor.setValidator(self.validFactor)
        self.tbox_diff_factor.setFixedWidth(75)
        self.gridLayout.addWidget(self.tbox_diff_factor, 5, 2)
        self.btn_diff_factor = QtWidgets.QPushButton("Set/Reload")
        self.btn_diff_factor.pressed.connect(self.set_new_diff_factor)
        self.gridLayout.addWidget(self.btn_diff_factor, 5, 3)

        self.gridLayout.addWidget(QtWidgets.QLabel("Channel Thickness:"), 6, 1)
        self.validThickness = QtGui.QDoubleValidator(
            0, 1, 3
        )  # allow exponential notation
        self.tbox_ch_thick = QtWidgets.QLineEdit()
        self.tbox_ch_thick.setValidator(self.validThickness)
        self.tbox_ch_thick.setFixedWidth(75)
        self.tbox_ch_thick.setText(str(Constants.channel_thickness))
        self.tbox_ch_thick.textEdited.connect(self.set_new_ch_thick)
        self.gridLayout.addWidget(self.tbox_ch_thick, 6, 2)
        self.h0 = QtWidgets.QLabel()
        self.h0.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.h0.setText("<u>?</u>")
        self.h0.setToolTip(
            "<b>Changes here apply to this session ONLY</b> Modify 'constants.py' to make a constant change value forever."
        )
        self.gridLayout.addWidget(self.h0, 6, 3)

        self.gridLayout.addWidget(QtWidgets.QLabel("Custom POIs:"), 7, 1)
        self.custom_poi_text = QtWidgets.QLineEdit()
        self.custom_poi_text.setFixedWidth(250)
        self.custom_poi_text.editingFinished.connect(self.update_custom_pois)
        self.gridLayout.addWidget(self.custom_poi_text, 7, 2, 1, 3)

        # Options ------------------------------------------------------
        self.l2 = QtWidgets.QLabel()
        self.l2.setStyleSheet("background: #008EC0; padding: 1px;")
        self.l2.setText("<font color=#ffffff >Options</font> </a>")
        if USE_FULLSCREEN:
            self.l2.setFixedHeight(50)
        # else:
        #    self.l2.setFixedHeight(15)
        self.gridLayout.addWidget(self.l2, 1, 5, 1, 3)

        self.option_remove_dups = QtWidgets.QCheckBox(
            "Remove duplicate analysis output files"
        )
        self.option_remove_dups.setChecked(True)
        self.gridLayout.addWidget(self.option_remove_dups, 2, 5, 1, 3)
        # self.correct_drop_effect = QtWidgets.QCheckBox(
        #     "Apply drop effect vectors")
        # # per issue #26, disable by default
        # self.correct_drop_effect.setChecked(False)
        # self.correct_drop_effect.clicked.connect(self.change_drop_effect)
        # self.gridLayout.addWidget(self.correct_drop_effect, 3, 5, 1, 3)

        # Add the checkbox and call-backs for using the curve-optimizer utility.
        self.difference_factor_optimizer_checkbox = QtWidgets.QCheckBox(
            'Auto-Calculate "Difference Factor"'
        )
        self.difference_factor_optimizer_checkbox.setChecked(False)
        self.difference_factor_optimizer_checkbox.clicked.connect(
            self.use_difference_factor_optimizer
        )
        self.gridLayout.addWidget(self.difference_factor_optimizer_checkbox, 3, 5, 1, 3)

        drop_effect_layout = QtWidgets.QHBoxLayout()
        self.drop_effect_cancelation_checkbox = QtWidgets.QCheckBox(
            "Drop effect correction"
        )
        self.drop_effect_cancelation_checkbox.setChecked(True)
        self.drop_effect_cancelation_checkbox.clicked.connect(
            self.use_drop_effect_cancelation
        )
        drop_effect_layout.addWidget(self.drop_effect_cancelation_checkbox)
        self.drop_effect_cancelation_combobox = QtWidgets.QComboBox()
        self.drop_effect_cancelation_combobox.addItems(["3", "2", "1"])
        self.drop_effect_cancelation_combobox.currentIndexChanged.connect(
            self.use_drop_effect_cancelation
        )
        drop_effect_layout.addWidget(self.drop_effect_cancelation_combobox)
        self.gridLayout.addLayout(drop_effect_layout, 4, 5, 1, 3)

        self.partial_fills_checkbox = QtWidgets.QCheckBox("Enable Partial-Fills")
        self.partial_fills_checkbox.setChecked(False)
        self.gridLayout.addWidget(self.partial_fills_checkbox, 5, 5, 1, 3)

        # Predict Model ------------------------------------------------------
        self.l3 = QtWidgets.QLabel()
        self.l3.setStyleSheet("background: #008EC0; padding: 1px;")
        self.l3.setText("<font color=#ffffff >Auto-Fit Model</font> </a>")
        if USE_FULLSCREEN:
            self.l3.setFixedHeight(50)
        # else:
        #    self.l3.setFixedHeight(15)
        self.gridLayout.addWidget(self.l3, 6, 5, 1, 3)

        self.cBox_Models = QtWidgets.QComboBox()
        self.cBox_Models.addItems(Constants.list_predict_models)
        if Constants.QModel7_predict:
            self.cBox_Models.setCurrentIndex(3)
        elif Constants.QModel6_predict:
            self.cBox_Models.setCurrentIndex(2)
        elif Constants.QModel4_predict:
            self.cBox_Models.setCurrentIndex(1)
        elif Constants.ModelData_predict:
            self.cBox_Models.setCurrentIndex(0)
        self.cBox_Models.currentTextChanged.connect(self.set_new_prediction_model)
        self.gridLayout.addWidget(self.cBox_Models, 7, 5, 1, 3)

        self.advancedwidget = QtWidgets.QWidget()
        self.advancedwidget.setWindowFlags(
            QtCore.Qt.Dialog | QtCore.Qt.WindowStaysOnTopHint
        )
        self.advancedwidget.setWhatsThis("These settings are for Advanced Users ONLY!")
        warningWidget = QtWidgets.QLabel(f"WARNING: {self.advancedwidget.whatsThis()}")
        warningWidget.setStyleSheet(
            "background: #FF6600; padding: 1px; font-weight: bold;"
        )
        warningLayout = QtWidgets.QVBoxLayout()
        warningLayout.addWidget(warningWidget)
        warningLayout.addLayout(self.gridLayout)
        self.advancedwidget.setLayout(warningLayout)
        icon_path = os.path.join(Architecture.get_path(), "QATCH/icons/advanced.png")
        self.advancedwidget.setWindowIcon(QtGui.QIcon(icon_path))  # .png
        self.advancedwidget.setWindowTitle("Advanced Settings")

        # Create dot buttons to skip directly to a particular step
        widget_h4 = QtWidgets.QWidget()
        layout_v4 = QtWidgets.QVBoxLayout()
        layout_h4 = QtWidgets.QHBoxLayout()
        layout_v4.setContentsMargins(0, 0, 0, 0)
        layout_h4.setContentsMargins(0, 0, 0, 0)

        self.dot1 = QtWidgets.QLabel("\u2b24")  # load pixmap
        self.dot2 = QtWidgets.QLabel("\u25ef")  # load pixmap
        self.dot3 = QtWidgets.QLabel("\u25ef")  # load pixmap
        self.dot4 = QtWidgets.QLabel("\u25ef")  # load pixmap
        self.dot5 = QtWidgets.QLabel("\u25ef")  # load pixmap
        self.dot6 = QtWidgets.QLabel("\u25ef")  # load pixmap
        self.dot7 = QtWidgets.QLabel("\u25ef")  # load pixmap
        self.dot8 = QtWidgets.QLabel("\u25ef")  # load pixmap
        self.dot9 = QtWidgets.QLabel("\u25ef")  # load pixmap
        self.dot10 = QtWidgets.QLabel("\u2b24")  # ('\u25fb') # load pixmap
        self.addDotStepHandlers()

        self.graphWidget = pg.PlotWidget()
        self.graphWidget.setBackground("w")

        data, rows, cols = [
            {
                "A": ["", "", "", ""],
                "B": ["", "", "", ""],
                "C": ["", "", "", ""],
                "D": ["", "", "", ""],
            },
            4,
            4,
        ]
        results_table = TableView(data, rows, cols)
        results_figure = pg.PlotWidget()
        results_figure.setBackground("w")
        plot_text = pg.TextItem("", (51, 51, 51), anchor=(0.5, 0.5))
        plot_text.setHtml(
            "<span style='font-size: 10pt'><b>No Results To View</b><br/> \
                            Load a run, follow the prompts to select points,<br/> \
                            and press \"Analyze\" action to view results.</span>"
        )
        it = plot_text.textItem
        option = it.document().defaultTextOption()
        option.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        it.document().setDefaultTextOption(option)
        it.setTextWidth(it.boundingRect().width())
        plot_text.setPos(0.5, 0.5)
        results_figure.addItem(plot_text, ignoreBounds=True)

        self.results_split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.results_split.addWidget(results_table)
        self.results_split.addWidget(results_figure)
        # self.results_split.setEnabled(False)
        # self.results_split.setSizes([1, 1])

        # self.graphStack = QtWidgets.QStackedWidget()
        self.graphStack.addWidget(self.graphWidget)
        self.graphStack.addWidget(self.results_split)
        self.graphStack.setCurrentIndex(0)

        layout_h4.addStretch()
        layout_h4.addWidget(self.dot1)
        layout_h4.addWidget(self.dot2)
        layout_h4.addWidget(self.dot3)
        layout_h4.addWidget(self.dot4)
        layout_h4.addWidget(self.dot5)
        layout_h4.addWidget(self.dot6)
        layout_h4.addWidget(self.dot7)
        # layout_h4.addWidget(self.dot8) # hidden for POI3 removal
        layout_h4.addWidget(self.dot9)
        layout_h4.addWidget(self.dot10)
        layout_h4.addStretch()
        widget_dots = QtWidgets.QWidget()
        widget_dots.setLayout(layout_h4)
        widget_dots.setStyleSheet("color: #515151;")
        layout_v4.addWidget(widget_dots)

        # self.QModel_widget = QtWidgets.QWidget(self)
        # self.QModel_widget.setWindowFlags(
        #     QtCore.Qt.Tool | QtCore.Qt.WindowStaysOnTopHint | QtCore.Qt.WindowType.FramelessWindowHint)
        # self.QModel_widget.setWindowTitle("QModel Widget")
        # self.QModel_runBtn = QtWidgets.QPushButton("Run QModel Again")
        # self.QModel_runBtn.clicked.connect(self._restore_qmodel_predictions)
        # # self.layout.addWidget(self.QModel_runBtn)
        # # self.QModel_runBtn.setParent(None)
        # self.QModel_widget.setFixedSize(self.QModel_runBtn.sizeHint())
        # self.QModel_widget.hide()
        # floating_layout = QtWidgets.QHBoxLayout()
        # floating_layout.setContentsMargins(0, 0, 0, 0)
        # floating_layout.addWidget(self.QModel_runBtn)
        # self.QModel_widget.setLayout(floating_layout)
        # # floating_widget.move(100, 100)  # Position relative to main window
        # # floating_widget.show()
        # # layout_v4.addWidget(floating_widget)

        layout_v4.addWidget(self.graphStack)
        widget_h4.setLayout(layout_v4)
        widget_h4.setObjectName("AnalyzerFrame")
        widget_h4.setStyleSheet("QWidget#AnalyzerFrame { background-color: #ffffff; }")

        self.graphWidget1 = pg.PlotWidget()
        self.graphWidget1.setBackground("w")
        self.graphWidget2 = pg.PlotWidget()
        self.graphWidget2.setBackground("w")
        self.graphWidget3 = pg.PlotWidget()
        self.graphWidget3.setBackground("w")

        layout_h2 = QtWidgets.QHBoxLayout()
        layout_h2.addWidget(self.graphWidget1)
        layout_h2.addWidget(self.graphWidget2)
        layout_h2.addWidget(self.graphWidget3)
        layout_h2.setContentsMargins(0, 0, 0, 0)
        self.lowerGraphs = QtWidgets.QWidget()
        self.lowerGraphs.setLayout(layout_h2)

        self.graph_split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.graph_split.addWidget(widget_h4)
        self.graph_split.addWidget(self.lowerGraphs)
        self.graph_split.setSizes([1, 1])

        # add collapse/expand icon arrows
        self.graph_split.setHandleWidth(10)
        handle1 = self.graph_split.handle(1)
        layout_s1 = QtWidgets.QHBoxLayout()
        layout_s1.setContentsMargins(0, 0, 0, 0)
        layout_s1.addStretch()
        self.btnMovable1 = QtWidgets.QToolButton(handle1)
        self.btnMovable1.setText("=")
        self.btnMovable1.setFont(QtGui.QFont("Arial", 8))
        self.btnMovable1.clicked.connect(lambda: self.graph_split.setSizes([1, 1]))
        layout_s1.addWidget(self.btnMovable1)
        layout_s1.addStretch()
        handle1.setLayout(layout_s1)

        # add collapse/expand icon arrows
        self.results_split.setHandleWidth(12)
        handle2 = self.results_split.handle(1)
        layout_s2 = QtWidgets.QVBoxLayout()
        layout_s2.setContentsMargins(0, 0, 0, 0)
        layout_s2.addStretch()
        self.btnMovable2 = QtWidgets.QToolButton(handle2)
        self.btnMovable2.setText("||")
        self.btnMovable2.setFont(QtGui.QFont("Arial", 8))
        self.btnMovable2.clicked.connect(
            lambda: self.results_split.setSizes(self.get_results_split_auto_sizes())
        )
        layout_s2.addWidget(self.btnMovable2)
        layout_s2.addStretch()
        handle2.setLayout(layout_s2)

        self.footerText_left = QtWidgets.QLabel(
            "<b><u>Keyboard Shortcuts:</u></b> &nbsp; <b>Up/Down:</b> Zoom In/Out &nbsp; <b>Left/Right:</b> Move Point &nbsp; <b>Escape:</b> Back &nbsp; <b>Enter:</b> Next"
        )
        self.footerText_right = QtWidgets.QLabel(
            "<i>Drag markers for rough placement. &nbsp; Click bottom plots for precise placement.</i>"
        )
        self.footerText_left.setAlignment(QtCore.Qt.AlignmentFlag.AlignLeft)
        self.footerText_right.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight)

        layout_h3 = QtWidgets.QHBoxLayout()
        layout_h3.addWidget(self.footerText_left)
        layout_h3.addWidget(self.footerText_right)

        # Add widgets to layout
        self.layout.addLayout(self.toolLayout)
        self.layout.addLayout(layout_h3)
        # self.layout.addWidget(widget_h4)
        self.layout.addWidget(self.graph_split)

        self.setLayout(self.layout)
        self.setWindowTitle("Analyze Data")

        # self.cBox_Devices.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Preferred)
        # self.cBox_Devices.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToContents)
        self.cBox_Runs.setSizePolicy(
            QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Preferred
        )
        self.cBox_Runs.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToContents)
        self.cBox_Runs.setEditable(True)
        self.cBox_Runs.setEnabled(False)
        self.cBox_Runs.setEditText("No Runs Found")
        self.cBox_Runs.currentIndexChanged.connect(self.updateDev)
        self.cBox_Devices.currentIndexChanged.connect(self.updateRunOnChange)
        self.btn_Load.pressed.connect(self.load_run)
        self.btn_Back.pressed.connect(self.goBack)
        self.btn_Next.pressed.connect(self.getPoints)
        self.sign.textEdited.connect(self.sign_edit)
        self.sign.textEdited.connect(self.text_transform)
        self.btn_Info.pressed.connect(self.getRunInfo)
        # self.graphWidget.scene().sigMouseClicked.connect(self.summaryClick)
        self.graphWidget1.scene().sigMouseClicked.connect(self.onClick)
        self.graphWidget2.scene().sigMouseClicked.connect(self.onClick)
        self.graphWidget3.scene().sigMouseClicked.connect(self.onClick)

        self.sign.setPlaceholderText("Initials")

        self.askForPOIs = True

        """
        # create main graph summary point selection tool (initially hidden)
        self.AI_SelectTool_At = 0
        self.AI_Guess_Idxs = [0, 0, 0, 0, 0, 0]
        self.AI_Guess_Maxs = [5, 5, 5, 5, 5, 5]
        self.AI_Start_Vals = []
        self.AI_has_starting_values = False
        self.AI_moving_marker = False

        self.AI_SelectTool_Frame = QtWidgets.QWidget(self)
        self.AI_SelectTool_Layout = QtWidgets.QVBoxLayout()
        self.AI_SelectTool_Layout.setSpacing(0)
        self.AI_SelectTool_TitleBar = QtWidgets.QWidget()
        self.ai_layout_t = QtWidgets.QHBoxLayout()
        self.ai_layout_t.setSpacing(5)
        self.ai_layout_t.setContentsMargins(5, 0, 5, 0)
        self.AI_SelectTool_TitleBar.setLayout(self.ai_layout_t)
        self.ai_title = QtWidgets.QLabel("AI Point Selection Tool")
        self.ai_layout_t.addWidget(self.ai_title)
        self.ai_layout_t.addStretch()
        self.ai_close = QtWidgets.QLabel("X")
        self.ai_close.mouseReleaseEvent = self.hideSelectTool
        self.ai_layout_t.addWidget(self.ai_close)
        self.AI_SelectTool_TitleBar.setObjectName("AI_TitleBar")
        self.AI_SelectTool_TitleBar.setStyleSheet(
            "#AI_TitleBar { background: #DDDDDD; border: 1px solid black; border-bottom: 0; }"
        )
        self.AI_SelectTool_Layout.addWidget(self.AI_SelectTool_TitleBar)
        self.AI_SelectTool_Body = QtWidgets.QWidget()
        self.AI_SelectTool_Layout.addWidget(self.AI_SelectTool_Body)
        self.AI_SelectTool_Frame.setLayout(self.AI_SelectTool_Layout)
        self.AI_SelectTool_Frame.setVisible(False)
        self.layout.addChildWidget(self.AI_SelectTool_Frame)

        self.ai_layout = QtWidgets.QGridLayout()
        self.ai_layout.setSpacing(5)
        self.ai_layout.setContentsMargins(0, 0, 0, 0)
        self.ai_layout.setRowMinimumHeight(0, self.ai_layout.spacing())
        self.ai_layout.setRowMinimumHeight(5, self.ai_layout.spacing())
        self.AI_SelectTool_Body.setLayout(self.ai_layout)
        self.ai_backBtn = QtWidgets.QToolButton()
        self.ai_backBtn.setArrowType(QtCore.Qt.LeftArrow)
        self.ai_backBtn.adjustSize()
        self.ai_backBtn.clicked.connect(
            self.AI_Prev_Guess)  # (self.summaryBack)
        self.ai_layout.addWidget(self.ai_backBtn, 0, 0, 6, 1)
        self.ai_nextBtn = QtWidgets.QToolButton()
        self.ai_nextBtn.setArrowType(QtCore.Qt.RightArrow)
        self.ai_nextBtn.adjustSize()
        self.ai_nextBtn.clicked.connect(
            self.AI_Next_Guess)  # (self.summaryNext)
        self.ai_layout.addWidget(self.ai_nextBtn, 0, 3, 6, 1)
        self.ai_label = QtWidgets.QLabel("Point [Unknown]")
        self.ai_layout.addWidget(
            self.ai_label, 1, 1, 1, 2, QtCore.Qt.AlignmentFlag.AlignCenter
        )
        self.ai_score = QtWidgets.QLabel("Confidence Score: 95%")
        self.ai_layout.addWidget(
            self.ai_score, 2, 1, 1, 2, QtCore.Qt.AlignmentFlag.AlignCenter
        )
        self.ai_guess = QtWidgets.QLabel("Guess #: 1 of 5")
        self.ai_layout.addWidget(
            self.ai_guess, 3, 1, 1, 2, QtCore.Qt.AlignmentFlag.AlignCenter
        )
        self.ai_prev = QtWidgets.QPushButton("&Prev")
        self.ai_prev.setFixedWidth(50)
        self.ai_prev.clicked.connect(self.AI_Prev_Guess)
        self.ai_layout.addWidget(
            self.ai_prev, 4, 1, 1, 1, QtCore.Qt.AlignmentFlag.AlignCenter
        )
        self.ai_next = QtWidgets.QPushButton("&Next")
        self.ai_next.setFixedWidth(50)
        self.ai_next.clicked.connect(self.AI_Next_Guess)
        self.ai_layout.addWidget(
            self.ai_next, 4, 2, 1, 1, QtCore.Qt.AlignmentFlag.AlignCenter
        )
        self.AI_SelectTool_Body.setObjectName("AI_Tool")
        self.AI_SelectTool_Body.setStyleSheet(
            "#AI_Tool { background: #A9E1FA; border: 1px solid black; }"
        )
        self.ai_prev.setVisible(False)
        self.ai_next.setVisible(False)
        """

        self.progressValue.connect(lambda value: self.progressBar.setValue(value))
        self.progressFormat.connect(lambda value: self.progressBar.setFormat(value))
        self.progressUpdate.connect(self.progressBar.repaint)
        self.progressUpdate.connect(QtCore.QCoreApplication.processEvents)
        self.v4_predict_progress.connect(self._QModel_v4_progress_update)
        self.v6_predict_progress.connect(self._QModel_v6_progress_update)
        self.v7_predict_progress.connect(self._QModel_v7_progress_update)

    def _show_analyze_plot_overlay(self) -> None:
        """Creates and displays a progress overlay on the analysis plot.

        This method initializes a placeholder `pg.PlotWidget`, embeds a
        semi-transparent status overlay (containing a label and a progress bar),
        and inserts it into the results splitter. The overlay is wrapped in a
        `QGraphicsProxyWidget` to float above the `PlotItem`.

        The overlay is automatically centered within the ViewBox using a
        single-shot timer to ensure layout calculations are complete before
        positioning.
        """
        self._hide_analyze_plot_overlay()
        results_figure = pg.PlotWidget()
        results_figure.setBackground("w")

        plot_text = pg.TextItem("", (51, 51, 51), anchor=(0.5, 0.5))
        plot_text.setHtml("<span style='font-size: 10pt'>Analyze in-progress...</span>")
        plot_text.setPos(0.5, 0.5)

        plot_text.setFlag(plot_text.GraphicsItemFlag.ItemHasNoContents, False)
        results_figure.addItem(plot_text)
        self.results_split.replaceWidget(1, results_figure)
        self.results_split.setEnabled(False)
        self._analyze_results_figure = results_figure

        # Progress overlay
        plot_item = results_figure.getPlotItem()

        container = QtWidgets.QWidget()
        container.setFixedSize(380, 62)
        container.setStyleSheet(
            "QWidget {"
            "  background: rgba(255, 255, 255, 230);"
            "}"
            "QLabel {"
            "  background: transparent;"
            "  border: none;"
            "  font-size: 10pt;"
            "  color: #333333;"
            "}"
            "QProgressBar {"
            "  border: none;"
            "  border-radius: 3px;"
            "  background: #e8f4fb;"
            "}"
            "QProgressBar::chunk {"
            "  background: #2E9BDA;"
            "  border-radius: 3px;"
            "}"
        )

        layout = QtWidgets.QVBoxLayout(container)
        layout.setContentsMargins(14, 8, 14, 8)
        layout.setSpacing(6)

        status_label = QtWidgets.QLabel("Starting\u2026")
        status_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)

        progress_bar = QtWidgets.QProgressBar()
        progress_bar.setRange(0, 100)
        progress_bar.setValue(0)
        progress_bar.setTextVisible(False)
        progress_bar.setFixedHeight(6)

        layout.addWidget(status_label)
        layout.addWidget(progress_bar)

        proxy = QtWidgets.QGraphicsProxyWidget()
        proxy.setWidget(container)
        plot_item = cast(pg.PlotItem, results_figure.getPlotItem())
        graphics_container = plot_item.graphicsItem()

        if graphics_container:
            proxy.setParentItem(graphics_container)
        proxy.setZValue(1000)

        def _center() -> None:
            try:
                plot_item = results_figure.getPlotItem()
                if plot_item is None:
                    return
                vb = plot_item.getViewBox()
                vb_rect = vb.mapRectToItem(plot_item.graphicsItem(), vb.boundingRect())
                pw = proxy.boundingRect().width()
                ph = proxy.boundingRect().height()
                proxy.setPos(
                    vb_rect.x() + (vb_rect.width() - pw) / 2.0,
                    vb_rect.y() + (vb_rect.height() - ph) / 2.0,
                )
            except RuntimeError:
                pass

        QtCore.QTimer.singleShot(0, _center)

        self._analyze_overlay = (proxy, progress_bar, status_label)

    def _update_analyze_plot_overlay(self, value: int, status: str) -> None:
        """Updates the progress percentage and status message on the plot overlay.

        This method updates the visual state of the `QProgressBar` and
        `QLabel` stored in the overlay tuple. It caps the progress bar value
        at 99 to prevent it from showing a "Complete" state before the
        finalization logic triggers. It also forces a UI event loop process
        to ensure the display refreshes during long-running operations.

        Args:
            value: The current progress percentage, typically between 0 and 100.
                The visual bar is capped at 99 internally.
            status: A string description of the current analysis step (e.g.,
                "Calculating FFT...", "Filtering data...").

        Note:
            This method calls `QCoreApplication.processEvents()`, which
            temporarily allows the UI to stay responsive but should be used
            cautiously to avoid re-entrancy issues.
        """
        overlay = getattr(self, "_analyze_overlay", None)
        if overlay is None:
            return
        _proxy, progress_bar, status_label = overlay
        progress_bar.setValue(min(value, 99))
        if status and len(status):
            progress_bar.setFormat(status)
            status_label.setText(status)
        QtCore.QCoreApplication.processEvents()

    def _hide_analyze_plot_overlay(self) -> None:
        """Removes the analysis progress overlay and handles task termination state.

        This method cleans up the graphics overlay by detaching the proxy widget
        from the scene. If the underlying analysis task finished successfully,
        the progress bar is briefly set to 100%. If the task failed (based on
        the worker's exit code), a warning dialog is displayed to the user.

        The method is designed to be idempotent and is safe to call even if the
        overlay has already been removed or was never initialized.

        Raises:
            RuntimeError: Silently handles cases where the underlying Qt objects
                have already been deleted by the C++ runtime.
        """
        overlay = getattr(self, "_analyze_overlay", None)
        if overlay is None:
            return

        proxy, progress_bar, _status_label = overlay

        failed = hasattr(self, "analyze_work") and not self.analyze_work.exitCode()
        if failed:
            PopUp.warning(self, Constants.app_title, "Analyze task failed.")
        else:
            progress_bar.setValue(100)
            progress_bar.setFormat("Progress: Finished")
            QtCore.QCoreApplication.processEvents()

        try:
            proxy.setParentItem(None)
            scene = proxy.scene()
            if scene is not None:
                scene.removeItem(proxy)
        except RuntimeError:
            pass

        self._analyze_overlay = None

    def _show_qmodel_plot_overlay(self) -> None:
        """Embeds a dimming layer and progress overlay into the main graph widget.

        This method initializes a visual overlay for QModel inference. Unlike the
        analysis plot, this does not replace the widget; instead, it layers a
        semi-transparent `QGraphicsRectItem` over the existing plot to "dim" it,
        then places a progress bar and label on top.

        The dimming rectangle and the progress widget are both parented to the
        `PlotItem`'s graphics item and managed via a tracking tuple for
        dynamic resizing and eventual removal.

        Note:
            Uses a single-shot timer to execute centering logic (`_center`)
            to ensure that the `ViewBox` geometry is fully calculated before
            the dimming rectangle is drawn.
        """
        self._hide_qmodel_plot_overlay()

        plot_item = self.graphWidget.getPlotItem()
        vb = plot_item.getViewBox()

        #  Dimming rect
        dim_rect = QtWidgets.QGraphicsRectItem()
        dim_rect.setBrush(QtGui.QBrush(QtGui.QColor(255, 255, 255, 160)))
        dim_rect.setPen(QtGui.QPen(QtCore.Qt.NoPen))
        dim_rect.setParentItem(plot_item.graphicsItem())
        dim_rect.setZValue(999)

        # Progress container
        container = QtWidgets.QWidget()
        container.setFixedSize(320, 62)
        container.setStyleSheet(
            "QWidget {"
            "  background: rgba(255, 255, 255, 0);"
            "}"
            "QLabel {"
            "  background: transparent;"
            "  border: none;"
            "  font-size: 10pt;"
            "  color: #333333;"
            "}"
            "QProgressBar {"
            "  border: none;"
            "  border-radius: 3px;"
            "  background: #e8f4fb;"
            "}"
            "QProgressBar::chunk {"
            "  background: #2E9BDA;"
            "  border-radius: 3px;"
            "}"
        )

        layout = QtWidgets.QVBoxLayout(container)
        layout.setContentsMargins(14, 8, 14, 8)
        layout.setSpacing(6)

        status_label = QtWidgets.QLabel("Auto-fitting points\u2026")
        status_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)

        progress_bar = QtWidgets.QProgressBar()
        progress_bar.setRange(0, 0)
        progress_bar.setTextVisible(False)
        progress_bar.setFixedHeight(6)

        layout.addWidget(status_label)
        layout.addWidget(progress_bar)

        proxy = QtWidgets.QGraphicsProxyWidget()
        proxy.setWidget(container)
        proxy.setParentItem(plot_item.graphicsItem())
        proxy.setZValue(1000)

        def _center() -> None:
            try:
                vb_rect = vb.mapRectToItem(plot_item.graphicsItem(), vb.boundingRect())
                dim_rect.setRect(vb_rect)
                pw = proxy.boundingRect().width()
                ph = proxy.boundingRect().height()
                proxy.setPos(
                    vb_rect.x() + (vb_rect.width() - pw) / 2.0,
                    vb_rect.y() + (vb_rect.height() - ph) / 2.0,
                )
            except RuntimeError:
                pass

        QtCore.QTimer.singleShot(0, _center)

        self._qmodel_overlay = (proxy, dim_rect, progress_bar, status_label)

    def _update_qmodel_plot_overlay(
        self, pct: int, status: str, is_error: bool = False
    ) -> None:
        """Updates the QModel overlay with smoothed progress and status text.

        This method implements a animation pattern to decouple
        the UI refresh rate from the worker signal frequency. It uses a
        high-precision range (0-10,000) and a 60 FPS timer to animate the
        progress bar toward the target value using a liquid ease-out effect
        (interpolating 10% of the remaining distance per frame).

        The animation protects the UI from 'jitter' caused by rapid, successive
        progress updates from the inference worker.

        Args:
            pct: The current progress percentage (0-100). The visual target
                is capped at 99 internally until the hide method is called.
            status: A human-readable string describing the current inference
                step.
            is_error: If True, forces the overlay to treat the state as a failure,
        """
        overlay = getattr(self, "_qmodel_overlay", None)
        if overlay is None:
            return

        proxy, dim_rect, progress_bar, status_label = overlay
        error_detected = (
            is_error or "error" in status.lower() or "failed" in status.lower()
        )
        is_finished = pct >= 100 or error_detected

        if pct > 0 and progress_bar.maximum() == 0:
            progress_bar.setRange(0, 10000)
        target_value = 10000 if is_finished else int(min(pct, 99) * 100)

        if not hasattr(progress_bar, "_chase_timer"):
            progress_bar._target_value = 0
            progress_bar._current_float = float(progress_bar.value())
            progress_bar._chase_timer = QtCore.QTimer()
            progress_bar._chase_timer.setInterval(16)

            def chase_target():
                diff = progress_bar._target_value - progress_bar._current_float

                if abs(diff) < 5.0:
                    progress_bar._current_float = float(progress_bar._target_value)
                    progress_bar.setValue(int(progress_bar._current_float))
                    progress_bar._chase_timer.stop()
                else:
                    progress_bar._current_float += diff * 0.10
                    progress_bar.setValue(int(progress_bar._current_float))

            progress_bar._chase_timer.timeout.connect(chase_target)

        progress_bar._target_value = target_value
        if not progress_bar._chase_timer.isActive():
            progress_bar._chase_timer.start()

        if status and len(status):
            status_label.setText(status)

        QtCore.QCoreApplication.processEvents()
        if is_finished:
            if getattr(self, "_qmodel_is_fading", False):
                return
            self._qmodel_is_fading = True

            if error_detected:
                progress_bar.setStyleSheet(
                    "QProgressBar { border: none; border-radius: 3px; background: #ffe6e6; }"
                    "QProgressBar::chunk { background: #DA2E2E; border-radius: 3px; }"
                )

            anim = QtCore.QVariantAnimation()
            anim.setDuration(400)
            anim.setStartValue(1.0)
            anim.setEndValue(0.0)

            def update_opacity(val: float):
                proxy.setOpacity(val)
                dim_rect.setOpacity(val)

            anim.valueChanged.connect(update_opacity)
            anim.finished.connect(
                lambda: self._hide_qmodel_plot_overlay(failed=error_detected)
            )
            anim.finished.connect(lambda: setattr(self, "_qmodel_is_fading", False))

            self._qmodel_fade_anim = anim

            QtCore.QTimer.singleShot(800, anim.start)

    def _hide_qmodel_plot_overlay(self, failed: bool = False) -> None:
        """Removes the QModel dimming layer and progress overlay.

        This method performs a comprehensive cleanup of the QModel UI state. It
        stops the internal animation timer (Target Chaser), optionally snaps
        the progress bar to 100% on success, and removes both the
        `QGraphicsProxyWidget` and the `QGraphicsRectItem` from the scene.

        Args:
            failed: If True, skips the 100% progress snap and displays a
                warning popup. Defaults to False.
        """
        overlay = getattr(self, "_qmodel_overlay", None)
        if overlay is None:
            return

        proxy, dim_rect, progress_bar, _status_label = overlay
        if hasattr(progress_bar, "_chase_timer"):
            progress_bar._chase_timer.stop()
        if not failed and progress_bar.maximum() > 0:
            progress_bar.setValue(10000)
            QtCore.QCoreApplication.processEvents()

        for item in (proxy, dim_rect):
            try:
                item.setParentItem(None)
                scene = item.scene()
                if scene is not None:
                    scene.removeItem(item)
            except RuntimeError:
                pass

        self._qmodel_overlay = None

        if failed:
            PopUp.warning(self, Constants.app_title, "QModel inference failed.")

    def _validate_run(self):
        """
        Validate current text against available items. Clear if not matching.
        """
        current = self.cBox_Runs.currentText()
        # Only accept exact matches
        if self.cBox_Runs.findText(current, Qt.MatchExactly) == -1:
            # Invalid entry: reset
            self.cBox_Runs.setCurrentIndex(-1)
            self.cBox_Runs.clearEditText()

    # def hideSelectTool(self, event):
    #     self.AI_SelectTool_Frame.hide()

    def get_results_split_auto_sizes(self, setMinimumWidth=True):
        tableWidget = self.results_split.widget(0).findChild(QtWidgets.QTableWidget)
        full_width = self.results_split.width()
        min_width = tableWidget.verticalHeader().width() + 6  # +6 seems to be needed
        min_width += tableWidget.verticalScrollBar().width()
        for i in range(tableWidget.columnCount()):
            # seems to include gridline
            min_width += tableWidget.columnWidth(i)
            if i == 0 and setMinimumWidth:
                tableWidget.setMinimumWidth(min_width)
        setSizes = [min_width, full_width - min_width]
        return setSizes

    def update_custom_pois(self):
        new_pois = self.custom_poi_text.text()
        new_pois = (
            new_pois.replace("[", "").replace("]", "").replace(",", "")
        )  # remove array chars: '[],'
        new_pois = np.fromstring(
            new_pois, sep=" "
        ).tolist()  # convert string to numpy array and then to a list
        Log.w(f"Set Custom POIs: {new_pois}")
        for px, pm in enumerate(self.poi_markers):
            try:
                index = self.xs[int(new_pois[px])]
                if pm.value() != index:
                    Log.d(f"Moving marker {px} to position {index}")
                    self.detect_change()
                    self.poi_markers[px].setValue(index)
                    self.poi_markers[px].sigPositionChangeFinished.emit(
                        self.poi_markers[px]
                    )
                else:
                    Log.d(f"Moving marker {px} not required. Already there.")
            except Exception as e:
                Log.e(f"Moving marker {px} failed: {str(e)}")

    def showRunsFromAllDevices_clicked(self):
        self.cBox_Devices.setEnabled(not self.showRunsFromAllDevices.isChecked())
        self.update_run(self.cBox_Devices.currentIndex())

    def switch_user_at_sign_time(self):
        new_username, new_initials, new_userrole = UserProfiles.change(
            UserRoles.ANALYZE
        )
        if UserProfiles.check(UserRoles(new_userrole), UserRoles.ANALYZE):
            if self.username != new_username:
                self.username = new_username
                self.initials = new_initials
                self.signedInAs.setText(self.username)
                self.signerInit.setText(f"Initials: <b>{self.initials}</b>")
                self.parent.signature_received = False
                self.parent.signature_required = True
                self.sign.setReadOnly(False)
                self.sign.setMaxLength(4)
                self.sign.clear()

                Log.d("User name changed. Changing sign-in user info.")
                self.parent.ControlsWin.username.setText(f"User: {new_username}")
                self.parent.ControlsWin.userrole = UserRoles(new_userrole)
                self.parent.ControlsWin.signinout.setText("&Sign Out")
                self.parent.ControlsWin.ui1.tool_User.setText(new_username)
                self.parent.AnalyzeProc.tool_User.setText(new_username)
                if self.parent.ControlsWin.userrole != UserRoles.ADMIN:
                    self.parent.ControlsWin.manage.setText("&Change Password...")
            else:
                Log.d(
                    "User switched users to the same user profile. Nothing to change."
                )
            # PopUp.warning(self, Constants.app_title, "User has been switched.\n\nPlease sign now.")
        # elif new_username == None and new_initials == None and new_userrole == 0:
        else:
            if new_username == None and not UserProfiles.session_info()[0]:
                Log.d("User session invalidated. Switch users credentials incorrect.")
                self.parent.ControlsWin.username.setText("User: [NONE]")
                self.parent.ControlsWin.userrole = UserRoles.NONE
                self.parent.ControlsWin.signinout.setText("&Sign In")
                self.parent.ControlsWin.manage.setText("&Manage Users...")
                self.parent.ControlsWin.ui1.tool_User.setText("Anonymous")
                self.parent.AnalyzeProc.tool_User.setText("Anonymous")
                PopUp.warning(
                    self,
                    Constants.app_title,
                    "User has not been switched.\n\nReason: Not authenticated.",
                )
            if new_username != None and UserProfiles.session_info()[0]:
                Log.d("User name changed. Changing sign-in user info.")
                self.parent.ControlsWin.username.setText(f"User: {new_username}")
                self.parent.ControlsWin.userrole = UserRoles(new_userrole)
                self.parent.ControlsWin.signinout.setText("&Sign Out")
                self.parent.ControlsWin.ui1.tool_User.setText(new_username)
                self.parent.AnalyzeProc.tool_User.setText(new_username)
                if self.parent.ControlsWin.userrole != UserRoles.ADMIN:
                    self.parent.ControlsWin.manage.setText("&Change Password...")
                PopUp.warning(
                    self,
                    Constants.app_title,
                    "User has not been switched.\n\nReason: Not authorized.",
                )

            Log.d("User did not authenticate for role to switch users.")

    def action_sort_by_name(self, obj: Any) -> None:
        """Sets the run sorting order to alphabetical by name and updates the UI.

        Updates the internal sort order state to 0 (name), triggers a refresh
        of the run selection combobox, and applies bold CSS styling to the
        'sort by name' label while resetting the 'sort by date' label.

        Args:
            obj (Any): The event object passed by the Qt signal (e.g., a
                QMouseEvent), or None if called programmatically.
        """
        self.sort_order = 0
        self._refresh_cbox_runs()
        self.sort_by_name.setStyleSheet(
            "color: #0D4AAF; text-decoration: none; padding-left: 15px; font-weight: bold;"
        )
        self.sort_by_date.setStyleSheet(
            "color: #0D4AAF; text-decoration: none; padding-left: 15px;"
        )

    def action_sort_by_date(self, obj: Any) -> None:
        """Sets the run sorting order to chronological by date and updates the UI.

        Updates the internal sort order state to 1 (date), triggers a refresh
        of the run selection combobox, and applies bold CSS styling to the
        'sort by date' label while resetting the 'sort by name' label.

        Args:
            obj (Any): The event object passed by the Qt signal (e.g., a
                QMouseEvent), or None if called programmatically.
        """
        self.sort_order = 1
        self._refresh_cbox_runs()
        self.sort_by_name.setStyleSheet(
            "color: #0D4AAF; text-decoration: none; padding-left: 15px;"
        )
        self.sort_by_date.setStyleSheet(
            "color: #0D4AAF; text-decoration: none; padding-left: 15px; font-weight: bold;"
        )

    def action_cancel(self, exit_batched_processing_mode=False):
        if self.hasUnsavedChanges():
            if not PopUp.question(
                self,
                Constants.app_title,
                "You have unsaved changes!\n\nAre you sure you want to cancel without saving?",
            ):
                return

        data, rows, cols = [
            {
                "A": ["", "", "", ""],
                "B": ["", "", "", ""],
                "C": ["", "", "", ""],
                "D": ["", "", "", ""],
            },
            4,
            4,
        ]
        results_table = TableView(data, rows, cols)
        results_figure = pg.PlotWidget()
        results_figure.setBackground("w")
        plot_text = pg.TextItem("", (51, 51, 51), anchor=(0.5, 0.5))
        plot_text.setHtml(
            "<span style='font-size: 10pt'><b>No Results To View</b><br/> \
                            Load a run, follow the prompts to select points,<br/> \
                            and press \"Analyze\" action to view results.</span>"
        )
        it = plot_text.textItem
        option = it.document().defaultTextOption()
        option.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        it.document().setDefaultTextOption(option)
        it.setTextWidth(it.boundingRect().width())
        plot_text.setPos(0.5, 0.5)
        results_figure.addItem(plot_text, ignoreBounds=True)

        self.graphStack.setCurrentIndex(1)
        # self.results_split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.results_split.replaceWidget(0, results_table)
        self.results_split.replaceWidget(1, results_figure)
        # self.graphStack.setCurrentIndex(0)

        # Clear subset for batched processing
        if (
            hasattr(self, "_batched_runs")
            and self._batched_runs
            and exit_batched_processing_mode
        ):
            last_run_in_batch_loaded = False
            if self.cBox_Runs.itemText(self.cBox_Runs.count() - 1) in self._current_run:
                last_run_in_batch_loaded = True
            self._batched_runs = None
            self.showRunsFromAllDevices_clicked()

            if last_run_in_batch_loaded:
                end_reason = "All runs in the batch have been processed."
            else:
                end_reason = "User aborted the batch before it finished."

            PopUp.information(
                self,
                "Batch Processing Mode Ended",
                "You have exited batch processing mode.<br/><br/>"
                + f"<b>REASON: {end_reason}</b>",
            )
            # details="This is either because you have finished processing all runs in the batch " +
            # "or because you clicked \"Close\" while in the middle of processing the batch.")

        self.clear()  # calls self.enable_buttons()

    def action_back(self):
        try:
            self.step_direction = "backwards"
            self.goBack()

        except Exception as e:
            Log.e(f"An error occurred while moving to the prior step: {str(e)}")

            limit = None
            t, v, tb = sys.exc_info()

            a_list = ["Traceback (most recent call last):"]
            a_list = a_list + format_tb(tb, limit)
            a_list.append(f"{t.__name__}: {str(v)}")
            for line in a_list:
                Log.e(line)

        self.enable_buttons()

    def action_next(self):
        try:
            self.step_direction = "forwards"
            self.getPoints()

        except Exception as e:
            Log.e(f"An error occurred while moving to the next step: {str(e)}")

            limit = None
            t, v, tb = sys.exc_info()

            a_list = ["Traceback (most recent call last):"]
            a_list = a_list + format_tb(tb, limit)
            a_list.append(f"{t.__name__}: {str(v)}")
            for line in a_list:
                Log.e(line)

        self.enable_buttons()

    def action_modify(self):
        self.allow_modify = self.tool_Modify.isChecked()
        self.enable_buttons()

        if self.tool_Analyze.isEnabled():
            if self.allow_modify:
                self.gotoStepNum(None, 2)  # step 2: select rough points
            else:
                # self.QModel_widget.hide()
                self.gotoStepNum(None, 9)  # summary

    def action_analyze(self):
        if self.parent.signature_required and (
            self.unsaved_changes or self.model_run_this_load
        ):
            if (
                self.parent.signature_received is False
                and self.sign_do_not_ask.isChecked()
            ):
                Log.w(
                    f"Signing ANALYZE with initials {self.initials} (not asking again)"
                )
                self.parent.signed_at = dt.datetime.now().isoformat()
                self.parent.signature_received = True  # Do not ask again this session
            if not self.parent.signature_received:
                if self.signForm.isVisible():
                    self.signForm.hide()
                self.signedInAs.setText(self.username)
                self.signerInit.setText(f"Initials: <b>{self.initials}</b>")

                self.signForm.adjustSize()
                screen = QtWidgets.QDesktopWidget().availableGeometry()
                left = int((screen.width() - self.signForm.sizeHint().width()) / 2) + 50
                top = (
                    int((screen.height() - self.signForm.sizeHint().height()) / 2) - 50
                )
                self.signForm.move(left, top)

                self.signForm.setVisible(True)
                self.sign.setFocus()
                return

        if self.sign_do_not_ask.isChecked():
            session_key_path = os.path.join(Constants.user_profiles_path, "session.key")
            if os.path.exists(session_key_path):
                with open(session_key_path, "r") as f:
                    session_key = f.readline()
                if not os.path.exists(Constants.auto_sign_key_path):
                    with open(Constants.auto_sign_key_path, "w") as f:
                        f.write(session_key)

        try:
            self.moved_markers = [False, False, False, False, False, False]
            self.enable_buttons(False, False)
            results_figure = pg.PlotWidget()
            results_figure.setBackground("w")
            # 'results_split' must be shown prior to replacing
            self.graphStack.setCurrentIndex(1)
            self.results_split.replaceWidget(1, results_figure)
            self.stateStep = 6  # skip to show
            self.getPoints()  # show summary
            self.getPoints()  # show analysis

        except Exception as e:
            Log.e(f"An error occurred while analyzing the selected run: {str(e)}")

            limit = None
            t, v, tb = sys.exc_info()

            a_list = ["Traceback (most recent call last):"]
            a_list = a_list + format_tb(tb, limit)
            a_list.append(f"{t.__name__}: {str(v)}")
            for line in a_list:
                Log.e(line)

    def action_advanced(self, obj):
        if self.advancedwidget.isVisible():
            self.advancedwidget.hide()

        try:
            poi_vals = []
            for pm in self.poi_markers:
                cur_val = pm.value()
                cur_idx = next(x for x, y in enumerate(self.xs) if y >= cur_val)
                poi_vals.append(cur_idx)
            poi_vals.sort()
            self.custom_poi_text.setText(f"{poi_vals}")
        except Exception as e:
            Log.e(
                "Error: An exception occurred while pre-filling current POIs. Is a run even loaded?"
            )
            Log.e(f"Error Details: {str(e)}")

        self.advancedwidget.move(0, 0)
        self.advancedwidget.show()
        # QtWidgets.QWhatsThis.enterWhatsThisMode()
        # QtWidgets.QWhatsThis.showText(
        #     QtCore.QPoint(int(self.advancedwidget.width() / 2), int(self.advancedwidget.height() * (2/3))),
        #     self.advancedwidget.whatsThis(),
        #     self.advancedwidget)

    def enable_buttons(self, refocus: bool = True, enable: bool = True) -> None:
        """Enables or disables UI buttons based on the current state.

        This function adjusts the availability of various UI buttons based on, the presence of an XML path,
        the selected run, the current step in the state machine, whether modifications are allowed, or Whether the
        system is busy.

        Args:
            refocus (bool, optional): If True, refocuses the UI on `graphWidget2`. Defaults to True.
            enable (bool, optional): If False, disables all buttons (e.g., during processing). Defaults to True.

        Behavior:
        - If `enable` is False, all buttons are disabled.
        - The "Modify" button state is toggled based on whether `enable_cancel` is True and `enable_analyze` is False.
        - Navigation buttons ("Back" and "Next") are disabled if modifications are not allowed.
        - "Advanced" options are only enabled when `enable_cancel` is True.
        """
        # Determine initial button states
        enable_load = (
            bool(self.cBox_Runs.currentText().strip())
            and self.cBox_Runs.currentText() != "No Runs Found"
        )
        enable_rescan = enable
        enable_cancel = enable_info = enable_modify = self.xml_path is not None
        enable_back = self.stateStep >= 0
        enable_next = enable_cancel and self.stateStep < 7
        enable_analyze = len(self.poi_markers) > 2

        # If disabled globally (e.g., busy state), disable everything
        if not enable:
            enable_load = enable_rescan = enable_info = enable_cancel = enable_back = (
                enable_next
            ) = enable_modify = enable_analyze = False

        # Handle tool_Modify state
        if enable_cancel and not enable_analyze:
            if not self.tool_Modify.isChecked():
                self.tool_Modify.setChecked(True)
                self.tool_Modify.clicked.emit()
                self.allow_modify = True
        elif not enable_cancel:
            if self.tool_Modify.isChecked():
                self.tool_Modify.setChecked(False)
                self.tool_Modify.clicked.emit()
                self.allow_modify = False

        # If modification is not allowed, disable navigation buttons
        if not self.allow_modify:
            enable_back = enable_next = False

        # Apply button states
        self.tBtn_Load.setEnabled(enable_load)
        self.tBtn_Rescan.setEnabled(enable_rescan)
        self.tBtn_Info.setEnabled(enable_info)
        self.tool_Cancel.setEnabled(enable_cancel)
        self.tool_Back.setEnabled(enable_back)
        self.tool_Next.setEnabled(enable_next)
        self.tool_Modify.setEnabled(enable_modify)
        self.tool_Analyze.setEnabled(enable_analyze)

        # Handle advanced tool enabling
        self.tool_Advanced.setEnabled(enable_cancel)

        # Handle predict tool enabling
        self.tBtn_Predict.setEnabled(enable_info)

        # Refocus if required
        if refocus:
            self.graphWidget2.setFocus()

    def use_difference_factor_optimizer(self, object):
        """
        Adjusts the difference factor based on the state of the curve optimizer checkbox.

        If the curve optimizer checkbox is not checked, this method resets the
        diff factor to the default value specified in `Constants.default_diff_factor`.
        It then updates the new diff factor value by calling `self.set_new_diff_factor()`.

        Args:
            object (QWidget): The widget or object interacting with this method. Typically,
                this could represent the checkbox or related UI component triggering the event.
        """
        if not self.difference_factor_optimizer_checkbox.isChecked():
            self.tbox_diff_factor.setText(f"{Constants.default_diff_factor:1.3f}")
        self.set_new_diff_factor()

    def use_drop_effect_interpolation(self, object):
        try:
            self.action_cancel()  # ask if they mean it if there are unsaved changes
            if not self.hasUnsavedChanges():  # only proceed if they say yes
                try:
                    self.diff_factor = round(float(self.tbox_diff_factor.text()), 3)
                    Log.d(f"Difference Factor = {self.diff_factor}")
                except:
                    if hasattr(self, "diff_factor"):
                        del (
                            self.diff_factor
                        )  # unset to revert to default auto-calc value
                        Log.d("Difference Factor deleted")
                self.load_run()  # refresh plots to show new diff factor
        except:
            Log.e("Failed to set new difference factor!")

    def use_drop_effect_cancelation(self, object):
        try:
            self.diff_factor = round(float(self.tbox_diff_factor.text()), 3)
            Log.d(f"Difference Factor = {self.diff_factor}")
        except:
            if hasattr(self, "diff_factor"):
                del (
                    self.diff_factor
                )  # unset to revert to default auto-calc value
                Log.d("Difference Factor deleted")
        try:
            # Recompute from source data, not arrays corrected by a prior refresh.
            source_data = getattr(self, "_drop_effect_source_data", None)
            if source_data is None or source_data[0] != self.loaded_datapath:
                (
                    relative_time,
                    _,
                    resonance_frequency,
                    dissipation,
                ) = self._load_run_data(self.loaded_datapath)
                source_data = (
                    self.loaded_datapath,
                    relative_time.copy(),
                    resonance_frequency.copy(),
                    dissipation.copy(),
                )
                self._drop_effect_source_data = source_data

            _, relative_time, resonance_frequency, dissipation = source_data
            relative_time = relative_time.copy()
            resonance_frequency = resonance_frequency.copy()
            dissipation = dissipation.copy()
            poi_vals = []

            for pm in self.poi_markers:  # already sorted
                cur_val = pm.value()
                cur_idx = next(x for x, y in enumerate(self.xs) if y >= cur_val)
                poi_vals.append(cur_idx)

            dissipation, resonance_frequency = self._apply_signal_corrections(
                dissipation,
                resonance_frequency,
                poi_vals,
                operation="in-place-refresh",
            )

            curves, start_stop = self._compute_signal_curves(
                relative_time,
                resonance_frequency,
                dissipation,
                poi_vals,
                savgol_filter,
                argrelextrema,
            )

            curves = self._recover_missing_curves(
                curves, relative_time, resonance_frequency, dissipation, savgol_filter
            )

            self._render_analysis_plots(
                curves, poi_vals, start_stop, render_inplace=True
            )
            self._save_analysis_state(
                curves, relative_time, resonance_frequency, dissipation
            )
        except Exception as e:
            Log.e(f"ERROR: Unable to update curves dynamically, {e}")
            self.action_cancel()  # ask if they mean it if there are unsaved changes
            self.load_run()  # refresh plots to show new diff factor

    def set_new_diff_factor(self):
        """
        Validates and sets a new difference factor based on user input.

        This method checks if the input in `tbox_diff_factor` is valid and within
        the acceptable range defined by `self.validFactor`. If valid, it confirms
        any unsaved changes before proceeding to update the `diff_factor` with the
        provided input. If the input is invalid, it logs an error message. After
        updating the difference factor, it refreshes the plots by calling `self.load_run()`.

        Raises an error if the process fails.

        Behavior:
            - If `tbox_diff_factor` input is invalid:
                - Logs an error message.
                - Exits without making changes.
            - If there are unsaved changes:
                - Calls `self.action_cancel()` to confirm changes.
            - If confirmed:
                - Updates `diff_factor` with the validated input value.
                - If input parsing fails, reverts to the default auto-calculated value.
                - Logs the updated or reverted state.
            - Refreshes the plots to reflect the new difference factor.

        Exceptions:
            Logs an error message if setting the new difference factor fails.

        """
        try:
            if not self.tbox_diff_factor.hasAcceptableInput():
                Log.e(
                    "Input Error: Difference Factor must be between {} and {}.".format(
                        self.validFactor.bottom(), self.validFactor.top()
                    )
                )
                return

            self.action_cancel()  # ask if they mean it if there are unsaved changes
            if not self.hasUnsavedChanges():  # only proceed if they say yes
                try:
                    self.diff_factor = round(float(self.tbox_diff_factor.text()), 3)
                    Log.d(f"Difference Factor = {self.diff_factor}")
                except:
                    if hasattr(self, "diff_factor"):
                        del (
                            self.diff_factor
                        )  # unset to revert to default auto-calc value
                        Log.d("Difference Factor deleted")
                self.load_run()  # refresh plots to show new diff factor
        except:
            Log.e("Failed to set new difference factor!")

    def set_new_ch_thick(self):
        try:
            if not self.tbox_ch_thick.hasAcceptableInput():
                Log.e(
                    "Input Error: Channel Thickness must be between {} and {}.".format(
                        self.validThickness.bottom(), self.validThickness.top()
                    )
                )
                return

            Constants.channel_thickness = float(self.tbox_ch_thick.text())
            Log.d(f"Channel thickness = {Constants.channel_thickness}")
        except:
            Log.e("Failed to set new channel thickness!")

    def set_new_prediction_model(self, text):
        index = len(Constants.list_predict_models) - 1
        default = Constants.list_predict_models[index]
        if text in Constants.list_predict_models:
            index = Constants.list_predict_models.index(text)
        else:
            Log.e(TAG, f"Unknown predict model '{text}', using default '{default}'")
        try:
            # these flags are set above `index` as a fallback option
            Constants.ModelData_predict = True if index >= 0 else False
            Constants.QModel4_predict = True if index >= 1 else False
            Constants.QModel6_predict = True if index >= 2 else False
            Constants.QModel7_predict = True if index >= 3 else False
        except:
            Log.e(TAG, "Failed to set new prediction model flags in Constants.py")
        try:
            self.cBox_Models.setCurrentIndex(index)
        except:
            Log.e(TAG, "Failed to set model dropdown menu in Advanced Settings")
        try:
            self.parent.ControlsWin.q_version_v1.setChecked(
                True if index == 0 else False
            )
            self.parent.ControlsWin.q_version_v4.setChecked(
                True if index == 1 else False
            )
            self.parent.ControlsWin.q_version_v6.setChecked(
                True if index == 2 else False
            )
            self.parent.ControlsWin.q_version_v7.setChecked(
                True if index == 3 else False
            )
        except:
            Log.e(TAG, "Failed to check the selected prediction model in the Help menu")

    def _update_progress_value(self, value=0, status=None):
        pct = self.progressBar.value()
        if status != None:
            self.progressBar.setValue(value)
            self.progressBar.setFormat(status)
        elif pct == 0 and self.graphStack.currentIndex() == 0:
            self.progressBar.setFormat("Progress: Not Started")
        elif pct == 100:
            self.progressBar.setFormat("Progress: Finished")
        else:
            if self.analyzer_task.isRunning():
                pass  # see _update_analyze_progress() # self.progressBar.setFormat("Progress: %p%")
            elif (
                self.graphStack.currentIndex() == 1
                and self.analyze_work.exitCode() == False
            ):
                self.progressBar.setFormat(
                    "Status: Exception during Analyze Task! (See Console for details)"
                )
                self.progress_value_steps = []
            else:
                self.progressBar.setFormat("Loading...")
        self.progressBar.repaint()

    def _update_analyze_progress(self, value, status):
        if not hasattr(self, "progress_value_scanning"):
            self.progress_value_scanning = False
        if not hasattr(self, "progress_status_step"):
            self.progress_status_step = {}
        if not value > 0:
            self.progress_status_step.clear()
        start = self.progressBar.value() + 1 if value else 0
        stops = (
            min(100, value + 25) if value < 99 else value + 1
        )  # 0-98:+25(100); 99-100:+1
        self.progress_value_steps = list(
            range(start, stops, 1 if start < stops else -1)
        )
        self.raw_val = value
        if not status in self.progress_status_step:
            self.progress_status_step[value] = status
        if not self.progress_value_scanning:
            self.progress_value_scanning = True
            self._step_to_next_value()
        elif self.analyzer_task.isRunning():
            for key in list(self.progress_status_step.keys())[
                ::-1
            ]:  # iterate keys in reverse order
                # print(f"Check key {key} against value {value}")
                if value >= key:
                    status = self.progress_status_step.get(key)
                    # print(f"Setting status {status} @ value {key}...")
                    self.progressBar.setFormat(f"{status} %p%")
                    break  # stop after finding valid current status label
        self.progressBar.repaint()

    def _step_to_next_value(self):
        if True:
            # NOTE: 'speed' starts slow and ends fast (1, not 0)
            # <-- enter 'found' count when you search for "progress.emit" (including this one)
            total_steps = 9
            speed = max(
                1, int((total_steps - len(self.progress_status_step)) / 2)
            )  # larger numbers mean slower progressBar speed
            go_slow = len(self.progress_value_steps) < 25
            if len(self.progress_value_steps) == 0:
                self.progress_value_steps.append(100)
            if not self.analyzer_task.isRunning():
                # force fast
                speed = 0 if self.progress_value_steps[-1] > 99 else 1
            if self.progress_value_steps[-1] > 99:
                go_slow = False  # force fast
            value = self.progress_value_steps.pop(0)
            # value in self.progress_status_step.keys():
            if not self.analyzer_task.isRunning():
                keys = list(self.progress_status_step.keys())[::-1]  # in reverse order
                status = self.progress_status_step.get(
                    keys[0]
                )  # most recent label # .get(value)
                self.progressFormat.emit(str(f"{status} %p%"))
                # self.progressBar.setFormat(f"{status} %p%")
            if not self.analyzer_task.isRunning():
                if value != 100:
                    value *= 2
                    value = min(99, value)
            else:
                # progress_value_steps[-1]
                value = max(value, self.raw_val - 5)
            self.progressValue.emit(int(value))
            # self.progressBar.setValue(value)
            # Log.w(f"value={self.progressBar.value()}")
            self.progressUpdate.emit()
        if len(self.progress_value_steps):
            wait_time = 0.1 * speed if go_slow else 0.01 * speed
            # if wait_time > 0:
            #     sleep(wait_time)
            QtCore.QTimer.singleShot(int(1000 * wait_time), self._step_to_next_value)
        else:
            self.progress_value_scanning = False

    def hasUnsavedChanges(self):
        if hasattr(self, "unsaved_changes"):
            return self.unsaved_changes
        else:
            return False

    def isBusy(self) -> bool:
        if hasattr(self, "analyze_work"):
            if self.analyze_work.is_running():
                return True
        return False

    def rescanRuns(self):
        if self.hasUnsavedChanges():
            if not PopUp.question(
                self,
                Constants.app_title,
                "You have unsaved changes!\n\nAre you sure you want to refresh without saving?",
            ):
                return

        self.scan_for_most_recent_run = True
        self.reset()

    def reset(self):
        self.cBox_Devices.clear()

        # Rescan device folders from user preference path
        for _, dirs, _ in os.walk(os.path.join(Constants.log_prefer_path)):
            if "_unnamed" in dirs:
                dirs.remove("_unnamed")
            self.parent.data_devices = dirs  # show all available devices in logged data
            break

        self.cBox_Devices.addItems(self.parent.data_devices)
        # self.cBox_Devices.setFixedWidth(self.cBox_Devices.sizeHint().width())

        self.analyzer_task = QtCore.QThread()

        # Clear out any cached run info
        self.run_timestamps = {}
        self.run_devices = {}
        self.run_names = {}

        # find most recent device run
        if self.scan_for_most_recent_run:
            self.scan_for_most_recent_run = False
            # call as timer to allow repaint of Analyze view mode
            QtCore.QTimer.singleShot(500, self.find_most_recent_run)

        self.action_sort_by_date(None)  # dummy 'obj' passed

        self.username = None
        self.initials = None

        self.clear()

    def clear(self):
        self.text_Created.clear()
        self.graphWidget.clear()
        self.graphWidget.setTitle(None)
        self.graphWidget.showGrid(x=False, y=False)
        self.graphWidget1.clear()
        self.graphWidget1.setTitle(None)
        self.graphWidget1.showGrid(x=False, y=False)
        self.graphWidget2.clear()
        self.graphWidget2.setTitle(None)
        self.graphWidget2.showGrid(x=False, y=False)
        self.graphWidget3.clear()
        self.graphWidget3.setTitle(None)
        self.graphWidget3.showGrid(x=False, y=False)
        self.graphStack.setCurrentIndex(0)
        self.lowerGraphs.setVisible(False)
        self.btn_Back.setEnabled(False)
        self.btn_Next.setEnabled(False)
        self.sign.setReadOnly(False)
        self.signForm.setVisible(False)
        self.sign.setMaxLength(4)
        self.sign.clear()

        self.progressBar.setValue(0)  # Not started
        # self.QModel_widget.hide()
        self.setDotStepMarkers(0)

        self.stateStep = -1
        self.poi_markers = []
        self.xml_path = None  # used to indicate whether a run is loaded
        self.unsaved_changes = False
        self.parent.signed_at = "[NEVER]"
        self.parent.signature_required = True  # secure assumption, set on load
        self.parent.signature_received = False
        self.model_result = -1
        self.model_candidates = None
        self.model_engine = "None"

        self._annotate_welcome_text()
        self.check_user_info()
        self.enable_buttons()

        self.parent.viewTutorialPage([5, 6])  # analyze / prior results

    def _annotate_welcome_text(self):
        self._text5 = pg.TextItem("", (51, 51, 51), anchor=(0.5, 0.5))
        self._text5.setHtml(
            "<span style='font-size: 10pt'>Please \"Load\" a run from the menu above to perform data analysis. </span>"
        )
        self._text6 = pg.TextItem("", (51, 51, 51), anchor=(0.5, 0.5))
        self._text6.setHtml(
            "<span style='font-size: 10pt'>Prior point selections (if any) will be loaded from saved data. </span>"
        )
        self._text5.setPos(0.5, 0.55)
        self._text6.setPos(0.5, 0.45)
        self.graphWidget.addItem(self._text5, ignoreBounds=True)
        self.graphWidget.addItem(self._text6, ignoreBounds=True)
        self.graphWidget.setXRange(min=0, max=1)
        self.graphWidget.setYRange(min=0, max=1)

    def closeEvent(self, event):
        if self.unsaved_changes:
            if not PopUp.question(
                self,
                Constants.app_title,
                "You have unsaved changes!\n\nAre you sure you want to close this window?",
                False,
            ):
                event.ignore()

    def check_user_info(self):
        # get active session info, if available
        active, info = UserProfiles.session_info()
        if active:
            self.parent.signature_required = True
            self.parent.signature_received = False
            self.username, self.initials = info[0], info[1]
        else:
            self.parent.signature_required = False

    def detect_change(self):
        if not self.unsaved_changes:
            Log.d("There are unsaved changes detected.")
        if self.parent.signature_received:
            self.parent.signature_received = False
            self.sign.setReadOnly(False)
            self.sign.setMaxLength(4)
            self.sign.clear()
        self.unsaved_changes = True

    def sign_edit(self):
        if self.sign.text().upper() == self.initials:
            sign_text = f"{self.username} ({self.sign.text().upper()})"
            self.sign.setMaxLength(len(sign_text))
            self.sign.setText(sign_text)
            self.sign.setReadOnly(True)
            self.parent.signed_at = dt.datetime.now().isoformat()
            self.parent.signature_received = True
            self.sign_do_not_ask.setEnabled(True)

    def text_transform(self):
        text = self.sign.text()
        if len(text) in [1, 2, 3, 4]:  # are these initials?
            # will not fire 'textEdited' signal again
            self.sign.setText(text.upper())

    """
    def AI_Prev_Guess(self):
        min_val = 0 if not self.AI_has_starting_values else -1
        cur_val = self.AI_Guess_Idxs[self.AI_SelectTool_At]
        new_val = max(min_val, cur_val - 1)
        self.AI_Guess_Idxs[self.AI_SelectTool_At] = new_val
        self.ai_guess_write_summary_from_cache()

    def AI_Next_Guess(self):
        min_val = 0 if not self.AI_has_starting_values else -1
        max_val = self.AI_Guess_Maxs[self.AI_SelectTool_At]
        cur_val = self.AI_Guess_Idxs[self.AI_SelectTool_At]
        if cur_val < min_val:
            # manually selected point will be lost
            Log.w("Manually selected point was replaced with an AI guess!")
            # Log.w("You will need to re-select the manual point if you want it back.")
            # TODO: Offer warning dialog, and allow to abort if not wanted
        new_val = min(max_val - 1, cur_val + 1)
        self.AI_Guess_Idxs[self.AI_SelectTool_At] = new_val
        self.ai_guess_write_summary_from_cache()

    def ai_guess_write_summary_from_cache(self):
        error = False
        px = self.AI_SelectTool_At
        try:
            min_val = 0 if not self.AI_has_starting_values else -1
            cur_val = self.AI_Guess_Idxs[px]
            max_val = self.AI_Guess_Maxs[px]
            if cur_val == -1:
                if self.AI_has_starting_values:
                    marker_xs = self.AI_Start_Vals[px]
                else:
                    marker_xs = self.poi_markers[px].value()
            elif (
                self.moved_markers[px] and "manual" not in self.ai_score.text(
                ).lower()
            ):  # custom point
                self.moved_markers[px] = False
                cur_val = -1
                self.AI_Guess_Idxs[px] = -1
                marker_xs = self.poi_markers[px].value()
            else:
                try:
                    marker_xs = self.xs[self.model_candidates[px][0][cur_val]]
                except Exception as e:
                    Log.e("ERROR:", e)
                    Log.e(
                        f"Failed to update prediction for POI{px} to guess #{cur_val}"
                    )
            try:
                t_idx = next(x for x, y in enumerate(
                    self.xs) if y >= marker_xs)
                index = self.xs[int(t_idx)]
                if self.poi_markers[px].value() != index:
                    Log.d(f"Moving marker {px} to position {index}")
                    # self.detect_change() # not needed if calling 'sigPositionChangeFinished' on marker move
                    self.AI_moving_marker = True
                    self.poi_markers[px].setValue(index)
                    self.poi_markers[px].sigPositionChangeFinished.emit(
                        self.poi_markers[px]
                    )
                    self.summaryAt(
                        px
                    )  # will recall this function after moving tool to new marker location
                    self.AI_moving_marker = False
                    return
                else:
                    Log.d(f"Moving marker {px} not required. Already there.")
            except Exception as e:
                Log.e(f"Moving marker {px} failed: {str(e)}")
        except Exception as e:
            error = True
            Log.e("AI ERROR:", e)
            cur_val == -1
            min_val = -1
            max_val = 0
            marker_xs = self.poi_markers[px].value()
        if cur_val == -1:
            if self.AI_has_starting_values:
                # marker_xs = self.AI_Start_Vals[px]
                self.ai_score.setText(
                    "ERROR!" if error else "Loaded from prior run")
            else:
                self.ai_score.setText("Manually selected point")
            self.ai_score.adjustSize()
            self.ai_guess.setText(f"AI has {max_val} guesses")
            self.ai_guess.adjustSize()
        else:
            # marker_xs = self.poi_markers[px].value()
            confidence = int(100 * (self.model_candidates[px][1][cur_val]))
            self.ai_score.setText(f"Confidence Score: {confidence}%")
            self.ai_score.adjustSize()
            self.ai_guess.setText(f"Guess #: {cur_val + 1} of {max_val}")
            self.ai_guess.adjustSize()
        self.ai_label.setText(f"Point {px+1} @ {marker_xs:.1f}s")
        self.ai_label.adjustSize()
        enable_prev = cur_val > min_val
        enable_next = cur_val < max_val - 1
        self.ai_backBtn.setEnabled(enable_prev)  # was 'ai_prev'
        self.ai_nextBtn.setEnabled(enable_next)  # was 'ai_next'
        self.graphWidget2.setFocus()  # allow arrow keys to work immediately

    def summaryBack(self):
        if self.stateStep in range(1, 7):
            self.action_back()
        else:
            self.summaryAt(max(0, self.AI_SelectTool_At - 1))

    def summaryNext(self):
        if self.stateStep in range(1, 7):
            self.action_next()
        else:
            self.summaryAt(min(5, self.AI_SelectTool_At + 1))

    def summaryClick(self, event):
        if self.stateStep in range(1, 7):
            if not self.AI_SelectTool_Frame.isVisible():
                self.summaryAt(self.AI_SelectTool_At)
            else:
                Log.d("Ignoring main graph click while not in 'summary' step.")
            return
        mousePoint = None
        if self.graphWidget.sceneBoundingRect().contains(event._scenePos):
            mousePoint = self.graphWidget.getPlotItem().vb.mapSceneToView(
                event._scenePos
            )
        closest_marker = None
        if mousePoint != None and len(self.poi_markers) > 0:
            index = mousePoint.x()
            Log.d(f"Mouse click @ xs = {index}")
            # find nearest POI by X value, show popup there
            closest_delta_xs = self.poi_markers[-1].value()
            for idx, marker in enumerate(self.poi_markers):
                this_delta_xs = abs(marker.value() - index)
                if this_delta_xs < closest_delta_xs:
                    closest_marker = idx
                    closest_delta_xs = this_delta_xs
        if closest_marker != None:
            Log.d(f"Closest marker @ poi = {closest_marker}")
            if self.AI_has_starting_values and not any(self.AI_Guess_Idxs):
                self.AI_Guess_Idxs = [-1, -1, -1, -1, -1, -1]
                self.AI_Start_Vals = []
                for marker in self.poi_markers:
                    self.AI_Start_Vals.append(marker.value())
                self.AI_Start_Vals.sort()
            self.summaryAt(closest_marker)

    def summaryAt(self, idx):
        if not self.AI_SelectTool_Frame.isVisible():
            self.AI_Guess_Maxs = []

            for candidates, confidences in self.model_candidates:
                self.AI_Guess_Maxs.append(len(candidates))
        self.AI_SelectTool_At = idx
        marker_xs = self.poi_markers[idx].value()
        self.ai_guess_write_summary_from_cache()
        self.AI_SelectTool_Body.adjustSize()
        self.ai_backBtn.setFixedHeight(self.AI_SelectTool_Body.height())
        self.ai_nextBtn.setFixedHeight(self.AI_SelectTool_Body.height())
        # self.AI_SelectTool_Frame.setVisible(True) # per issue #25, keep hidden
        self.AI_SelectTool_Frame.adjustSize()
        scene_pos_x = self.graphWidget.getPlotItem().vb.mapViewToScene(
            QtCore.QPointF(marker_xs, 0)
        ).x() - (self.AI_SelectTool_Frame.width() / 2.5)
        scene_pos_y = 153 + (
            (self.graphWidget.height() - self.AI_SelectTool_Frame.height()) / 2
        )
        self.AI_SelectTool_Frame.move(int(scene_pos_x), int(scene_pos_y))
        # enable_back = (self.AI_SelectTool_At > 0) # repurposed these buttons for prev/next guess
        # self.ai_backBtn.setEnabled(enable_back)
        # enable_next = (self.AI_SelectTool_At < 5)
        # self.ai_nextBtn.setEnabled(enable_next)
    """

    def onClick(self, event):
        """
        Handle a mouse click on any of the three plot widgets and move the current POI marker to the clicked x-position.

        If the click occurs inside one of the three graph widgets, the x-coordinate of the click is used to set the corresponding POI marker's value and emit its finished-move signal. The function accounts for the file's removed/hidden third POI by skipping index 2 when mapping the current stateStep to a marker index.

        Parameters:
            event (QEvent): Mouse click event from the plot scene containing the scene position.

        Side effects:
            - Updates self.poi_markers[...] by calling setValue(...) for the selected marker.
            - Emits sigPositionChangeFinished on the moved marker.
        """
        ax1 = self.graphWidget1
        ax2 = self.graphWidget2
        ax3 = self.graphWidget3
        mousePoint = None
        if ax1.sceneBoundingRect().contains(event._scenePos):
            mousePoint = ax1.getPlotItem().vb.mapSceneToView(event._scenePos)
        if ax2.sceneBoundingRect().contains(event._scenePos):
            mousePoint = ax2.getPlotItem().vb.mapSceneToView(event._scenePos)
        if ax3.sceneBoundingRect().contains(event._scenePos):
            mousePoint = ax3.getPlotItem().vb.mapSceneToView(event._scenePos)
        if mousePoint != None:
            px = self._current_visible_poi_index()
            if px < 0 or px >= len(self.poi_markers):
                return
            index = mousePoint.x()
            Log.d(f"Mouse click @ xs = {index}")
            self.poi_markers[px].setValue(index)
            self.poi_markers[px].sigPositionChangeFinished.emit(self.poi_markers[px])

    def eventFilter(self, obj, event):
        if (
            event.type() == QtCore.QEvent.KeyPress
            and obj is self.sign
            and self.sign.hasFocus()
        ):
            if event.key() in [
                QtCore.Qt.Key_Enter,
                QtCore.Qt.Key_Return,
                QtCore.Qt.Key_Space,
            ]:
                if self.parent.signature_received:
                    self.sign_ok.clicked.emit()
            if event.key() == QtCore.Qt.Key_Escape:
                self.sign_cancel.clicked.emit()
        return super().eventFilter(obj, event)

    def keyPressEvent(self, event):
        key = event.key()
        if key in [QtCore.Qt.Key_Enter, QtCore.Qt.Key_Return, QtCore.Qt.Key_Space]:
            if self.tool_Next.isEnabled():
                self.tool_Next.clicked.emit()
            elif self.tool_Analyze.isEnabled():
                self.tool_Analyze.clicked.emit()
        if key == QtCore.Qt.Key_Escape:
            if self.tool_Back.isEnabled():
                self.tool_Back.clicked.emit()
        elif key == QtCore.Qt.Key_Left:
            self.moveCurrentMarker(-1)
        elif key == QtCore.Qt.Key_Right:
            self.moveCurrentMarker(+1)
        elif key == QtCore.Qt.Key_Up:
            self.zoomFinderPlots(0.5)
        elif key == QtCore.Qt.Key_Down:
            self.zoomFinderPlots(2.0)

    def moveCurrentMarker(self, offset):
        """
        Move the currently selected POI marker by a number of index steps within the data x-axis.

        Parameters:
            offset (int): Number of discrete steps to move the marker; positive moves right, negative moves left. The step size is scaled by the current context width.

        Description:
            Computes which POI marker corresponds to the current step (skipping the hidden POI3 index), finds the nearest data index for that marker on self.xs, applies the offset (bounded to the valid index range), updates the marker position to the new x value, and emits the marker's sigPositionChangeFinished signal to trigger any follow-up updates. If no valid marker exists for the current step, the call does nothing.
        """
        px = self._current_visible_poi_index()
        if px < 0 or px >= len(self.poi_markers):
            return
        # 100 steps per window
        offset *= max(1, int(self.getContextWidth()[0] / 50))
        if px in range(0, len(self.poi_markers)):
            cur_val = self.poi_markers[px].value()
            new_idx = next(x for x, y in enumerate(self.xs) if y >= cur_val) + offset
            if new_idx < 0:
                new_idx = 0
            if new_idx >= len(self.xs):
                new_idx = len(self.xs) - 1
            new_val = self.xs[new_idx]
            self.poi_markers[px].setValue(new_val)
            self.poi_markers[px].sigPositionChangeFinished.emit(self.poi_markers[px])
        else:
            pass

    def zoomFinderPlots(self, offset):
        """
        Adjust the finder-plot zoom level by a multiplicative offset and refresh the current POI context.

        This updates self.zoomLevel within safe bounds, applies special initial-clipping adjustments based
        on the current step, and emits a position-change-finished signal for the active POI marker so the
        UI refreshes. Note: the method uses the current step (self.stateStep) to select the marker but
        intentionally skips the hidden POI3 (index 2) when mapping step -> marker.

        Parameters:
            offset (float): Multiplicative zoom factor (e.g., >1 to zoom out, <1 to zoom in).

        Side effects:
            - Mutates self.zoomLevel.
            - Emits self.poi_markers[marker_index].sigPositionChangeFinished to trigger UI updates.
            - Logs warnings when zoom attempts hit configured limits or edge conditions.
        """
        if not hasattr(self, "smooth_factor"):
            Log.d("Ignoring arrow key input when no run is loaded.")
            return
        px = self._current_visible_poi_index()
        if px < 0 or px >= len(self.poi_markers):
            return
        if px in range(0, len(self.poi_markers)):
            was_clipped = self.getContextWidth()[1]
            self.zoomLevel = float(self.zoomLevel * offset)
            is_clipped = self.getContextWidth()[1]
            if was_clipped == True and is_clipped == True:
                # Compute visible ordinal 1..5; POI1/POI2 are the only "early" cases now
                visible_ord = (px if px <= 1 else px - 1) + 1
                if visible_ord <= 2:  # start, end of fill
                    self.zoomLevel = 5 * self.getContextWidth()[0] / self.smooth_factor
                else:  # blips
                    self.zoomLevel = (
                        self.stateStep * self.getContextWidth()[0] / self.smooth_factor
                    )
                Log.d(f"Adjusted initial zoom level to x{self.zoomLevel:2.2f}")
            if was_clipped == False and is_clipped == True:
                # revert to original
                self.zoomLevel = float(self.zoomLevel / offset)
                Log.w("Zoom level at edge limit. Up/down key event ignored.")
            elif self.zoomLevel < 1 / (2**5):
                self.zoomLevel = 1 / (2**5)
                Log.w("Zoom level at lower limit. Up/down key event ignored.")
            elif self.zoomLevel > 1 * (2**5):
                self.zoomLevel = 1 * (2**5)
                Log.w("Zoom level at upper limit. Up/down key event ignored.")
            self.poi_markers[px].sigPositionChangeFinished.emit(self.poi_markers[px])

    def setXmlPath(self, xml_path):
        Log.d(TAG, f"Setting xml filepath to: {xml_path}")
        self.xml_path = xml_path

    def updateDev(self, idx):
        # Disable all toolbar buttons, then selectively re-enable based on state
        self.enable_buttons(False, False)
        if self.xml_path is not None:
            self.tool_Cancel.setEnabled(True)  # enable Cancel
        self.tBtn_Rescan.setEnabled(True)  # enable Rescan
        run = self.cBox_Runs.currentText()
        if len(run.strip()) == 0:
            self.cBox_Runs.setEditable(True)
            self.cBox_Runs.setEnabled(False)
            self.cBox_Runs.setEditText("No Runs Found")
            return
        if self.text_Created.text().endswith(run):
            self.enable_buttons()  # enable ALL buttons
        else:
            self.tBtn_Load.setEnabled(True)  # enable Load
        self.cBox_Runs.setEditable(False)
        self.cBox_Runs.setEnabled(True)
        run = run[0 : run.rfind("(") - 1]
        dev = self.run_devices.get(run)
        if dev != None:
            self.cBox_Devices.setCurrentText(dev)
        else:
            Log.w(f"Device not found for run {run}")

    def updateRunOnChange(self, idx):
        if not self.showRunsFromAllDevices.isChecked():
            self.update_run(idx)

    @staticmethod
    def _scan_run(
        data_device: str, data_folder: str, parse_xml: bool = True
    ) -> Dict[str, Any]:
        """Scans a single run to fetch its file list and extract metadata.

        Worker (thread-safe): for one run, fetches its file list and, if
        parse_xml is True, extracts the 'start' metric and 'run_name'
        parameter from its XML metadata.

        This method uses ElementTree (much faster than minidom on small
        documents) and reports warnings or errors via the returned dictionary
        instead of modifying shared state directly.

        Args:
            data_device (str): The name of the device associated with the run.
            data_folder (str): The specific folder name containing the run data.
            parse_xml (bool, optional): Whether to parse the XML file for
                metadata. Defaults to True.

        Returns:
            Dict[str, Any]: A dictionary containing the scan results. Keys include:
                - "device" (str): The device name.
                - "folder" (str): The folder name.
                - "dict_key" (str): A unique key formatted as "{folder}:{device}".
                - "files" (List[str]): A list of data files (may be empty on error).
                - "timestamp" (Optional[str]): The value of the <metric name="start">.
                - "run_name" (Optional[str]): The value of the <param name="run_name">.
                - "warnings" (List[str]): Warnings to be logged on the UI thread.
                - "error" (Optional[str]): Error messages to be logged via Log.e.
        """
        result = {
            "device": data_device,
            "folder": data_folder,
            "dict_key": f"{data_folder}:{data_device}",
            "files": [],
            "timestamp": None,
            "run_name": None,
            "warnings": [],
            "error": None,
        }

        try:
            data_files = FileStorage.DEV_get_logged_data_files(data_device, data_folder)
            result["files"] = data_files or []

            if not parse_xml:
                return result

            root = None

            zn = os.path.join(
                Constants.log_prefer_path, data_device, data_folder, "audit.zip"
            )
            if FileManager.file_exists(zn):
                with pyzipper.AESZipFile(
                    zn,
                    "r",
                    compression=pyzipper.ZIP_DEFLATED,
                    allowZip64=True,
                    encryption=pyzipper.WZ_AES,
                ) as zf:
                    try:
                        zf.testzip()
                    except Exception:
                        zf.setpassword(hashlib.sha256(zf.comment).hexdigest().encode())
                    files = zf.namelist()
                    xml_filename = next((x for x in files if x.endswith(".xml")), None)
                    if xml_filename is not None:
                        with zf.open(xml_filename, "r") as fh:
                            xml_bytes = fh.read()
                        root = ET.fromstring(xml_bytes)
            else:
                xml_filename = next(
                    (x for x in result["files"] if x.endswith(".xml")), None
                )
                if xml_filename is None:
                    result["warnings"].append(
                        f'WARNING: XML file not found in data files for run "{data_folder}"'
                    )
                    result["warnings"].append(
                        'Unable to parse "Date" without XML file. Treating as "Undated".'
                    )
                else:
                    xml_path = os.path.join(
                        Constants.log_prefer_path,
                        data_device,
                        data_folder,
                        xml_filename,
                    )
                    if os.path.exists(xml_path):
                        root = ET.parse(xml_path).getroot()

            if root is not None:
                for m in root.iter("metric"):
                    if m.get("name") == "start":
                        result["timestamp"] = m.get("value")
                        break
                for p in root.iter("param"):
                    if p.get("name") == "run_name":
                        result["run_name"] = p.get("value")
                        break

        except Exception as e:
            result["error"] = str(e)

        return result

    def _apply_scan_results(
        self,
        scan_results: List[Dict[str, Any]],
        data_device: str,
        unchecked_runs: List[str],
    ) -> None:
        """Merges the background scan results into the shared state dictionaries.

        Iterates through the parsed results from the background thread, logs any
        warnings or errors, and updates the internal state trackers (`run_names`,
        `run_timestamps`, and `run_devices`). Also handles cleaning up runs that
        are empty or no longer exist on the filesystem.

        Args:
            scan_results (List[Dict[str, Any]]): A list of dictionaries containing
                the parsed metadata for each run (typically the output from `_scan_run`).
            data_device (str): The name of the device associated with these runs.
            unchecked_runs (List[str]): A list of dict keys (formatted as
                "{folder}:{device}") representing runs that were previously known
                but need verification of their continued existence.
        """
        for r in scan_results:
            data_folder = r["folder"]
            dict_key = r["dict_key"]
            data_files = r["files"]

            for msg in r["warnings"]:
                Log.w(msg)
            if r["error"] is not None:
                Log.e(f'Error getting timestamp from XML for run "{data_folder}"!')
                Log.d(f"Error message: {r['error']}")

            self.run_names[dict_key] = data_folder

            if self.run_timestamps.get(dict_key) is None:
                if r["timestamp"] is not None:
                    self.run_timestamps[dict_key] = r["timestamp"]
                if r["run_name"] is not None:
                    self.run_names[dict_key] = r["run_name"]
                    self.run_devices[r["run_name"]] = data_device

            if len(data_files) > 0:
                if dict_key in unchecked_runs:
                    unchecked_runs.remove(dict_key)
                if self.run_timestamps.get(dict_key) is None:
                    self.run_timestamps[dict_key] = "0 / No Date"
            else:
                Log.w(f"Removing empty run info ({dict_key})")

            self.run_devices[data_folder] = data_device

        for dict_key in unchecked_runs:
            Log.w(f"Removing missing run info ({dict_key})")
            self.run_timestamps.pop(dict_key, None)

    def _refresh_cbox_runs(self) -> None:
        """Sorts the cached run data and repopulates the UI run selection combobox.

        This method takes the current state of `run_timestamps`, sorts them based on
        the user's selected preference (alphabetical by name or chronological by date),
        and filters them according to the selected device or active batch subsets.
        It then updates the `cBox_Runs` widget and adjusts the UI layout width
        to fit the new content.

        The sorting logic follows:
            - `self.sort_order = 0`: Sort by Name (Ascending)
            - `self.sort_order = 1`: Sort by Date (Descending)
        """
        # Define sorting configuration for readability: {order_index: (sort_key_index, reverse_bool)}
        # item[0] is the dict_key (name-based), item[1] is the timestamp
        sort_config = {
            0: (0, False),
            1: (1, True),
        }  # Name: Ascending  # Date: Descending

        key_idx, is_reverse = sort_config.get(self.sort_order, (1, True))

        # Sort the items based on the current UI selection
        self.sorted_runs: List[Tuple[str, str]] = sorted(
            self.run_timestamps.items(),
            key=lambda item: item[key_idx].lower(),
            reverse=is_reverse,
        )

        display_runs: List[str] = []
        selected_device = self.cBox_Devices.currentText()
        show_all = self.showRunsFromAllDevices.isChecked()

        for dict_key, captured_datetime in self.sorted_runs:
            # Extract device name from f"{folder}:{device}"
            device_name = dict_key.split(":")[-1] if ":" in dict_key else ""
            run_name = self.run_names.get(dict_key, dict_key)

            # Format the date string
            if captured_datetime == "0 / No Date":
                captured_date = "Undated"
            else:
                captured_date = captured_datetime.split("T")[0]

            formatted_display_name = f"{run_name} ({captured_date})"

            # Filter: Check if we are restricted to a specific batch subset
            if (
                hasattr(self, "_batched_runs")
                and self._batched_runs
                and formatted_display_name not in self._batched_runs
            ):
                continue

            # Filter: Check device ownership
            if show_all or selected_device == device_name:
                display_runs.append(formatted_display_name)

        # Update UI Components
        self.cBox_Runs.clear()
        self.cBox_Runs.addItems(display_runs)

        # Reset internal lookup caches if they exist
        if hasattr(self, "_run_to_folder_cache"):
            self._run_to_folder_cache = {}

        # Dynamically resize the combobox and associated widgets
        new_width = max(self.cBox_Runs.sizeHint().width(), 200)
        self.cBox_Runs.setFixedWidth(new_width)
        self.sort_by_widget.setFixedWidth(new_width)

    def find_most_recent_run(self) -> None:
        """Initiates an asynchronous background scan to find the most recent run across all devices.

        This method prepares the UI by disabling buttons and initializing the progress
        bar. It then identifies all available devices from the `cBox_Devices` combobox
        and launches a `RunScanWorker` thread to scan each device's file system
        without freezing the main UI thread.

        The results are processed incrementally via the `_on_find_most_recent_scanned`
        slot as each device scan completes.
        """
        # Prevent user interaction during initial scan
        self.enable_buttons(False, False)
        self._update_progress_value(1, "Loading runs...")
        self.progressBar.setValue(0)

        # Collect device names and existing cache keys for the worker
        devices: List[str] = [
            self.cBox_Devices.itemText(i) for i in range(self.cBox_Devices.count())
        ]
        known_keys: List[str] = list(self.run_timestamps.keys())
        self._async_best_date: str = "0 / No Date"
        self._async_best_dev_idx: int = 0
        self.multi_scan_worker = RunScanWorker(devices, known_keys, parent=self)

        # Connect the signal to the handler that merges results and updates the UI
        self.multi_scan_worker.scan_finished.connect(self._on_find_most_recent_scanned)

        self.multi_scan_worker.start()

    @QtCore.pyqtSlot(list, str, list, bool)
    def _on_find_most_recent_scanned(
        self,
        scan_results: List[Dict[str, Any]],
        data_device: str,
        unchecked_runs: List[str],
        is_last: bool,
    ) -> None:
        """Handles the incremental results from the background most-recent-run scan.

        This slot is triggered whenever the `RunScanWorker` finishes scanning a
        specific device. It updates the internal state with the new results and
        tracks the globally "most recent" run across all processed devices. Once
        the final device is scanned, it finalizes the UI state.

        Args:
            scan_results (List[Dict[str, Any]]): The metadata results for the
                runs found on the scanned device.
            data_device (str): The name of the device that was just scanned.
            unchecked_runs (List[str]): List of run keys to be verified/removed
                if they no longer exist on disk.
            is_last (bool): Flag indicating if this was the last device in the
                scanning queue.
        """
        # Merge results from this device into the main state dictionaries
        self._apply_scan_results(scan_results, data_device, unchecked_runs)
        dev_idx: int = self.cBox_Devices.findText(data_device)

        if dev_idx != -1:
            for r in scan_results:
                timestamp: str = r.get("timestamp") or "0 / No Date"
                if timestamp > self._async_best_date:
                    self._async_best_date = timestamp
                    self._async_best_dev_idx = dev_idx

        if is_last:
            Log.d(
                f"Most recent run detected on device "
                f"{self.cBox_Devices.itemText(self._async_best_dev_idx)} "
                f"from {self._async_best_date}."
            )

            self.cBox_Devices.setCurrentIndex(self._async_best_dev_idx)
            self.action_sort_by_date(None)
            self.enable_buttons()

    def update_run(self, idx: int) -> None:
        """Initiates an asynchronous background scan for runs associated with a specific device.

        This method serves as the entry point for refreshing the run list when a user
        selects a new device or a manual refresh is triggered. It disables UI
        interaction, identifies the target device based on the provided index, and
        offloads the file system scanning and XML parsing to a `RunScanWorker` thread.

        The results are processed by the `_on_single_device_scanned` slot once the
        background task completes.

        Args:
            idx (int): The index of the device in the `cBox_Devices` combobox
                to be scanned.
        """
        self.enable_buttons(False, False)
        data_device: str = self.cBox_Devices.itemText(idx)

        # Provide the worker with current cache keys to avoid redundant XML parsing
        known_keys: List[str] = list(self.run_timestamps.keys())
        self.single_scan_worker = RunScanWorker([data_device], known_keys, parent=self)
        self.single_scan_worker.scan_finished.connect(self._on_single_device_scanned)
        self.single_scan_worker.start()

    @QtCore.pyqtSlot(list, str, list, bool)
    def _on_single_device_scanned(
        self,
        scan_results: List[Dict[str, Any]],
        data_device: str,
        unchecked_runs: List[str],
        is_last: bool,
    ) -> None:
        """Handles the results of a background scan for a single device selection.

        This slot is triggered when the `RunScanWorker` completes the scanning
        process for the currently selected device. It updates the internal state
        dictionaries with the new results, refreshes the run selection combobox
        to reflect changes, and re-enables the UI buttons for user interaction.

        Args:
            scan_results (List[Dict[str, Any]]): A list of dictionaries containing
                parsed run metadata (timestamp, name, files, etc.) for the device.
            data_device (str): The name of the device that was scanned.
            unchecked_runs (List[str]): Keys of runs that were previously cached
                but were not found during this scan and should be purged.
            is_last (bool): Flag indicating if this was the final device in the
                worker's queue (always True for single-device updates).
        """
        self._apply_scan_results(scan_results, data_device, unchecked_runs)
        self._refresh_cbox_runs()
        self.enable_buttons()

    def _load_qmodels(self) -> None:
        """
        Asynchronously schedules the loading of QModel predictive models.

        This method submits the heavy model-loading routines to a background thread pool
        executor (`_LOAD_EXECUTOR`). It is fully idempotent and safe to call repeatedly
        (e.g., in a polling loop or UI refresh cycle).

        Configuration constraints:
            - Models are only loaded if their respective prediction flags
            (`QModel4_predict` / `QModel6_predict`) are active in `Constants`.
            - Models are skipped if they are already successfully loaded.
            - Models are skipped if a loading task is already in-flight (tracked via futures).
        """
        # Ensure future tracking attributes exist (fallback if not set in __init__)
        if not hasattr(self, "_qmodel_v4_future"):
            self._qmodel_v4_future = None
        if not hasattr(self, "_qmodel_v6_future"):
            self._qmodel_v6_future = None
        if not hasattr(self, "_qmodel_v7_future"):
            self._qmodel_v7_future = None

        # QModel Indus Preload
        try:
            requires_v4 = getattr(Constants, "QModel4_predict", False)
            is_v4_pending = self._qmodel_v4_future is not None

            if requires_v4 and not self.QModel_v4_modules_loaded and not is_v4_pending:
                self._qmodel_v4_future = _LOAD_EXECUTOR.submit(self._load_qmodel_v4)

        except Exception as e:
            Log.e("ERROR", f"Failed to schedule 'QModel Indus' preload. Details: {e}")

        # QModel Volta Preload
        try:
            requires_v6 = getattr(Constants, "QModel6_predict", False)
            is_v6_pending = self._qmodel_v6_future is not None

            if requires_v6 and not self.QModel_v6_modules_loaded and not is_v6_pending:
                self._qmodel_v6_future = _LOAD_EXECUTOR.submit(self._load_qmodel_v6)

        except Exception as e:
            Log.e("ERROR", f"Failed to schedule 'QModel Volta' preload. Details: {e}")

        # QModel Onyx Preload
        try:
            requires_v7 = getattr(Constants, "QModel7_predict", False)
            is_v7_pending = self._qmodel_v7_future is not None

            if requires_v7 and not self.QModel_v7_modules_loaded and not is_v7_pending:
                self._qmodel_v7_future = _LOAD_EXECUTOR.submit(self._load_qmodel_v7)

        except Exception as e:
            Log.e("ERROR", f"Failed to schedule 'QModel Onyx' preload. Details: {e}")

    @staticmethod
    def _load_qmodel_v4() -> "QModelV4Fusion":
        """
        Instantiates and loads the V4 Fusion prediction model into memory.

        This worker method performs heavy disk I/O to load PyTorch model weights
        (.pth files) for both regressors and classifiers. It is designed to be
        executed safely off the main UI thread via a concurrent futures executor.

        Returns:
            QModelV4Fusion: A fully initialized V4 prediction model ready for inference.
        """
        base_path = os.path.join(
            Architecture.get_path(),
            "QATCH",
            "QModel",
            "assets",
            "qmodel_v4_fusion",
        )

        return QModelV4Fusion(
            reg_path_1=os.path.join(base_path, "poi_model_mini_window_0_1600.pth"),
            reg_path_2=os.path.join(base_path, "poi_model_mini_window_1_1600.pth"),
            clf_path=os.path.join(base_path, "v4_model_pytorch_2100.pth"),
            reg_batch_size=2048,
            clf_batch_size=1024,
        )

    @staticmethod
    def _load_qmodel_v6() -> "QModelV6YOLO":
        """
        Instantiates and loads the V6 YOLO26 prediction model into memory.

        This worker method constructs the asset map and performs heavy disk I/O
        to load the YOLO-based PyTorch weights (.pt files) for various detectors
        and classifiers. It is designed to be executed off the main UI thread.

        Returns:
            QModelV6YOLO: A fully initialized V6 prediction model ready for inference.
        """
        base_path = os.path.join(
            Architecture.get_path(),
            "QATCH",
            "QModel",
            "assets",
            "qmodel_v6_yolo",
        )

        # Map out the required weights files for the YOLO26 model suite
        model_assets = {
            "spacing_prior": os.path.join(base_path, "spacing_prior.json"),
            "fill_classifier": os.path.join(
                base_path, "classifiers", "fill_classifier", "type_cls.pt"
            ),
            "detectors": {
                "init": os.path.join(
                    base_path, "detectors", "init_detector", "init.pt"
                ),
                "ch1": os.path.join(base_path, "detectors", "ch1_detector", "ch1.pt"),
                "ch2": os.path.join(base_path, "detectors", "ch2_detector", "ch2.pt"),
                "ch3": os.path.join(base_path, "detectors", "ch3_detector", "ch3.pt"),
                "poi5_fine": os.path.join(
                    base_path, "detectors", "eof_detector", "eof.pt"
                ),
            },
        }

        return QModelV6YOLO(model_assets=model_assets)

    @staticmethod
    def _load_qmodel_v7() -> "QModelOnyx":
        """
        Instantiates and loads the QModel Onyx (v7) prediction model into memory.

        This worker method constructs the asset map and performs heavy disk I/O
        to load the YOLO-based PyTorch weights (.pt files) for various detectors
        and classifiers, plus the v7-specific spacing-prior decode and zoom
        refinement assets. It is designed to be executed off the main UI thread.

        Returns:
            QModelOnyx: A fully initialized Onyx prediction model ready for inference.
        """
        base_path = os.path.join(
            Architecture.get_path(),
            "QATCH",
            "QModel",
            "assets",
            "qmodel_onyx",
        )

        # Map out the required weights files for the YOLO26+ model suite. The
        # zoom-refiner detectors are optional (see QModelOnyx.ZOOM_REFINE_MAP in
        # qmodel_onyx/onyx.py); absent files simply keep refine_pois a no-op.
        model_assets = {
            "spacing_prior": os.path.join(base_path, "spacing_prior.json"),
            "fill_classifier": os.path.join(
                base_path, "classifiers", "fill_classifier", "type_cls.pt"
            ),
            "detectors": {
                "init": os.path.join(
                    base_path, "detectors", "init_detector", "init.pt"
                ),
                "ch1": os.path.join(base_path, "detectors", "ch1_detector", "ch1.pt"),
                "ch2": os.path.join(base_path, "detectors", "ch2_detector", "ch2.pt"),
                "ch3": os.path.join(base_path, "detectors", "ch3_detector", "ch3.pt"),
                "ch1_zoom": os.path.join(
                    base_path, "detectors", "ch1_zoom_detector", "ch1_zoom.pt"
                ),
                "ch2_zoom": os.path.join(
                    base_path, "detectors", "ch2_zoom_detector", "ch2_zoom.pt"
                ),
                "ch3_zoom": os.path.join(
                    base_path, "detectors", "ch3_zoom_detector", "ch3_zoom.pt"
                ),
            },
        }

        return QModelOnyx(model_assets=model_assets)

    def _await_qmodels(self, timeout: float = 120.0) -> None:
        """
        Blocks the calling thread until in-flight prediction models finish loading.

        This method resolves the asynchronous futures generated by `_load_qmodels()`.
        Once a future completes, it installs the resulting model instance onto the
        class and updates the corresponding load-state flags.

        Args:
            timeout: Maximum seconds to wait for a model load to complete before
                    a TimeoutError is raised. Defaults to 120.0 seconds.

        Notes:
            - Errors encountered during model instantiation are caught and logged
            (not raised), mimicking the original synchronous `try/except` behavior.
            - Future attributes are explicitly nulled out after resolution to
            prevent memory leaks and allow for clean reloading later.
        """
        # Resolve QModel Indus
        v4_fut = getattr(self, "_qmodel_v4_future", None)

        if v4_fut is not None and not getattr(self, "QModel_v4_modules_loaded", False):
            try:
                # Block and wait for the thread pool to return the loaded V4 model
                self.QModel_v4_predictor = v4_fut.result(timeout=timeout)
                self.QModel_v4_modules_loaded = True
                Log.i(TAG, "'QModel Indus' modules loaded successfully.")
            except Exception as e:
                Log.e(TAG, f"Failed to load 'QModel Indus' modules. Details: {e}")
            finally:
                self._qmodel_v4_future = None

        # Resolve QModel Volta
        v6_fut = getattr(self, "_qmodel_v6_future", None)

        if v6_fut is not None and not getattr(self, "QModel_v6_modules_loaded", False):
            try:
                # Block and wait for the thread pool to return the loaded V6 model
                self.QModel_v6_predictor = v6_fut.result(timeout=timeout)
                self.QModel_v6_modules_loaded = True
                Log.i(TAG, "'QModel Volta' modules loaded successfully.")
            except Exception as e:
                Log.e(TAG, f"Failed to load 'QModel Volta' modules. Details: {e}")
            finally:
                self._qmodel_v6_future = None

        # Resolve QModel Onyx
        v7_fut = getattr(self, "_qmodel_v7_future", None)

        if v7_fut is not None and not getattr(self, "QModel_v7_modules_loaded", False):
            try:
                # Block and wait for the thread pool to return the loaded V7 model
                self.QModel_v7_predictor = v7_fut.result(timeout=timeout)
                self.QModel_v7_modules_loaded = True
                Log.i(TAG, "'QModel Onyx' modules loaded successfully.")
            except Exception as e:
                Log.e(TAG, f"Failed to load 'QModel Onyx' modules. Details: {e}")
            finally:
                self._qmodel_v7_future = None

    def _check_dev_mode_cached(self, force_refresh: bool = False) -> bool:
        """
        Retrieves the developer mode status, utilizing a time-to-live (TTL) cache.

        This acts as a high-performance wrapper around `UserProfiles.checkDevMode()`.
        Because checking dev mode requires file system I/O, the result is cached for
        `_DEV_MODE_TTL_SECONDS` to prevent UI bottlenecks during rapid reloads or
        frequent polling.

        Args:
            force_refresh: If True, bypasses the cache, forces a fresh file system
                        read, and resets the TTL timer. Defaults to False.

        Returns:
            bool: True if developer mode is active, False otherwise.
        """
        now = monotonic()

        # Evaluate cache validity
        is_missing = not hasattr(self, "_dev_mode_cache_value")
        is_expired = (
            now - getattr(self, "_dev_mode_cache_time", 0.0)
        ) > _DEV_MODE_TTL_SECONDS

        if force_refresh or is_missing or is_expired:
            # Cache miss or invalidation: fetch fresh data and reset the timer
            self._dev_mode_cache_value = UserProfiles.checkDevMode()
            self._dev_mode_cache_time = now

        return self._dev_mode_cache_value

    def _compute_folder_from_run(self, run_string: str) -> str:
        """
        Extracts the parent folder identifier from a formatted run string.

        This acts as a cache-miss fallback for resolving a folder name. It parses
        the base folder name by stripping the run suffix (e.g., "(Run 1)"), then
        performs an O(N) reverse lookup in `self.run_names` to find the corresponding
        key prefix.

        Args:
            run_string: The formatted run string (e.g., "Experiment_A (1)").

        Returns:
            str: The extracted key prefix (e.g., "KeyPrefix" from "KeyPrefix:Details"),
                or the raw parsed folder name if the reverse lookup fails.
        """
        # Parse the base folder name by stripping the trailing " (" suffix
        idx = run_string.rfind("(")
        folder_name = run_string[: idx - 1] if idx > 0 else run_string

        try:
            matching_key = next(
                key for key, value in self.run_names.items() if value == folder_name
            )
            return matching_key.split(":", 1)[0]

        except StopIteration:
            return folder_name

    def get_folder_from_run(self, run_string: str) -> str:
        """
        Retrieves the folder identifier for a given run string using a memoized cache.

        This acts as a high-performance wrapper around `_compute_folder_from_run`.
        It prevents redundant O(N) reverse dictionary lookups by caching previously
        resolved run strings in memory, which is especially useful during rapid UI
        refreshes or batch processing.

        Args:
            run_string: The formatted run string (e.g., "Experiment_A (1)").

        Returns:
            str: The extracted folder identifier or key prefix.
        """
        # Lazy-initialize the cache dictionary if it doesn't exist
        if not hasattr(self, "_run_to_folder_cache"):
            self._run_to_folder_cache = {}

        # Return the cached result immediately if it's already been computed
        if run_string in self._run_to_folder_cache:
            return self._run_to_folder_cache[run_string]

        # Cache miss
        folder = self._compute_folder_from_run(run_string)
        self._run_to_folder_cache[run_string] = folder

        return folder

    def load_all_from_folder(self, from_folder: Optional[str] = None) -> None:
        """
        Initiates a batch-loading process for all unanalyzed runs within a selected directory.

        This method scans a target directory (either the root data folder or a specific
        device folder) for runs. It uses a ThreadPoolExecutor to rapidly scan the file
        system for runs that lack an 'analyze-1.zip' file. Unanalyzed runs are queued
        up in the UI, and the first run is automatically loaded.

        Args:
            from_folder: An optional absolute path to bypass the file dialog.
                        Must be a subdirectory of `Constants.log_prefer_path`.
        """
        # Guard: Check for unsaved changes
        self.action_cancel()
        if self.hasUnsavedChanges():
            Log.d("User declined load action. There are unsaved changes.")
            return

        # Determine target directory
        selected_directory = from_folder or QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Directory", Constants.log_prefer_path
        )

        # Guard: Ensure directory is valid and within the allowed working path
        if not selected_directory:
            return
        if not selected_directory.startswith(Constants.log_prefer_path):
            Log.w("User selected an inaccessible directory for batch loading")
            Log.w("NOTE: The load directory must be within the working directory")
            return

        Log.i(f'Batch loading from "{selected_directory}"')

        # Preload ML models early since batch loads will require them
        self._load_qmodels()

        # Parse the directory depth to determine intent (Root vs Device vs Single Run)
        rel_path = os.path.relpath(selected_directory, Constants.log_prefer_path)
        path_parts = [
            p for p in rel_path.replace("\\", "/").split("/") if p and p != "."
        ]

        all_runs = []

        if len(path_parts) == 0:
            # Root folder selected: gather all runs from all devices
            for dev_name in getattr(self.parent, "data_devices", []):
                for run in FileStorage.DEV_get_logged_data_folders(dev_name):
                    all_runs.append((dev_name, run))

        elif len(path_parts) == 1:
            # Device folder selected: gather all runs for this specific device
            dev_name = path_parts[0]
            for run in FileStorage.DEV_get_logged_data_folders(dev_name):
                all_runs.append((dev_name, run))

        else:
            # Single run folder selected (depth >= 2)
            Log.w("User selected a single run folder for batch loading")
            Log.w("NOTE: Use the normal Load button for single run operation")
            return

        if not all_runs:
            Log.w("No runs found in the selected folder")
            return

        # Filter out unnamed runs before dispatching to threads
        scan_items = [
            (dev, run)
            for dev, run in all_runs
            if "_unnamed" not in dev and "_unnamed" not in run
        ]

        # Parallel I/O Scan: Check for missing 'analyze-1.zip' files
        def _scan(dev_run: Tuple[str, str]) -> Tuple[str, str, Optional[List[str]]]:
            dev, run = dev_run
            try:
                files = FileStorage.DEV_get_logged_data_files(dev, run)
                return dev, run, files
            except Exception as e:
                Log.w(f"Error scanning {dev}/{run}: {e}")
                return dev, run, None

        new_runs = []
        if scan_items:
            with ThreadPoolExecutor(
                max_workers=min(8, len(scan_items)), thread_name_prefix="batch-scan"
            ) as ex:
                for dev, run, files in ex.map(_scan, scan_items):
                    if files and "analyze-1.zip" not in files:
                        new_runs.append(run)
                    elif not files:
                        Log.w(f"No files found for run: {dev}/{run}")

        Log.i(f"New runs to be analyzed: {new_runs}")
        if not new_runs:
            Log.w("No new runs require analysis.")
            return

        # Synchronize found runs with the UI Combo Box
        # Build a fast O(1) lookup dictionary: {"RunBaseName": "RunBaseName (idx)"}
        combo_texts = [
            self.cBox_Runs.itemText(i) for i in range(self.cBox_Runs.count())
        ]
        run_name_to_combo_text = {text.rsplit(" ", 1)[0]: text for text in combo_texts}

        sorted_new_runs = []
        for new_run in new_runs:
            if new_run in run_name_to_combo_text:
                sorted_new_runs.append(run_name_to_combo_text[new_run])
            else:
                Log.e(f"Cannot load missing run (not found in UI): {new_run}")

        # Apply batch state and trigger the first load
        self._batched_runs = sorted_new_runs
        self.showRunsFromAllDevices_clicked()

        # Clear the folder cache since the cBox_Runs items have been entirely replaced
        if hasattr(self, "_run_to_folder_cache"):
            self._run_to_folder_cache.clear()

        Log.i(f"Loading first batch run: {self.cBox_Runs.itemText(0)} (at idx=0)")
        self.cBox_Runs.setCurrentIndex(0)
        self.btn_Load.click()

        # Notify the user
        PopUp.information(
            self,
            "Batch Processing Mode Started",
            f"<b>SUCCESS: {len(sorted_new_runs)} runs found for batch processing.</b><br/><br/>"
            "When finished analyzing a run (or to skip a run), <br/>"
            'click "Load" again to move to the next queued run.<br/>'
            "You'll get another popup when the batch is finished.",
        )

    def load_run(self) -> None:
        """
        Prepares the UI and application state for loading a new analysis run.

        This method acts as a pre-flight coordinator. It ensures unsaved changes
        are handled, verifies Developer Mode compliance (for encrypted results),
        evaluates auto-signing session keys, resets the plotting UI into a "Loading"
        state, and finally queues the actual heavy data-load operation on the event loop.
        """
        # Guard: Check for unsaved changes before proceeding
        self.action_cancel()
        if self.hasUnsavedChanges():
            Log.d("User declined load action. There are unsaved changes.")
            return

        # Kick off background preloading of ML models early
        self._load_qmodels()

        # Developer Mode & Encryption Compliance
        enabled, error, expires = self._check_dev_mode_cached()

        if not enabled and (error or expires):
            PopUp.warning(
                self,
                "Developer Mode Expired",
                "Developer Mode has expired and these analysis results will be encrypted.\n"
                "An admin must renew or disable 'Developer Mode' to suppress this warning.",
            )

        # Handle Auto-Sign Session Keys
        if enabled:
            auto_sign_key = None
            session_key = None
            session_key_path = os.path.join(Constants.user_profiles_path, "session.key")

            # Safely read keys, stripping whitespace/newlines to prevent mismatch bugs
            if os.path.exists(Constants.auto_sign_key_path):
                with open(Constants.auto_sign_key_path, "r") as f:
                    auto_sign_key = f.readline().strip()

            if os.path.exists(session_key_path):
                with open(session_key_path, "r") as f:
                    session_key = f.readline().strip()

            # Evaluate session match
            if session_key is not None and auto_sign_key == session_key:
                self.sign_do_not_ask.setChecked(True)
            else:
                self.sign_do_not_ask.setChecked(False)
                # Purge the invalid/expired auto-sign key
                if os.path.exists(Constants.auto_sign_key_path):
                    os.remove(Constants.auto_sign_key_path)

            # Ensure Analyze visibility since it persists across run loads
            self.sign_do_not_ask.setVisible(True)

        else:
            # DevMode disabled: Force compliance by revoking auto-sign UI
            self.sign_do_not_ask.setChecked(False)
            self.sign_do_not_ask.setEnabled(False)
            self.sign_do_not_ask.setVisible(False)

        # Reset UI Control States
        self.askForPOIs = True
        self.btn_Next.setText("Next")

        # Build and position Loading Annotations
        self._text1 = pg.TextItem("", color=(51, 51, 51), anchor=(0.5, 0.5))
        self._text1.setHtml(
            "<span style='font-size: 14pt'>Loading data for analysis... </span>"
        )
        self._text1.setPos(0.5, 0.50)

        self._text2 = pg.TextItem("", color=(51, 51, 51), anchor=(0.5, 0.5))
        self._text2.setHtml(
            "<span style='font-size: 10pt'>(may take a few seconds) </span>"
        )
        self._text2.setPos(0.5, 0.40)

        self._text3 = pg.TextItem("", color=(51, 51, 51), anchor=(0.5, 0.5))
        # self._text3.setHtml("<span style='font-size: 10pt'>Please be more patient with longer runs. </span>")
        self._text3.setHtml("")
        self._text3.setPos(0.5, 0.25)

        # Clear plotting canvases and apply Loading text
        primary_ax = self.graphWidget
        plot_elements = [
            primary_ax,
            self.graphWidget1,
            self.graphWidget2,
            self.graphWidget3,
        ]

        for plot_item in plot_elements:
            if plot_item is not None:
                plot_item.clear()
                plot_item.setLimits(
                    yMin=None, yMax=None, minYRange=None, maxYRange=None
                )
                plot_item.setXRange(min=0, max=1)
                plot_item.setYRange(min=0, max=1)

                # Inject text onto the main plotting axis
                if plot_item is primary_ax:
                    plot_item.addItem(self._text1, ignoreBounds=True)
                    plot_item.addItem(self._text2, ignoreBounds=True)
                    plot_item.addItem(self._text3, ignoreBounds=True)

        # Reset Progress Bar and decouple previous signals
        try:
            self.progressBar.valueChanged.disconnect(self._update_progress_value)
        except Exception:
            # Fails silently if the signal was never connected in the first place
            Log.w("Cannot disconnect non-existent method from ProgressBar.")

        self.enable_buttons(False, False)
        self._update_analyze_progress(0, "Reading Run Data...")
        self._update_analyze_progress(75, "Reading Run Data...")
        QtWidgets.QApplication.processEvents()
        QtCore.QTimer.singleShot(0, self.action_load_run)

    def action_load_run(self) -> None:
        """
        Executes the final stages of loading a run and triggers data analysis.

        This method acts as the execution phase following `loadRun()`. It handles:
        1. Batch Processing Navigation: If in batch mode and the current run is
        already loaded, it auto-increments the UI to the next run in the queue,
        or exits batch mode if the queue is finished.
        2. Model Synchronization: Blocks until background ML models finish loading.
        3. Data Analysis: Dispatches the selected run to the parent coordinator
        for processing and resets UI interaction states.
        """
        try:
            # Handle Batch Processing Queue Navigation
            if getattr(self, "_batched_runs", None):
                current_text = self.cBox_Runs.currentText()
                current_idx = self.cBox_Runs.currentIndex()
                last_idx = self.cBox_Runs.count() - 1
                current_run = getattr(self, "_current_run", "")

                # If the currently selected run is already loaded, "Load" acts as a "Next" button
                if current_run and current_text in current_run:
                    if current_idx < last_idx:
                        Log.i(
                            TAG,
                            "Incrementing batch processing to next file in subset of list.",
                        )
                        self.cBox_Runs.setCurrentIndex(current_idx + 1)
                    else:
                        # We reached the end of the batch list
                        Log.w(
                            TAG,
                            "No more runs to batch process. Finished batch processing!",
                        )
                        self.action_cancel(exit_batched_processing_mode=True)
                        return

            # Synchronize ML Models
            self._await_qmodels()

            # Reset state and trigger analysis
            self.moved_markers = [False, False, False, False, False, False]

            # Use the memoized folder lookup to prevent redundant file system reads
            folder_name = self.get_folder_from_run(self.cBox_Runs.currentText())
            device_name = self.cBox_Devices.currentText()

            self.parent.analyze_data(device_name, folder_name, None)

            # Re-enable the UI controls post-analysis
            self.enable_buttons()

        except Exception as e:
            Log.e(f"An error occurred while loading the selected run: {e}")
            self.action_cancel()

    def goBack(self):
        """
        Step backwards in the analysis workflow by updating internal step state and UI, skipping the hidden POI3 step.

        If called from the final visible step, re-enables marker movement for all POI markers and decrements the step counter an extra time to bypass the hidden POI3 step. Then advances the internal state two steps backward. If the resulting state falls before the first step, resets the workflow to the initial step and restores any QModel predictions; otherwise, clears the moved-markers flags and re-enters the workflow by calling getPoints().

        Side effects:
        - Modifies self.stateStep.
        - Enables the Next button.
        - May call self._restore_qmodel_predictions() when resetting to the start.
        - Resets self.moved_markers and invokes self.getPoints().
        - Toggles movability on POI markers when stepping back from the final step.
        """
        self.btn_Next.setEnabled(True)
        if self.stateStep == 7:
            for marker in self.poi_markers:
                marker.setMovable(True)
            self.stateStep -= 1  # Skip over step 6 since POI3 is hidden
            # Log.w("State step 7 triggered")
        self.stateStep -= 2
        if self.stateStep < -1:
            self.stateStep = 0
            self._restore_qmodel_predictions()
            # if PopUp.question(
            #     self,
            #     "Are you sure?",
            #     "Any manual points will be lost if you run QModel again.\n\nProceed?",
            # ):
            # self.parent.analyze_data(
            #     self.cBox_Devices.currentText(),
            #     self.get_folder_from_run(self.cBox_Runs.currentText()),
            #     None,
            # )  # force back to step 1 of 6
            # else:
            # self.stateStep = 0
        else:
            self.moved_markers = [False, False, False, False, False, False]
            self.getPoints()

    def getContextWidth(self):
        if not hasattr(self, "smooth_factor"):
            Log.d("Ignoring arrow key input when no run is loaded.")
            return
        clipped = False
        if self.stateStep <= 2:  # start, end of fill, (no longer post point)
            ws = int(self.zoomLevel * self.smooth_factor / 2)  # context width
        else:  # blips
            ws = int(
                self.zoomLevel * self.smooth_factor * self.stateStep
            )  # context width
        if ws > len(self.xs) / 2:
            ws = int(len(self.xs) / 20)

        # Use visible-aware px
        px = self._current_visible_poi_index()
        if 0 <= px < len(self.poi_markers):
            tt1 = self.poi_markers[px].value()
        else:
            # self.poi_markers[self.AI_SelectTool_At].value()
            tt1 = self.xs[-1]

        tx1 = next(x for x, y in enumerate(self.xs) if y >= tt1)
        if tx1 - ws < 0:
            clipped = True
            ws = tx1
        elif tx1 + ws >= len(self.xs):
            clipped = True
            ws = len(self.xs) - 1 - tx1
        elif ws < 10:
            clipped = True
            ws = 10
        return [ws, clipped]

    def _QModel_v4_progress_update(self, pct: int, status: Optional[str]):
        if getattr(self, "_qmodel_overlay", None) is None:
            self._show_qmodel_plot_overlay()
        self._update_qmodel_plot_overlay(pct, status or "")

    def _QModel_v6_progress_update(self, pct: int, status: Optional[str]):
        if getattr(self, "_qmodel_overlay", None) is None:
            self._show_qmodel_plot_overlay()
        self._update_qmodel_plot_overlay(pct, status or "")

    def _QModel_v7_progress_update(self, pct: int, status: Optional[str]):
        if getattr(self, "_qmodel_overlay", None) is None:
            self._show_qmodel_plot_overlay()
        self._update_qmodel_plot_overlay(pct, status or "")

    def _restore_qmodel_predictions(self):
        try:
            if self.model_engine == "None":
                # no run is loaded
                PopUp.information(
                    self,
                    "Auto-Fit Not Available",
                    "Auto-fit cannot be run at this time.\nPlease load a run first.",
                )
                # special exception case: indicates software declined action
                raise ConnectionRefusedError()
            if not PopUp.question(
                self,
                "Are you sure?",
                'Any manual points will be lost if you run "Auto-Fit" again.\n\nProceed?',
            ):
                # special exception case: indicates user declined action
                raise ConnectionAbortedError()

            # Flag used to check when finished (hides progress bar)
            self.prediction_restored = False

            self.timer = QtCore.QTimer()
            self.timer.setInterval(100)
            self.timer.setSingleShot(False)
            self.timer.timeout.connect(self.check_finished)
            self.timer.start()

            # restore QModel predictions
            poi_vals = []
            self.model_result = -1
            self.model_candidates = None
            self.model_engine = "None"
            if Constants.QModel7_predict:
                Log.w(
                    "Auto-fitting points with QModel Onyx... (may take a few seconds)"
                )
                QtCore.QCoreApplication.processEvents()
                try:
                    with secure_open(self.loaded_datapath, "r", "capture") as f:
                        fh = BytesIO(f.read())
                        predictor = self.QModel_v7_predictor
                        predict_result, detected_channels = predictor.predict(
                            file_buffer=fh, progress_signal=self.v7_predict_progress
                        )
                        # Restoring predictions restores the channel count.
                        self.parent.num_channels = detected_channels
                        Log.i(
                            TAG,
                            f"QModel Onyx Inference Complete. Detected Config: {detected_channels} Channel(s)",
                        )
                        predictions = []
                        candidates = []
                        for i in range(6):
                            poi_key = f"POI{i+1}"
                            data = predict_result.get(poi_key, {})
                            indices = data.get("indices", [-1])
                            confidences = data.get("confidences", [-1])
                            if not indices:
                                indices = [-1]
                            if not confidences:
                                confidences = [-1]
                            predictions.append(indices[0])
                            candidates.append((indices, confidences))
                        self.model_run_this_load = True
                        self.model_result = predictions
                        self.model_candidates = candidates
                        self.model_engine = f"QModel Onyx - {detected_channels}ch"
                        if (
                            isinstance(self.model_result, list)
                            and len(self.model_result) == 6
                        ):
                            poi_vals = self.model_result.copy()
                            if poi_vals[2] == -1 and poi_vals[1] != -1:
                                # Correct POST point to End-of-fill + 2
                                poi_vals[2] = poi_vals[1] + 2
                        else:
                            self.model_result = -1  # Invalid result format

                except Exception as e:
                    Log.e(TAG, f"Error using 'QModel Onyx': {e}")
                    for line in format_tb(sys.exc_info()[2]):
                        Log.d(line.strip())

                    self.model_result = -1  # Trigger fallback handling
                    # raise e

            if self.model_result == -1 and Constants.QModel6_predict:
                Log.w(
                    "Auto-fitting points with QModel Volta... (may take a few seconds)"
                )
                QtCore.QCoreApplication.processEvents()
                try:
                    with secure_open(self.loaded_datapath, "r", "capture") as f:
                        fh = BytesIO(f.read())
                        predictor = self.QModel_v6_predictor
                        # self._QModel_create_new_progress_dialog()
                        # self.progressBarDiag.setRange(0, 100)
                        predict_result, detected_channels = predictor.predict(
                            file_buffer=fh, progress_signal=self.v6_predict_progress
                        )
                        # Restoring predictions restores the channel count.
                        self.parent.num_channels = detected_channels
                        Log.i(
                            TAG,
                            f"QModel Volta Inference Complete. Detected Config: {detected_channels} Channel(s)",
                        )
                        predictions = []
                        candidates = []
                        for i in range(6):
                            poi_key = f"POI{i+1}"
                            data = predict_result.get(poi_key, {})
                            indices = data.get("indices", [-1])
                            confidences = data.get("confidences", [-1])
                            if not indices:
                                indices = [-1]
                            if not confidences:
                                confidences = [-1]
                            predictions.append(indices[0])
                            candidates.append((indices, confidences))
                        self.model_run_this_load = True
                        self.model_result = predictions
                        self.model_candidates = candidates
                        self.model_engine = f"QModel Volta - {detected_channels}ch"
                        if (
                            isinstance(self.model_result, list)
                            and len(self.model_result) == 6
                        ):
                            poi_vals = self.model_result.copy()
                            if poi_vals[2] == -1 and poi_vals[1] != -1:
                                # Correct POST point to End-of-fill + 2
                                poi_vals[2] = poi_vals[1] + 2
                        else:
                            self.model_result = -1  # Invalid result format

                except Exception as e:
                    Log.e(TAG, f"Error using 'QModel Volta': {e}")
                    for line in format_tb(sys.exc_info()[2]):
                        Log.d(line.strip())

                    self.model_result = -1  # Trigger fallback handling
                    # raise e

            if self.model_result == -1 and Constants.QModel4_predict:
                Log.w(
                    "Auto-fitting points with QModel Indus... (may take a few seconds)"
                )
                QtCore.QCoreApplication.processEvents()
                try:
                    with secure_open(self.loaded_datapath, "r", "capture") as f:
                        fh = BytesIO(f.read())
                        predictor = self.QModel_v4_predictor
                        # self._QModel_create_new_progress_dialog()
                        # self.progressBarDiag.setRange(0, 100)  # percentage
                        predict_result = predictor.predict(
                            file_buffer=fh,
                            visualize=False,
                            progress_signal=self.v4_predict_progress,
                            use_partial_fills=self.partial_fills_checkbox.isChecked(),
                        )
                        predictions = []
                        candidates = []
                        for i in range(6):
                            poi_key = f"POI{i+1}"
                            poi_indices = predict_result.get(poi_key, {}).get(
                                "indices", []
                            )
                            poi_confidences = predict_result.get(poi_key, {}).get(
                                "confidences", []
                            )
                            best_pair = (poi_indices[0], poi_confidences[0])
                            predictions.append(best_pair[0])
                            candidates.append((poi_indices, poi_confidences))
                        self.model_run_this_load = True
                        self.model_result = predictions
                        self.model_candidates = candidates
                        self.model_engine = "QModel Indus"
                        if (
                            isinstance(self.model_result, list)
                            and len(self.model_result) == 6
                        ):
                            poi_vals = self.model_result.copy()
                            if poi_vals[2] == -1 and poi_vals[1] != -1:
                                # Correct POST point to End-of-fill + 2
                                poi_vals[2] = poi_vals[1] + 2
                        else:
                            self.model_result = -1  # try fallback model

                except Exception as e:
                    limit = None
                    t, v, tb = sys.exc_info()

                    a_list = ["Traceback (most recent call last):"]
                    a_list = a_list + format_tb(tb, limit)
                    a_list.append(f"{t.__name__}: {str(v)}")
                    for line in a_list:
                        Log.d(line)

                    Log.e(e)
                    Log.e(
                        TAG,
                        "Error using 'QModel Indus'... Using a fallback model for auto-fitting.",
                    )
                    # raise e  # debug only
                    self.model_result = -1  # try fallback model

            if self.model_result == -1 and Constants.ModelData_predict:
                try:
                    with secure_open(self.loaded_datapath, "r", "capture") as f:
                        csv_headers = next(f)

                        if isinstance(csv_headers, bytes):
                            csv_headers = csv_headers.decode()

                        if "Ambient" in csv_headers:
                            csv_cols = (2, 4, 6, 7)
                        else:
                            csv_cols = (2, 3, 5, 6)

                        data = loadtxt(
                            f.readlines(), delimiter=",", skiprows=0, usecols=csv_cols
                        )
                    relative_time = data[:, 0]
                    # temperature = data[:, 1]
                    resonance_frequency = data[:, 2]
                    dissipation = data[:, 3]

                    self.model_run_this_load = True
                    self.model_result = self.dataModel.IdentifyPoints(
                        self.loaded_datapath,
                        relative_time,
                        resonance_frequency,
                        dissipation,
                    )
                    self.model_engine = "Tweed"
                    if isinstance(self.model_result, list):
                        poi_vals.clear()
                        # show point with highest confidence for each:
                        self.model_select = []
                        self.model_candidates = []
                        for point in self.model_result:
                            self.model_select.append(0)
                            if isinstance(point, list):
                                self.model_candidates.append(point)
                                select_point = point[self.model_select[-1]]
                                select_index = select_point[0]
                                select_confidence = select_point[1]
                                poi_vals.append(select_index)
                            else:
                                self.model_candidates.append([point])
                                poi_vals.append(point)
                    elif self.model_result == -1:
                        Log.w(
                            "Model failed to auto-calculate points of interest for this run!"
                        )
                        pass
                    else:
                        Log.e(
                            "Model encountered an unexpected response. Please manually select points."
                        )
                        pass

                except:
                    limit = None
                    t, v, tb = sys.exc_info()

                    a_list = ["Traceback (most recent call last):"]
                    a_list = a_list + format_tb(tb, limit)
                    a_list.append(f"{t.__name__}: {str(v)}")
                    for line in a_list:
                        Log.e(line)

            if self.model_result != -1 and len(self.poi_markers) == 6:
                Log.i(
                    f"[Auto-Fit] Auto-fit points with '{self.model_engine}' for this run."
                )
                for i, pm in enumerate(self.poi_markers):
                    idx = int(poi_vals[i])

                    if idx == -1:
                        # Mark "missing" points at end of data
                        idx = len(self.xs) - 1
                    elif idx <= 0:
                        Log.w(f"[Auto-Fit] Clamped POI{i+1} index {idx} to {1}")
                        idx = 1
                    elif idx >= len(self.xs):
                        Log.w(
                            f"[Auto-Fit] Clamped POI{i+1} index {idx} to {len(self.xs)-1}"
                        )
                        idx = len(self.xs) - 1

                    # Update marker position to new index
                    pm.setValue(self.xs[idx])

                self._log_model_confidences()
                self.detect_change()
            else:
                Log.w(
                    "[Auto-Fit] No auto-fit points available for this run. Leaving points unchanged."
                )
        except ConnectionRefusedError:
            Log.d("Attempt to auto-fit with no run loaded. No action taken.")

        except ConnectionAbortedError:
            Log.d("User declined auto-fit restore prompt. No action taken.")

        except Exception as e:
            Log.e(f"Auto-fit restore failed: {str(e)}")

            limit = None
            t, v, tb = sys.exc_info()

            a_list = ["Traceback (most recent call last):"]
            a_list = a_list + format_tb(tb, limit)
            a_list.append(f"{t.__name__}: {str(v)}")
            for line in a_list:
                Log.e(line)

        finally:
            self.prediction_restored = True

    def _current_visible_poi_index(self):
        px = self.stateStep - 1
        return px if px < 2 else px + 1  # skip POI3 (index 2)

    def check_finished(self):
        if self.prediction_restored:
            # finished, but keep the dialog open to retain `wasCanceled()` state
            QtCore.QTimer.singleShot(1000, self._hide_qmodel_plot_overlay)
            self.timer.stop()

    def getPoints(self):
        """
        Advance the analysis workflow by one step, updating UI, markers, plots, and progress state.

        This method drives the point-selection workflow (with POI3 intentionally hidden). It:
        - Advances or clamps the internal step counter and maps it to the visible tutorial/step index (skipping the removed POI3).
        - Updates progress text, enables/disables navigation buttons, and switches the main graph view.
        - On initial step, attempts to auto-populate POI candidates using available prediction engines (QModel v3, QModel v2, ModelData) and creates/mutates vertical POI markers when needed.
        - For intermediate steps it restricts which POI marker is movable, recenters/zooms the context plots around the current POI (skipping POI3), and updates star/current-point indicators and small-context plots.
        - On the summary/analysis step it finalizes marker positions, validates signatures if required, persists POIs and audit information to the run XML when there are unsaved changes, and launches the AnalyzerWorker in a background thread to run the heavy analysis pipeline.
        - Ensures any hidden POI (index 2 / POI3) is not shown or edited and adjusts all marker index calculations accordingly.

        Side effects:
        - Mutates many UI widgets and internal state (stateStep, poi_markers, moved_markers, model_result, model_candidates, model_engine, zoomLevel, gstars/star plots, progress bar, etc.).
        - May write <audit> and <points> entries to the run XML when changes are saved.
        - May start a background AnalyzerWorker thread that performs the full analysis and emits progress signals.

        No return value.
        """
        self.graphStack.setCurrentIndex(0)
        self.btn_Back.setEnabled(True)
        if self.stateStep != 7:
            self.btn_Next.setText("Next")
        self.stateStep += 1  # Increment to next step
        if self.stateStep == 6:  # Skip over hidden dot marker 8
            # Log.w("State step 6 trigger")
            self.stateStep = 7  # straight to Summary
        # Hide POI3 from UI steps: skip step 4 (POI3)
        # There are originally 6 points (POI1-POI6), POI3 is at index 2
        # When stepping, skip index 2
        step_num = self.stateStep + 2
        # Calculate the visible step index, skipping POI3
        visible_step = self._current_visible_poi_index() + 1
        # Only show 5 points to the user
        if step_num < 3 and self.tool_Modify.isChecked():
            self.parent.viewTutorialPage(7)  # analyze (summary)
        elif step_num in range(3, 8 + 1) and self.tool_Modify.isChecked():
            # Show 7.1, 7.2, 7.4, 7.5, 7.6 (skip 7.3)
            tutorial_ids = [round(7 + (visible_step) / 10, 2)]
            if visible_step in range(1, 7):
                tutorial_ids.append(7.7)
            self.parent.viewTutorialPage(tutorial_ids)  # analyze (precise point)
        else:  # "Modify" not checked or step_num > 8
            self.parent.viewTutorialPage([5, 6])  # analyze / prior results
        ax = self.graphWidget  # .plot(hour, temperature)
        ax1 = self.graphWidget1
        ax2 = self.graphWidget2
        ax3 = self.graphWidget3
        # Only show 5 points (skip POI3)
        w123 = self.stateStep in range(1, 6)
        self.lowerGraphs.setVisible(w123)
        # was_vis = ax1.isVisible()
        # if w123 and not was_vis:
        #     ax2.setFocus() # allow keyboard shortcuts left/right/up/down to work immediately
        # ax1.setVisible(w123)
        # ax2.setVisible(w123)
        # ax3.setVisible(w123)
        # When stateStep == 0, normal behavior
        if self.stateStep == 0:
            self._update_progress_value(
                12 * (step_num - 1),
                f"Step {step_num - 1} of 6: Select Rough Fill Points",
            )
            ax.setTitle(None)
            ax.setXRange(0, self.xs[-1], padding=0.05)
            ax.setYRange(
                0,
                max(
                    np.amax(self.ys_freq_fit),
                    np.amax(self.ys_fit),
                    np.amax(self.ys_diff_fit),
                ),
                padding=0.05,
            )
            self.textItem = pg.TextItem(
                "Drag any unused markers all the way to the right side of the plot.",
                color=(0, 0, 0),
                anchor=(1, 1),
                angle=270,
            )
            self.textItem.setPos(QtCore.QPointF(self.xs[-1], 0))
            ax.addItem(self.textItem)
            self.fit1.setAlpha(1, False)
            self.fit2.setAlpha(1, False)
            self.fit3.setAlpha(1, False)
            self.scat1.setAlpha(0.01, False)
            self.scat2.setAlpha(0.01, False)
            self.scat3.setAlpha(0.01, False)

            # ModelData
            poi_vals = []
            if len(self.poi_markers) != 6:
                self.model_result = -1
                self.model_candidates = None
                self.model_engine = "None"
                if Constants.QModel7_predict:
                    Log.w(
                        "Auto-fitting points with QModel Onyx... (may take a few seconds)"
                    )
                    QtCore.QCoreApplication.processEvents()
                    try:
                        with secure_open(self.loaded_datapath, "r", "capture") as f:
                            fh = BytesIO(f.read())
                            predictor = self.QModel_v7_predictor
                            predict_result, detected_channels = predictor.predict(
                                file_buffer=fh, progress_signal=self.v7_predict_progress
                            )
                            if not self.parent.num_channels:
                                self.parent.num_channels = detected_channels
                            Log.i(
                                TAG,
                                f"QModel Onyx Inference Complete. Detected Config: {detected_channels} Channel(s)",
                            )

                            predictions = []
                            candidates = []
                            for i in range(6):
                                poi_key = f"POI{i+1}"
                                data = predict_result.get(poi_key, {})
                                indices = data.get("indices", [-1])
                                confidences = data.get("confidences", [-1])
                                if not indices:
                                    indices = [-1]
                                if not confidences:
                                    confidences = [-1]
                                predictions.append(indices[0])
                                candidates.append((indices, confidences))
                            self.model_run_this_load = True
                            self.model_result = predictions
                            self.model_candidates = candidates
                            self.model_engine = f"QModel Onyx - {detected_channels}ch"
                            if (
                                isinstance(self.model_result, list)
                                and len(self.model_result) == 6
                            ):
                                poi_vals = self.model_result.copy()
                                if poi_vals[2] == -1 and poi_vals[1] != -1:
                                    # Correct POST point to End-of-fill + 2
                                    poi_vals[2] = poi_vals[1] + 2
                            else:
                                self.model_result = -1  # Invalid result format

                    except Exception as e:
                        # --- ERROR HANDLING ---
                        Log.e(TAG, f"Error using 'QModel Onyx': {e}")
                        # Print full stack trace to debug log
                        for line in format_tb(sys.exc_info()[2]):
                            Log.d(line.strip())

                        self.model_result = -1  # Trigger fallback handling
                        # raise e # Uncomment for strict debugging

                if self.model_result == -1 and Constants.QModel6_predict:
                    Log.w(
                        "Auto-fitting points with QModel Volta... (may take a few seconds)"
                    )
                    QtCore.QCoreApplication.processEvents()
                    try:
                        with secure_open(self.loaded_datapath, "r", "capture") as f:
                            fh = BytesIO(f.read())
                            predictor = self.QModel_v6_predictor
                            # self._QModel_create_new_progress_dialog()
                            # self.progressBarDiag.setRange(0, 100)
                            predict_result, detected_channels = predictor.predict(
                                file_buffer=fh, progress_signal=self.v6_predict_progress
                            )
                            if not self.parent.num_channels:
                                self.parent.num_channels = detected_channels
                            Log.i(
                                TAG,
                                f"QModel Volta Inference Complete. Detected Config: {detected_channels} Channel(s)",
                            )

                            predictions = []
                            candidates = []
                            for i in range(6):
                                poi_key = f"POI{i+1}"
                                data = predict_result.get(poi_key, {})
                                indices = data.get("indices", [-1])
                                confidences = data.get("confidences", [-1])
                                if not indices:
                                    indices = [-1]
                                if not confidences:
                                    confidences = [-1]
                                predictions.append(indices[0])
                                candidates.append((indices, confidences))
                            self.model_run_this_load = True
                            self.model_result = predictions
                            self.model_candidates = candidates
                            self.model_engine = f"QModel Volta - {detected_channels}ch"
                            if (
                                isinstance(self.model_result, list)
                                and len(self.model_result) == 6
                            ):
                                poi_vals = self.model_result.copy()
                                if poi_vals[2] == -1 and poi_vals[1] != -1:
                                    # Correct POST point to End-of-fill + 2
                                    poi_vals[2] = poi_vals[1] + 2
                            else:
                                self.model_result = -1  # Invalid result format

                    except Exception as e:
                        # --- ERROR HANDLING ---
                        Log.e(TAG, f"Error using 'QModel Volta': {e}")
                        # Print full stack trace to debug log
                        for line in format_tb(sys.exc_info()[2]):
                            Log.d(line.strip())

                        self.model_result = -1  # Trigger fallback handling
                        # raise e # Uncomment for strict debugging

                if self.model_result == -1 and Constants.QModel4_predict:
                    Log.w(
                        "Auto-fitting points with QModel Indus... (may take a few seconds)"
                    )
                    QtCore.QCoreApplication.processEvents()
                    try:
                        with secure_open(self.loaded_datapath, "r", "capture") as f:
                            fh = BytesIO(f.read())
                            predictor = self.QModel_v4_predictor
                            predict_result = predictor.predict(
                                file_buffer=fh,
                                visualize=False,
                                progress_signal=self.v4_predict_progress,
                                use_partial_fills=self.partial_fills_checkbox.isChecked(),
                            )

                            predictions = []
                            candidates = []
                            for i in range(6):
                                poi_key = f"POI{i+1}"
                                poi_indices = predict_result.get(poi_key, {}).get(
                                    "indices", []
                                )
                                poi_confidences = predict_result.get(poi_key, {}).get(
                                    "confidences", []
                                )
                                best_pair = (poi_indices[0], poi_confidences[0])
                                predictions.append(best_pair[0])
                                candidates.append(best_pair)
                            self.model_result = predictions
                            self.model_candidates = candidates
                            self.model_engine = "QModel Indus"
                            if (
                                isinstance(self.model_result, list)
                                and len(self.model_result) == 6
                            ):
                                poi_vals = self.model_result.copy()
                                if poi_vals[2] == -1 and poi_vals[1] != -1:
                                    # Correct POST point to End-of-fill + 2
                                    poi_vals[2] = poi_vals[1] + 2
                            else:
                                self.model_result = -1  # try fallback model

                    except Exception as e:
                        limit = None
                        t, v, tb = sys.exc_info()

                        a_list = ["Traceback (most recent call last):"]
                        a_list = a_list + format_tb(tb, limit)
                        a_list.append(f"{t.__name__}: {str(v)}")
                        for line in a_list:
                            Log.d(line)

                        Log.e(e)
                        Log.e(
                            "Error using 'QModel Indus'... Using a fallback model for auto-fitting."
                        )
                        # raise e  # debug only
                        self.model_result = -1  # try fallback model

                if self.model_result == -1 and Constants.ModelData_predict:
                    try:
                        start_time = poi_vals[0] if len(poi_vals) > 0 else 0
                        stop_time = (
                            poi_vals[5] if len(poi_vals) > 5 else len(self.xs) - 1
                        )
                        model_starting_points = [
                            start_time,
                            None,
                            None,
                            None,
                            None,
                            stop_time,
                        ]
                        self.model_result = self.dataModel.IdentifyPoints(
                            data_path=self.loaded_datapath,
                            times=self.data_time,
                            freq=self.data_freq,
                            diss=self.data_diss,
                            start_at=model_starting_points,
                        )
                        self.model_engine = "Tweed"
                        if isinstance(self.model_result, list):
                            poi_vals.clear()
                            # show point with highest confidence for each:
                            self.model_select = []
                            self.model_candidates = []
                            for point in self.model_result:
                                self.model_select.append(0)
                                if isinstance(point, list):
                                    self.model_candidates.append(point)
                                    select_point = point[self.model_select[-1]]
                                    select_index = select_point[0]
                                    select_confidence = select_point[1]
                                    poi_vals.append(select_index)
                                else:
                                    self.model_candidates.append([point])
                                    poi_vals.append(point)
                        elif self.model_result == -1:
                            Log.w(
                                "Model failed to auto-calculate points of interest for this run!"
                            )
                            pass
                        else:
                            Log.e(
                                "Model encountered an unexpected response. Please manually select points."
                            )
                            pass

                    except:
                        limit = None
                        t, v, tb = sys.exc_info()

                        a_list = ["Traceback (most recent call last):"]
                        a_list = a_list + format_tb(tb, limit)
                        a_list.append(f"{t.__name__}: {str(v)}")
                        for line in a_list:
                            Log.e(line)

                try:  # if isinstance(self.model_result, list):
                    poi2_time = self.xs[poi_vals[1]]  # end of fill
                    poi3_time = self.xs[poi_vals[2]]  # post
                    poi4_time = self.xs[poi_vals[3]]  # blip1
                    poi5_time = self.xs[poi_vals[4]]  # blip2
                except:  # else:
                    Log.e(
                        "Model returned insufficient points. Please manually select points."
                    )
                    start_time = poi_vals[0] if len(poi_vals) > 0 else 0
                    stop_time = poi_vals[5] if len(poi_vals) > 5 else len(self.xs) - 1
                    fill_time = self.xs[stop_time] - self.xs[start_time]
                    poi2_time = self.xs[start_time] + (fill_time * 0.05)  # end of fill
                    poi3_time = self.xs[start_time] + (fill_time * 0.10)  # post
                    poi4_time = self.xs[start_time] + (fill_time * 0.25)  # blip1
                    poi5_time = self.xs[start_time] + (fill_time * 0.50)  # blip2

                self.moved_markers = [
                    True,
                    True,
                    True,
                    True,
                    True,
                    True,
                ]  # model can adjust all points on next step

            else:  # all points already set
                for pm in self.poi_markers:
                    cur_val = pm.value()
                    cur_idx = next(x for x, y in enumerate(self.xs) if y >= cur_val)
                    poi_vals.append(cur_idx)

            if len(self.poi_markers) != 6:
                self.detect_change()

                for pt in [poi2_time, poi3_time, poi4_time, poi5_time]:
                    poi_marker = pg.InfiniteLine(
                        pos=pt,
                        angle=90,
                        pen="b",
                        bounds=[self.xs[0], self.xs[-1]],
                        movable=True,
                    )
                    ax.addItem(poi_marker)
                    poi_marker.sigPositionChangeFinished.connect(
                        self.markerMoveFinished
                    )
                    self.poi_markers.insert(-1, poi_marker)
            for idx, marker in enumerate(self.poi_markers):
                marker.setMovable(True)
                marker.setPen(color="blue")
                marker.addMarker("<|>")
                if idx == 2:
                    marker.setVisible(False)
            # self.AI_SelectTool_Frame.setVisible(False)  # Hide AI Tool
        # Only allow steps for POI1, POI2, POI4, POI5, POI6 (skip POI3)
        elif self.stateStep in range(1, 7):
            if self.stateStep + 2 == 3:  # stateStep 1 = Step 3 of 6
                # sort poi_markers by time, in case the user messed up the order moving things around manually in Step 2
                out_of_order = False
                for i in range(1, len(self.poi_markers)):
                    if self.poi_markers[i - 1].value() > self.poi_markers[i].value():
                        Log.d("Detected POI markers are out-of-order... sorting...")
                        out_of_order = True
                        break  # no need to keep searching, the order is wrong, so fix it
                if out_of_order:
                    try:
                        poi_vals = []
                        for pm in self.poi_markers:
                            cur_val = pm.value()
                            cur_idx = next(
                                x for x, y in enumerate(self.xs) if y >= cur_val
                            )
                            poi_vals.append(cur_idx)
                        poi_vals.sort()
                        self.custom_poi_text.setText(f"{poi_vals}")
                        self.update_custom_pois()  # write POI markers in correct order
                    except Exception as e:
                        Log.e("Error: An exception occurred while sorting POI markers.")
                        Log.e(f"Error Details: {str(e)}")

                poi_vals = []
                for pm in self.poi_markers:  # already sorted
                    cur_val = pm.value()
                    cur_idx = next(x for x, y in enumerate(self.xs) if y >= cur_val)
                    poi_vals.append(cur_idx)

                if self.model_engine == "Tweed" and Constants.ModelData_predict:
                    try:
                        # Run Model again, to get an initial automatic fine tuning of points prior to user input
                        model_starting_points = (
                            poi_vals.copy()
                        )  # NOTE: len(poi_vals) must equal 6
                        self.model_result = self.dataModel.IdentifyPoints(
                            data_path=self.loaded_datapath,
                            times=self.data_time,
                            freq=self.data_freq,
                            diss=self.data_diss,
                            start_at=model_starting_points,
                        )
                        self.model_engine = "Tweed"
                        if isinstance(self.model_result, list):
                            poi_vals.clear()
                            # show point with highest confidence for each:
                            self.model_select = []
                            self.model_candidates = []
                            for idx, point in enumerate(self.model_result):
                                if isinstance(point, list):
                                    self.model_candidates.append(point)
                                else:
                                    self.model_candidates.append([point])
                                self.model_select.append(0)
                                if self.moved_markers[idx] == False:
                                    poi_vals.append(model_starting_points[idx])
                                else:
                                    self.moved_markers[idx] = False
                                    if isinstance(point, list):
                                        select_point = point[self.model_select[-1]]
                                        select_index = select_point[0]
                                        select_confidence = select_point[1]
                                        poi_vals.append(select_index)
                                    else:
                                        poi_vals.append(point)
                            # Track which markers have been moved and only update model for those points, otherwise take starting point
                            if poi_vals != model_starting_points:
                                # Updating custom POIs also re-writes the POI markers
                                self.custom_poi_text.setText(f"{poi_vals}")
                                self.update_custom_pois()  # write POI markers in correct order
                                self.moved_markers = [
                                    False,
                                    False,
                                    False,
                                    False,
                                    False,
                                    False,
                                ]
                        elif self.model_result == -1:
                            Log.w(
                                "Model failed to auto-calculate points of interest for this run!"
                            )
                            pass
                        else:
                            Log.e(
                                "Model encountered an unexpected response. Please manually select points."
                            )
                            pass
                    except:
                        Log.e(
                            "An error occurred while running the model and organizing markers."
                        )

                    # sort poi_markers one more time, just in case model returned out-of-order points (which should never happen)
                    out_of_order = False
                    for i in range(1, len(self.poi_markers)):
                        if (
                            self.poi_markers[i - 1].value()
                            > self.poi_markers[i].value()
                        ):
                            Log.d("Detected POI markers are out-of-order... sorting...")
                            out_of_order = True
                            break  # no need to keep searching, the order is wrong, so fix it
                    if out_of_order:
                        try:
                            poi_vals = []
                            for pm in self.poi_markers:
                                cur_val = pm.value()
                                cur_idx = next(
                                    x for x, y in enumerate(self.xs) if y >= cur_val
                                )
                                poi_vals.append(cur_idx)
                            poi_vals.sort()
                            self.custom_poi_text.setText(f"{poi_vals}")
                            self.update_custom_pois()  # write POI markers in correct order
                        except Exception as e:
                            Log.e(
                                "Error: An exception occurred while sorting POI markers."
                            )
                            Log.e(f"Error Details: {str(e)}")

                else:  # self.model_engine != "Tweed":
                    # do nothing here if "QModel v2" or "None"
                    pass

            # in stateStep 2 thru 6 (Steps 4 thru 8 of 6, skipping POI3)
            elif self.stateStep != 7:
                if self.stateStep == 3:
                    cur_val = self.poi_markers[self.stateStep - 2].value()
                    cur_idx = next(x for x, y in enumerate(self.xs) if y >= cur_val)
                    new_idx = min(cur_idx + 2, len(self.xs) - 1)
                    if new_idx > cur_idx:
                        self.poi_markers[self.stateStep - 1].setValue(
                            self.xs[int(new_idx)]
                        )
                    else:
                        Log.d(
                            "Current marker cannot be bumped forward without exceeding data bounds; leaving as-is."
                        )
                px = self._current_visible_poi_index()
                if px < 0 or px >= len(self.poi_markers):
                    return
                if self.poi_markers[px].value() < self.poi_markers[px - 1].value():
                    cur_val = self.poi_markers[px - 1].value()
                    cur_idx = next(x for x, y in enumerate(self.xs) if y >= cur_val)
                    new_idx = min(cur_idx + 2, len(self.xs) - 1)
                    if new_idx > cur_idx:
                        self.poi_markers[self.stateStep - 1].setValue(
                            self.xs[int(new_idx)]
                        )
                    else:
                        Log.d(
                            "Current marker cannot be bumped forward without exceeding data bounds; leaving as-is."
                        )
            self.zoomLevel = 1  # reset default zoom level for each point
            show_fits = 1.0 if self.stateStep >= 3 else 0.0
            show_scat = 0.1 if self.stateStep >= 3 else 1.0
            pad = 0.05 if self.stateStep >= 3 else 0.05
            self.fit_1.setAlpha(show_fits, False)
            self.fit_2.setAlpha(show_fits, False)
            self.fit_3.setAlpha(show_fits, False)
            self.scat_1.setAlpha(show_scat, False)
            self.scat_2.setAlpha(show_scat, False)
            self.scat_3.setAlpha(show_scat, False)
            # px is the index in poi_markers, skip POI3 (index 2)
            px = self._current_visible_poi_index()
            visible_ord = (px if px <= 1 else px - 1) + 1  # 1..5
            self._update_progress_value(
                12 * (step_num - 1),
                f"Step {step_num - 1} of 6: Select Precise Fill Point {visible_ord}",
            )
            ax.setTitle(None)
            if px < 0 or px >= len(self.poi_markers):
                return
            tt0 = self.poi_markers[0].value()
            tx0 = next(x for x, y in enumerate(self.xs) if y >= tt0)
            tt1 = self.poi_markers[px].value()
            tx1 = next(x for x, y in enumerate(self.xs) if y >= tt1)
            tt2 = self.poi_markers[-1].value()
            tx2 = next(x for x, y in enumerate(self.xs) if y >= tt2)
            ws = self.getContextWidth()[0]
            # Calculate safe index boundaries prior to setting ranges
            slice_start, slice_end = [tx1 - ws, tx1 + ws]
            clipped = False
            if slice_start < 0:
                slice_start = 0
                clipped = True
            if slice_end > len(self.xs) - 1:
                slice_end = len(self.xs) - 1
                clipped = True
            if slice_start >= slice_end:
                slice_start = slice_end - 1  # 0
                slice_end = slice_start + 1  # len(self.xs) - 1
                clipped = True
            ax.setXRange(self.xs[tx0], self.xs[tx2], padding=0.12)
            ax1.setXRange(self.xs[slice_start], self.xs[slice_end], padding=0)
            ax2.setXRange(self.xs[slice_start], self.xs[slice_end], padding=0)
            ax3.setXRange(self.xs[slice_start], self.xs[slice_end], padding=0)
            # Prevent empty slices
            if tx0 >= tx2:
                tx0 = 0
                tx2 = len(self.xs) - 1
            mn = min(
                np.amin(self.ys_freq_fit[tx0:tx2]),
                np.amin(self.ys_fit[tx0:tx2]),
                np.amin(self.ys_diff_fit[tx0:tx2]),
            )
            mx = max(
                np.amax(self.ys_freq_fit[tx0:tx2]),
                np.amax(self.ys_fit[tx0:tx2]),
                np.amax(self.ys_diff_fit[tx0:tx2]),
            )
            ax.setYRange(mn, mx, padding=pad)
            if self.stateStep >= 3:
                if not clipped:
                    ax1.setYRange(
                        np.min(self.ys_freq_fit[slice_start:slice_end]),
                        np.max(self.ys_freq_fit[slice_start:slice_end]),
                        padding=pad,
                    )
                    ax2.setYRange(
                        np.min(self.ys_diff_fit[slice_start:slice_end]),
                        np.max(self.ys_diff_fit[slice_start:slice_end]),
                        padding=pad,
                    )
                    ax3.setYRange(
                        np.min(self.ys_fit[slice_start:slice_end]),
                        np.max(self.ys_fit[slice_start:slice_end]),
                        padding=pad,
                    )
                else:  # clipped
                    Log.d(
                        "Skipping to next step, due to missing channel in data selection (represented by ValueError exception below):"
                    )
                    # skip to next view
                    Log.w(
                        f"Skipping Step {self.stateStep+2}... User indicated this point is missing from the dataset in Step 2."
                    )
                    if self.step_direction == "backwards":
                        self.action_back()  # repeat last action
                    else:
                        self.action_next()  # repeat last action
                    return  # do not execute remainder of this function, let the above nested 'action_next' call supercede
                pos1 = np.column_stack((self.xs[tx1], self.ys_freq_fit[tx1]))
                pos2 = np.column_stack((self.xs[tx1], self.ys_diff_fit[tx1]))
                pos3 = np.column_stack((self.xs[tx1], self.ys_fit[tx1]))
            else:
                ax1.setYRange(
                    np.min(self.ys_freq[slice_start:slice_end]),
                    np.max(self.ys_freq[slice_start:slice_end]),
                    padding=pad,
                )
                ax2.setYRange(
                    np.min(self.ys_diff[slice_start:slice_end]),
                    np.max(self.ys_diff[slice_start:slice_end]),
                    padding=pad,
                )
                ax3.setYRange(
                    np.min(self.ys[slice_start:slice_end]),
                    np.max(self.ys[slice_start:slice_end]),
                    padding=pad,
                )
                pos1 = np.column_stack((self.xs[tx1], self.ys_freq[tx1]))
                pos2 = np.column_stack((self.xs[tx1], self.ys_diff[tx1]))
                pos3 = np.column_stack((self.xs[tx1], self.ys[tx1]))
            self.star1.setData(pos=pos1)
            self.star2.setData(pos=pos2)
            self.star3.setData(pos=pos3)
            gstar_idxs = []
            for idx, marker in enumerate(self.poi_markers):
                # Skip POI3 (index 2) for UI
                if idx == 2:
                    continue
                if (
                    idx == px - 1
                ):  # check last point, move this marker if it's out of time sequence from last one
                    if (
                        marker.value() >= self.poi_markers[px].value()
                    ):  # last marker time greater than this marker
                        t_idx = next(
                            x for x, y in enumerate(self.xs) if y >= marker.value()
                        )
                        marker.setValue(self.xs[t_idx + 3])
                if idx != px:
                    t_idx = next(
                        x for x, y in enumerate(self.xs) if y >= marker.value()
                    )
                    gstar_idxs.append(t_idx)
                marker.setMovable(idx == px)  # only current marker is movable
                marker.setPen(color=("blue" if idx == px else "blue"))
                marker.addMarker("<|>") if idx == px else marker.clearMarkers()
            if self.stateStep >= 3:
                pos1 = np.column_stack(
                    (self.xs[gstar_idxs], self.ys_freq_fit[gstar_idxs])
                )
                pos2 = np.column_stack(
                    (self.xs[gstar_idxs], self.ys_diff_fit[gstar_idxs])
                )
                pos3 = np.column_stack((self.xs[gstar_idxs], self.ys_fit[gstar_idxs]))
            else:
                pos1 = np.column_stack((self.xs[gstar_idxs], self.ys_freq[gstar_idxs]))
                pos2 = np.column_stack((self.xs[gstar_idxs], self.ys_diff[gstar_idxs]))
                pos3 = np.column_stack((self.xs[gstar_idxs], self.ys[gstar_idxs]))
            self.gstars1.setData(pos=pos1)
            self.gstars2.setData(pos=pos2)
            self.gstars3.setData(pos=pos3)
            # # Show AI Tool on current point marker after everything settles:
            # QtCore.QTimer.singleShot(
            #     1, lambda: self.summaryAt(max(0, min(5, self.stateStep - 1)))
            # )
        elif self.stateStep == 7:
            self._update_progress_value(
                100,
                f'Summary: Press "Analyze" to compute results for these selected points',
            )
            # ax.setTitle(f"Summary: All Selected Points of Interest")
            self.fit1.setAlpha(1, False)
            self.fit2.setAlpha(1, False)
            self.fit3.setAlpha(1, False)
            self.scat1.setAlpha(0.01, False)
            self.scat2.setAlpha(0.01, False)
            self.scat3.setAlpha(0.01, False)
            for marker in self.poi_markers:
                marker.setMovable(False)
                marker.setPen(color="blue")
                marker.clearMarkers()
            tt0 = self.poi_markers[0].value()
            tx0 = next(x for x, y in enumerate(self.xs) if y >= tt0)
            tt2 = self.poi_markers[-1].value()
            tx2 = next(x for x, y in enumerate(self.xs) if y >= tt2)
            ax.setXRange(self.xs[tx0], self.xs[tx2], padding=0.12)
            # Prevent empty slices
            if tx0 >= tx2:
                tx0 = 0
                tx2 = len(self.xs) - 1
            mn = min(
                np.amin(self.ys_freq_fit[tx0:tx2]),
                np.amin(self.ys_fit[tx0:tx2]),
                np.amin(self.ys_diff_fit[tx0:tx2]),
            )
            mx = max(
                np.amax(self.ys_freq_fit[tx0:tx2]),
                np.amax(self.ys_fit[tx0:tx2]),
                np.amax(self.ys_diff_fit[tx0:tx2]),
            )
            ax.setYRange(mn, mx, padding=0.05)
            for i, marker in enumerate(self.poi_markers):
                Log.d(f"Marker {i} = ", marker.value())
            self.btn_Next.setText("Analyze")
            # self.AI_SelectTool_Frame.setVisible(False)  # Hide AI Tool
        else:
            self.stateStep = 8
            if self.unsaved_changes:
                if (
                    self.parent.signature_required
                    and not self.parent.signature_received
                ):
                    Log.e(
                        f"Input Error: Initials do not match current user info ({self.initials})"
                    )
                    self.sign.setFocus()
                    return
            self.btn_Back.setEnabled(True)
            self.btn_Next.setEnabled(False)
            poi_vals = []
            for marker in self.poi_markers:
                t_idx = next(x for x, y in enumerate(self.xs) if y >= marker.value())
                poi_vals.append(t_idx)
            poi_vals.sort()
            if self.unsaved_changes:
                Log.d("Storing new <points> in XML file")
                self.unsaved_changes = False
                if self.parent.signature_required:
                    self.appendAuditToXml()
                self.appendPointsToXml(poi_vals)
            # self.showAnalysis(poi_vals)
            # self.analyzer_task = threading.Thread(target=self.showAnalysis, args=(poi_vals,))
            # self.analyzer_task.start()
            allow_start = True
            if hasattr(self, "analyze_work"):
                if self.analyze_work.is_running():
                    Log.w(
                        "Double-click detected on Analyze action. Skipping duplicate action."
                    )
                    allow_start = False
            if allow_start:
                self._update_progress_value(1, "Status: Starting...")
                self.graphStack.setCurrentIndex(1)
                self.analyzer_task = QtCore.QThread()
                self.analyze_work = AnalyzerWorker(
                    self,  # pass in parent
                    self.loaded_datapath,
                    self.xml_path,
                    poi_vals,
                    self.diff_factor if hasattr(self, "diff_factor") else None,
                )
                self.analyzer_task.started.connect(self.analyze_work.run)
                self.analyze_work.finished.connect(self.analyzer_task.quit)
                self.analyze_work.progress.connect(self._update_analyze_progress)
                self.analyze_work.finished.connect(self._update_progress_value)
                self.analyze_work.finished.connect(self.enable_buttons)

                # New progress dialog popup instead of run progress bar...
                self._show_analyze_plot_overlay()  # creates figure + overlay on main thread
                self.analyze_work.progress.connect(self._update_analyze_plot_overlay)
                self.analyze_work.finished.connect(self._hide_analyze_plot_overlay)
                # self._create_analyze_progress_dialog()
                # self.analyze_work.progress.connect(self._update_analyze_popup_progress)
                # self.analyze_work.finished.connect(self._close_analyze_progress_dialog)

                self.analyzer_task.start()
        self.setDotStepMarkers(step_num)

        # # Show/Hide QModel re-run button if on Step 2 and run has prior points
        # if step_num == 2 and len(self.poi_markers) == 6:
        #     self._position_floating_widget()
        #     self.QModel_widget.show()
        # elif self.QModel_widget.isVisible():
        #     self.QModel_widget.hide()

    def addDotStepHandlers(self):
        dots = [
            self.dot1,
            self.dot2,
            self.dot3,
            self.dot4,
            self.dot5,
            self.dot6,
            self.dot7,
            self.dot8,
            self.dot9,
            self.dot10,
        ]
        for i, d in enumerate(dots):
            # d.setObjectName(str(i))
            d.mousePressEvent = self.gotoStepNum
            # d.mousePressEvent = lambda: event, step_num=i: self.gotoStepNum(step_num)

    def setDotStepMarkers(self, step_num):
        dots = [
            self.dot1,
            self.dot2,
            self.dot3,
            self.dot4,
            self.dot5,
            self.dot6,
            self.dot7,
            self.dot8,
            self.dot9,
            self.dot10,
        ]
        for i, d in enumerate(dots):
            if i in [0, 9]:  # first and last dot
                # uc = '\u00ae' if step_num - 1 != i else '\u2b24' # circled 'R' vs filled circle, respectively
                # pad = '0' if step_num - 1 != i else '1'
                # d.setStyleSheet(f"padding-top: {pad}px;")
                color = "#cccccc" if step_num - 1 != i else "#515151"
                d.setStyleSheet(f"color: {color};")
            else:
                uc = (
                    "\u25ef" if step_num - 1 != i else "\u2b24"
                )  # open circle vs filled circle, respectively
                # d.setStyleSheet(f"padding-top: 1px;")
                d.setText(uc)

    def gotoStepNum(self, obj, step_num=1):
        """
        Navigate to a given analysis step using the step-dot controls and update UI state.

        This method interprets a clicked step dot (or the provided step_num) and advances or rewinds the AnalyzeProcess workflow accordingly. It enforces modify-mode rules, sets the step direction, handles the special "finished" step (10), validates prerequisites (loaded run and POIs), and triggers the appropriate actions: restoring QModel predictions for step 1, invoking getPoints() to move into the selected step, toggling modify mode via action_modify(), or emitting the next-button when appropriate. Side effects include updating self.stateStep, self.step_direction, progress bar text/value, enabling/disabling controls, showing/hiding graph panes, and calling other UI handlers (setDotStepMarkers, enable_buttons, _restore_qmodel_predictions, action_modify, getPoints).

        Parameters:
            obj: The UI object that triggered the call (unused except for context when called from a widget).
            step_num (int): Target step dot index (1-based). If a step dot is under the mouse, that dot overrides this value.

        Notes:
        - If modify mode is disabled and the target step is less than 9, the method forces modify mode and returns (action_modify will re-enter this method).
        - Step 10 is treated as "Finished" and moves the UI to the results view.
        - Requires a loaded run (self.xml_path) and at least three POI markers to jump to analysis steps; otherwise it logs a warning and no step change occurs.
        """
        dots = [
            self.dot1,
            self.dot2,
            self.dot3,
            self.dot4,
            self.dot5,
            self.dot6,
            self.dot7,
            self.dot8,
            self.dot9,
            self.dot10,
        ]
        for i, d in enumerate(dots):
            if d.underMouse():
                step_num = i + 1
                break

        # if self.AI_SelectTool_Frame.isVisible():
        #     self.AI_SelectTool_Frame.setVisible(False)

        if self.allow_modify == False and step_num < 9:
            self.tool_Modify.setChecked(True)
            self.action_modify()  # self.tool_Modify.clicked.emit()
            return  # action_modify() always calls this function again

        # determine step direction
        if step_num < self.stateStep + 2:
            self.step_direction = "backwards"
        else:
            self.step_direction = "forwards"

        if step_num == 10:
            self.progressBar.setValue(100)  # Finished
            self.progressBar.setFormat('Finished: View most recent "Analyze" results')
            self.stateStep = 8
            self.tool_Cancel.setEnabled(True)
            self.lowerGraphs.setVisible(False)
            self.graphStack.setCurrentIndex(1)
            self.setDotStepMarkers(step_num)
            return

        enable_cancel = self.xml_path != None
        enable_analyze = len(self.poi_markers) > 2
        if not enable_cancel:
            Log.w("Please load a run prior to using the step jumper dots.")
        elif self.stateStep + 2 == step_num:
            Log.d("User clicked step jumper dot of current step. No action.")
        elif step_num == 1:
            self._restore_qmodel_predictions()
            self.enable_buttons()
            # if PopUp.question(
            #     self,
            #     "Are you sure?",
            #     "Any manual points will be lost if you run QModel again.\n\nProceed?",
            # ):
            # self.parent.analyze_data(
            #     self.cBox_Devices.currentText(),
            #     self.get_folder_from_run(self.cBox_Runs.currentText()),
            #     None,
            # )  # force back to step 1 of 6
            # self.enable_buttons()
        elif enable_analyze:
            self.stateStep = step_num - 3
            self.getPoints()  # increment to next step
            self.enable_buttons()
        elif enable_analyze == False and step_num == 2:
            # special case: allow next action if dot is clicked instead of button
            self.tool_Next.clicked.emit()  # calls enable_buttons()
        else:
            Log.w(
                "Please select begin and end points prior to using the step jumper dots."
            )

    def appendAuditToXml(self):
        data_path = self.loaded_datapath
        xml_path = data_path[0:-4] + ".xml" if self.xml_path == None else self.xml_path
        xml_params = {}
        if secure_open.file_exists(xml_path, "audit"):
            xml_text = ""
            with open(xml_path, "r", encoding="utf-8") as f:
                xml_text = f.read()
            if isinstance(xml_text, bytes):
                xml_text = xml_text.decode()
            run = minidom.parseString(xml_text)
            xml = run.documentElement

            # create or append new audits element
            try:
                audits = xml.getElementsByTagName("audits")[-1]
            except:
                audits = run.createElement("audits")
                xml.appendChild(audits)

            valid, infos = UserProfiles.session_info()
            if valid:
                Log.d(f"Found valid session: {infos}")
                username = infos[0]
                initials = infos[1]
                salt = UserProfiles.find(username, initials)[1][:-4]
                userrole = infos[2]
            else:
                Log.w(f"Found invalid session: searching for user ({self.initials})")
                username = None  # not known in this context (yet)
                initials = self.initials
                salt = UserProfiles.find(username, initials)[1][:-4]
                userinfo = UserProfiles.get_user_info(f"{salt}.xml")
                username = userinfo[0]
                initials = userinfo[1]
                userrole = userinfo[2]

            audit_action = "ANALYZE"
            timestamp = self.parent.signed_at
            machine = Architecture.get_os_name()
            hash = hashlib.sha256()
            hash.update(salt.encode())  # aka 'profile'
            hash.update(audit_action.encode())
            hash.update(timestamp.encode())
            hash.update(machine.encode())
            hash.update(username.encode())
            hash.update(initials.encode())
            hash.update(userrole.encode())
            signature = hash.hexdigest()

            audit1 = run.createElement("audit")
            audit1.setAttribute("profile", salt)
            audit1.setAttribute("action", audit_action)
            audit1.setAttribute("recorded", timestamp)
            audit1.setAttribute("machine", machine)
            audit1.setAttribute("username", username)
            audit1.setAttribute("initials", initials)
            audit1.setAttribute("role", userrole)
            audit1.setAttribute("signature", signature)
            audits.appendChild(audit1)

            hash = hashlib.sha256()
            a_tags = xml.getElementsByTagName("audit")
            for i, a in enumerate(a_tags):
                if i == len(a_tags) - 1:
                    ref_signature = hash.hexdigest()
                if a.hasAttribute("signature"):
                    hash.update(a.getAttribute("signature").encode())
            audits_signature = hash.hexdigest()
            if audits.hasAttribute("signature"):
                if audits.getAttribute("signature") == ref_signature:
                    audits.setAttribute("signature", audits_signature)
                else:
                    if audits.attributes["signature"].value.find("X") < 0:
                        audits.attributes["signature"].value += "X"
                    Log.e(
                        "Audits signature does not match for this run! Unable to apply new signature."
                    )
            else:
                audits.setAttribute("signature", audits_signature)

            try:
                with open(xml_path, "w", encoding="utf-8") as f:
                    xml_str = run.toxml(encoding="ascii").decode(
                        encoding="utf-8", errors="ignore"
                    )
                    f.write(xml_str)
                    Log.d(f"Added <audit> to XML file: {xml_path}")
            except OSError as ose:  # FileNotFoundError
                Log.e(f"Filesystem error writing XML: {xml_path}")
                Log.e("Error Details:", ose.strerror)
                self.detect_change()
            except UnicodeError as ue:  # UnicodeEncodeError, UnicodeDecodeError
                Log.e(f"Unicode error writing XML: {xml_path}")
                Log.e("Error Details:", ue.reason)
                self.detect_change()

    def appendPointsToXml(self, poi_vals):
        data_path = self.loaded_datapath
        xml_path = data_path[0:-4] + ".xml" if self.xml_path == None else self.xml_path
        xml_params = {}
        if secure_open.file_exists(xml_path, "audit"):
            xml_text = ""
            with open(xml_path, "r", encoding="utf-8") as f:
                xml_text = f.read()
            if isinstance(xml_text, bytes):
                xml_text = xml_text.decode()
            run = minidom.parseString(xml_text)
            xml = run.documentElement

            # create new points element
            recorded_at = (
                self.parent.signed_at
                if self.parent.signature_required
                else dt.datetime.now().isoformat()
            )
            points = run.createElement("points")
            points.setAttribute("recorded", recorded_at)
            xml.appendChild(points)

            for x, y in enumerate(poi_vals):
                point = run.createElement("point")
                point.setAttribute("name", str(x))
                point.setAttribute("value", str(y))
                points.appendChild(point)

            hash = hashlib.sha256()
            for p in points.childNodes:
                for name, value in p.attributes.items():
                    hash.update(name.encode())
                    hash.update(value.encode())
            signature = hash.hexdigest()
            points.setAttribute("signature", signature)

            try:
                with open(xml_path, "w", encoding="utf-8") as f:
                    xml_str = run.toxml(encoding="ascii").decode(
                        encoding="utf-8", errors="ignore"
                    )
                    f.write(xml_str)
                    Log.d(f"Added <points> to XML file: {xml_path}")
            except OSError as ose:  # FileNotFoundError
                Log.e(f"Filesystem error writing XML: {xml_path}")
                Log.e("Error Details:", ose.strerror)
                self.detect_change()
            except UnicodeError as ue:  # UnicodeEncodeError, UnicodeDecodeError
                Log.e(f"Unicode error writing XML: {xml_path}")
                Log.e("Error Details:", ue.reason)
                self.detect_change()

    def markerMoveFinished(self, marker):
        ax = self.graphWidget
        ax1 = self.graphWidget1
        ax2 = self.graphWidget2
        ax3 = self.graphWidget3
        tt1 = marker.value()
        tx1 = next(x for x, y in enumerate(self.xs) if y >= tt1)
        if abs(self.xs[tx1] - tt1) > abs(self.xs[tx1 - 1] - tt1):
            tx1 -= 1
        marker.setValue(self.xs[tx1])  # snap to nearest point
        marker_idx = -1
        for idx, pm in enumerate(self.poi_markers):
            if pm.value() == marker.value():
                marker_idx = idx
                break
        if self.moved_markers[marker_idx] == False:
            Log.d(
                f"Marker {marker_idx} has been moved by the user! Flagged for model tuning."
            )
        # clear flag if it moved from AI directive; only set on manual movement
        # if not self.AI_moving_marker else False
        self.moved_markers[marker_idx] = True
        self.detect_change()
        # setXRange for 'ax' all the time on marker move to keep markers in view (except for Step 2)
        if self.stateStep > 0:
            tt0 = self.poi_markers[0].value()
            tx0 = next(x for x, y in enumerate(self.xs) if y >= tt0)
            tt2 = self.poi_markers[-1].value()
            tx2 = next(x for x, y in enumerate(self.xs) if y >= tt2)
            ax.setXRange(tt0, tt2, padding=0.12)
            # Prevent empty slices
            if tx0 >= tx2:
                tx0 = 0
                tx2 = len(self.xs) - 1
            mn = min(
                np.amin(self.ys_freq_fit[tx0:tx2]),
                np.amin(self.ys_fit[tx0:tx2]),
                np.amin(self.ys_diff_fit[tx0:tx2]),
            )
            mx = max(
                np.amax(self.ys_freq_fit[tx0:tx2]),
                np.amax(self.ys_fit[tx0:tx2]),
                np.amax(self.ys_diff_fit[tx0:tx2]),
            )
            ax.setYRange(mn, mx, padding=0.05)
        if self.stateStep in range(1, 7):
            cur_val = marker.value()
            cur_idx = next(x for x, y in enumerate(self.xs) if y >= cur_val)
            if cur_idx == len(self.xs) - 1:
                return  # do not process skipped points on marker move
            ws = self.getContextWidth()[0]
            pad = 0.05 if self.stateStep >= 3 else 0.05
            # Calculate safe index boundaries prior to setting ranges
            slice_start, slice_end = [tx1 - ws, tx1 + ws]
            if slice_start < 0:
                slice_start = 0
            if slice_end > len(self.xs) - 1:
                slice_end = len(self.xs) - 1
            if slice_start >= slice_end:
                slice_start = 0
                slice_end = len(self.xs) - 1
            ax1.setXRange(self.xs[slice_start], self.xs[slice_end], padding=0)
            ax2.setXRange(self.xs[slice_start], self.xs[slice_end], padding=0)
            ax3.setXRange(self.xs[slice_start], self.xs[slice_end], padding=0)
            if self.stateStep >= 3:
                ax1.setYRange(
                    np.min(self.ys_freq_fit[slice_start:slice_end]),
                    np.max(self.ys_freq_fit[slice_start:slice_end]),
                    padding=pad,
                )
                ax2.setYRange(
                    np.min(self.ys_diff_fit[slice_start:slice_end]),
                    np.max(self.ys_diff_fit[slice_start:slice_end]),
                    padding=pad,
                )
                ax3.setYRange(
                    np.min(self.ys_fit[slice_start:slice_end]),
                    np.max(self.ys_fit[slice_start:slice_end]),
                    padding=pad,
                )
                pos1 = np.column_stack((self.xs[tx1], self.ys_freq_fit[tx1]))
                pos2 = np.column_stack((self.xs[tx1], self.ys_diff_fit[tx1]))
                pos3 = np.column_stack((self.xs[tx1], self.ys_fit[tx1]))
            else:
                ax1.setYRange(
                    np.min(self.ys_freq[slice_start:slice_end]),
                    np.max(self.ys_freq[slice_start:slice_end]),
                    padding=pad,
                )
                ax2.setYRange(
                    np.min(self.ys_diff[slice_start:slice_end]),
                    np.max(self.ys_diff[slice_start:slice_end]),
                    padding=pad,
                )
                ax3.setYRange(
                    np.min(self.ys[slice_start:slice_end]),
                    np.max(self.ys[slice_start:slice_end]),
                    padding=pad,
                )
                pos1 = np.column_stack((self.xs[tx1], self.ys_freq[tx1]))
                pos2 = np.column_stack((self.xs[tx1], self.ys_diff[tx1]))
                pos3 = np.column_stack((self.xs[tx1], self.ys[tx1]))
            self.star1.setData(pos=pos1)
            self.star2.setData(pos=pos2)
            self.star3.setData(pos=pos3)
        # if (
        #     self.moved_markers[self.AI_SelectTool_At]
        #     and self.AI_SelectTool_Frame.isVisible()
        # ):
        #     # move AI Tool to new marker location
        #     self.summaryAt(self.AI_SelectTool_At)

    def getRunInfo(self):
        """
        Load and display information about a run from an XML file, initializing
        a GUI to view or edit the run's details.

        This method reads an XML file specified by `self.xml_path` to extract
        attributes such as the run's name, associated CSV file path, ruling
        (e.g., good or bad), and optionally, the username of the parent control.
        It ensures that only one instance of the Run Info GUI is active, and
        manages communication between the main thread and a worker thread for
        GUI display and user interaction.

        If the XML path is invalid or not provided, the method does nothing.

        Attributes:
            self.xml_path (str): Path to the XML file containing the run information.
            self.parent: Reference to the parent object (if any), used to extract the
                username for run metadata.
            self.bThread (QtCore.QThread): Thread handling the Run Info GUI worker.
            self.bWorker (QueryRunInfo): Worker object for the Run Info GUI.

        Raises:
            Exception: If there are issues reading or parsing the XML file, or if
                GUI initialization fails.

        Example:
            self.xml_path = "path/to/run_info.xml"
            self.getRunInfo()
        """
        # Check if the XML path is provided
        if self.xml_path != None:
            Log.d(tag=TAG, msg=f"Loaded xml_path={self.xml_path}")

            # Read the XML file's content.
            xml_text = ""
            with open(self.xml_path, "r", encoding="utf-8") as f:
                xml_text = f.read()

            # Decode if the content is in bytes format.
            if isinstance(xml_text, bytes):
                xml_text = xml_text.decode()

            # Parse the XML content and extract attributes from
            # the XML.
            xml = minidom.parseString(xml_text)
            run = xml.documentElement
            run_name = run.getAttribute("name")
            run_path = self.xml_path[0:-4] + ".csv"
            is_good = run.getAttribute("ruling")

            # Get the username from the parent control, if available.
            user_name = (
                None
                if self.parent == None
                else self.parent.ControlsWin.username.text()[6:]
            )
            # check signatures of XML, render a new QueryRunInfo() and allow saving changes
            # (when editing runinfo, append to existing audit, not overwrite as new CAPTURE).
            if hasattr(self, "bThread"):
                if self.bThread.isRunning():
                    Log.w("Run Info GUI already open. Re-showing instead.")
                    self.bWorker.hide()
                    self.bWorker.show()
                    return

            # Initialize the thread and worker for the Run Info GUI.
            self.bThread = QtCore.QThread()
            self.bWorker = QueryRunInfo(
                run_name=run_name,
                run_path=run_path,
                run_ruling=is_good,
                user_name=user_name,
                recall_from=self.xml_path,
                parent=self.parent,
            )  # TODO: more secure to pass user_hash (filename)

            # Configure the Run Info GUI worker.
            self.bWorker.setRuns(1, 0)
            self.bThread.started.connect(self.bWorker.show)
            self.bWorker.finished.connect(self.bThread.quit)
            self.bWorker.finished.connect(self.update_run_names)

            # IPC signal to get the updated path name from the Run Info window on
            # change.
            self.bWorker.updated_run.connect(self.update_current_run_info)
            self.bWorker.updated_xml_path.connect(self.setXmlPath)

            # Start the thread to display the Run Info GUI
            self.bThread.start()

    def update_current_run_info(self, xml_path, new_name, old_name, date):
        """
        Updates the current run information in the combo box and the `run_names` dictionary.

        Args:
            new_name (str): The new name to update in the combo box and dictionary.
            old_name (str): The old name to search for in the combo box and dictionary.
            date (str): The date associated with the run, used to form the complete name.

        Raises:
            None: Logs an error message if the old name with the specified date is not found in the combo box.

        Updates:
            - If the item with the old name exists in the combo box, updates it with the new name.
            - Searches for a key in the `run_names` dictionary that contains the old name followed by a colon (:).
            If found, extracts the part of the key after the colon, removes the old key, and adds a new key with
            the new name and the extracted value.
            - Updates the `text_Created` field to display the new name and date.

        Example:
            If the combo box contains "OldName (2024-11-20)" and the `run_names` dictionary contains:
                {
                    "OldName:Details": "value1"
                }
            Calling `update_current_run_info("NewName", "OldName", "2024-11-20")` will:
            - Update the combo box to "NewName (2024-11-20)"
            - Update the dictionary to:
                {
                    "NewName:Details": "NewName"
                }
            - Set `text_Created` to "NewName (2024-11-20)".
        """
        index = self.cBox_Runs.findText(f"{old_name} ({date})")

        # Check if the old name exists in the combo box
        if index != -1:
            # Update the item with the new name
            self.cBox_Runs.setItemText(index, f"{new_name} ({date})")
        else:
            Log.e(
                TAG, f"Item with name '{old_name} ({date})' not found in the combo box."
            )
        for key in list(self.run_names.keys()):  # Use list to avoid runtime changes
            if f"{old_name}:" in key:
                # Extract the part of the key after the ':'
                _, after_colon = key.split(":", 1)  # Split at the first ':'
                # Store the value and remove the entry
                value = self.run_names.pop(key)
                after_colon = after_colon.strip()
                break
        value = self.run_timestamps.pop(key)
        self.run_timestamps[f"{new_name}:{after_colon}"] = value
        self.run_names[f"{new_name}:{after_colon}"] = new_name
        self.text_Created.setText(f"Loaded: {new_name} ({date})")
        if hasattr(self, "_batched_runs") and self._batched_runs:
            self._current_run = self.text_Created.text()
        self.loaded_datapath = xml_path[:-4] + ".csv"

    def update_run_names(self):
        """
        Used as a reciever from QueryRunInfo to update the xml_path name
        to the modified xml_path name.
        """
        if self.bWorker.run_name_changed:
            loaded_idx = self.cBox_Runs.currentIndex()
            devs = FileStorage.DEV_get_all_device_dirs()
            for i, _ in enumerate(devs):
                self.update_run(i)
            self.cBox_Runs.setCurrentIndex(loaded_idx)

    def analyze_data(self, data_path: str) -> None:
        """Load and prepare run data for analysis.

        Reads the CSV at `data_path`, sanitizes backward-time jumps, computes
        smoothed resonance / dissipation / difference curves, restores or predicts
        POIs from a companion XML file or predictive models, applies optional drop-effect
        corrections and difference-factor optimization, then populates all plotting
        widgets and internal state for the analysis workflow.

        Args:
            data_path: Absolute or relative path to the run CSV file.  A companion
                XML file with the same base name may be read to restore prior POIs
                and run parameters.  The CSV must span at least 3 seconds; shorter
                runs are rejected with a logged error and return early.

        Side Effects:
            Mutates many instance attributes including `xs`, `ys`, `ys_freq`,
            `ys_diff`, `ys_fit`, `poi_markers`, `smooth_factor`,
            `loaded_datapath`, `stateStep`, `model_result`, and
            `model_candidates`.  Performs several UI updates (clears/repopulates
            plot widgets, updates progress text, enables/disables navigation
            buttons).

        Note:
            When a QModel finds all six valid POIs, the routine
            auto-advances to the summary step (`stateStep = 6`) and marks the
            dataset as changed.  On any non-fatal failure the method falls back to
            manual POI selection rather than re-raising.
        """
        self._init_analysis_state(data_path)
        relative_time = resonance_frequency = dissipation = None
        poi_vals, start_stop, curves = [], [0, -1], {}

        try:
            Log.i(f"Analysis file = {data_path}")
            relative_time, _, resonance_frequency, dissipation = self._load_run_data(
                data_path
            )

            if relative_time[-1] < 3:
                Log.e(
                    "ERROR: Data run must be at least 3 seconds in total runtime to analyze."
                )
                return  # Finally still executes; the plotting section below is skipped

            self._drop_effect_source_data = (
                data_path,
                relative_time.copy(),
                resonance_frequency.copy(),
                dissipation.copy(),
            )

            poi_vals, fill_type = self._load_xml_pois(data_path)
            self._apply_poi_state(poi_vals, fill_type)

            poi_vals = self._run_model_prediction(
                poi_vals, relative_time, resonance_frequency, dissipation
            )

            self.graphWidget.removeItem(self._text2)
            self._text1.setHtml(
                "<span style='font-size: 14pt'>Showing data for analysis... </span>"
            )

            dissipation, resonance_frequency = self._apply_signal_corrections(
                dissipation,
                resonance_frequency,
                poi_vals,
                operation="initial-load",
            )

            curves, start_stop = self._compute_signal_curves(
                relative_time,
                resonance_frequency,
                dissipation,
                poi_vals,
                savgol_filter,
                argrelextrema,
            )

            self._update_analyze_progress(100, "Reading Run Data...")

        except Exception:
            self.progress_value_steps.clear()
            self._log_traceback()
            Log.w(
                "An error occurred loading this run! Please manually select points for Analysis."
            )

        finally:
            curves = self._recover_missing_curves(
                curves, relative_time, resonance_frequency, dissipation, savgol_filter
            )
            self._wait_for_progress_bar()

        self._render_analysis_plots(curves, poi_vals, start_stop,
                                    render_inplace=False)
        self._save_analysis_state(
            curves, relative_time, resonance_frequency, dissipation
        )
        self._advance_analysis_step(poi_vals)

    def _init_analysis_state(self, data_path):
        """Reset per-run analysis state and configure navigation buttons."""
        self.stateStep = -1
        self.loaded_datapath = data_path
        self._drop_effect_source_data = None
        self.btn_Back.setEnabled(False)
        self.btn_Next.setEnabled(True)

    def _load_run_data(
        self, data_path: str
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Read a run CSV and sanitize backward-time rows.

        Detects the presence of an "Ambient" temperature column in the header to
        select the correct column indices, then removes any rows where the relative
        timestamp goes backward using a single vectorized pass.

        Args:
            data_path: Path to the run CSV file.  The file must be openable via
                `secure_open` and must contain at least the standard QATCH columns
                for time, temperature, resonance frequency, and dissipation.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: A four-element
            tuple of `(relative_time, temperature, resonance_frequency,
            dissipation)` as 1-D float arrays, sanitized of time-jump artefacts.
            The original file is never modified.
        """
        with secure_open(data_path, "r", "capture") as f:
            header = next(f)
            if isinstance(header, bytes):
                header = header.decode()
            csv_cols = (2, 4, 6, 7) if "Ambient" in header else (2, 3, 5, 6)
            data = loadtxt(f.readlines(), delimiter=",", usecols=csv_cols)

        relative_time = data[:, 0]
        temperature = data[:, 1]
        resonance_frequency = data[:, 2]
        dissipation = data[:, 3]

        # Vectorized time-jump detection(s).
        backward = np.where(np.diff(relative_time) < 0)[0]
        if backward.size:
            Log.w(
                f"Warning: time jump(s) observed at the following indices: {backward.tolist()}"
            )

            keep = np.ones(len(relative_time), dtype=bool)
            keep[backward] = False
            relative_time = relative_time[keep]
            temperature = temperature[keep]
            resonance_frequency = resonance_frequency[keep]
            dissipation = dissipation[keep]

            Log.w(
                "Time jumps removed from dataset for analysis purposes (original file unchanged)"
            )

        return relative_time, temperature, resonance_frequency, dissipation

    def _load_xml_pois(self, data_path: str):
        """Parse the companion XML file to restore prior POI indices and run params.

        Uses `xml.etree.ElementTree` to extract the most-recent
        `<points>` and `<params>` blocks.  Child elements are iterated directly.

        Args:
            data_path: Path to the run CSV.  The XML file is expected at the same
                location with a `.xml` extension (or at `self.xml_path` when
                that override is set).  If the file does not exist or
                `self.askForPOIs` is `False`, defaults are returned immediately.

        Returns:
            tuple[list[int], int]: A two-element tuple of
            `(poi_vals, fill_type)` where `poi_vals` is a sorted list of
            integer POI indices (empty when none are found) and `fill_type` is
            an integer channel count (`-1` when not present in the XML).
        """
        poi_vals = []
        fill_type = -1
        if not self.askForPOIs:
            return poi_vals, fill_type

        xml_path = (data_path[:-4] + ".xml") if self.xml_path is None else self.xml_path
        if not os.path.exists(xml_path):
            Log.w(TAG, f'Missing XML file: Expected at "{xml_path}" for this run.')
            return poi_vals, fill_type

        root = ET.parse(xml_path).getroot()

        # Get POI point values
        all_points = root.findall(".//points")
        if all_points:
            for child in all_points[-1]:  # most-recent <points> block
                raw = child.get("value", "")
                try:
                    poi_vals.append(int(raw))
                except ValueError:
                    Log.e(f'Point value "{raw}" in XML is not an integer.')
            poi_vals.sort()
        else:
            Log.d("No points found in XML file for this run.")

        # Run parameters
        all_params = root.findall(".//params")
        if all_params:
            for child in all_params[-1]:  # most-recent <params> block
                name = child.get("name", "")
                raw = child.get("value", "")
                try:
                    if name == "fill_type":
                        fill_type = int(raw)
                except ValueError:
                    Log.e(f'Param "{name}" in XML is not an integer.')
        else:
            Log.d("No params found in XML file for this run.")

        return poi_vals, fill_type

    def _apply_poi_state(self, poi_vals: List[Any], fill_type: int) -> None:
        """Updates instance state flags based on restored POIs and data fill type.

        This method synchronizes the UI state with data recovered from an XML file.
        If a full set of 6 POIs is found, the workflow skips directly to the summary
        view (Step 6). If partial markers exist, it disables the initial POI prompt
        to allow for manual re-analysis.

        Args:
            poi_vals: A list of POI values retrieved from the XML.
            fill_type: The number of channels detected in the current data set.
        """
        # Reset transient state flags
        self.show_analysis_immediately = False
        self.model_run_this_load = False
        self.prior_points_in_xml = False

        if self.askForPOIs:
            if len(poi_vals) == 6:
                self.askForPOIs = False
                self.prior_points_in_xml = True
                self.stateStep = 6  # Skip straight to summary
                Log.d(f"Found prior POIs from XML file: {poi_vals}")

            elif len(self.poi_markers) > 0:
                # Re-analyse Step 1; prevent auto-advancing to Summary
                self.askForPOIs = False

        # Update channel configuration
        Log.d(f"Number of channels (fill_type): {fill_type}")
        self.parent.num_channels = fill_type

    def _run_model_prediction(
        self,
        poi_vals: List[Any],
        relative_time: np.ndarray,
        resonance_frequency: np.ndarray,
        dissipation: np.ndarray,
    ) -> List[Any]:
        """Orchestrates the POI auto-fitting fallback chain.

        Attempts to predict POIs the current fallback strategy:
            1. QModel Onyx (v7)
            2. QModel v6 (YOLO26)
            3. QModel v4 (Fusion)
            4. ModelData.

        Args:
            poi_vals: Current list of POI values.
            relative_time: Array of time offsets for the dataset.
            resonance_frequency: Array of frequency shifts.
            dissipation: Array of dissipation values.

        Returns:
            The best available list of POIs. If pre-existing markers exist,
            returns a truncated list containing only [start, end].
        """
        # Exit early if a result already exists from a prior load
        if self.model_result != -1:
            return poi_vals

        # Initialize/Reset model state
        self.model_result = -1
        self.model_candidates = None
        self.model_engine = "None"

        poi_vals = self._try_qmodel_v7(poi_vals)

        if self.model_result == -1:
            poi_vals = self._try_qmodel_v6(poi_vals)

        if self.model_result == -1:
            poi_vals = self._try_qmodel_v4(poi_vals)

        if self.model_result == -1:
            poi_vals = self._try_model_data(
                poi_vals, relative_time, resonance_frequency, dissipation
            )

        # If partial markers exist, force manual entry for the middle points
        if self.poi_markers:
            return [poi_vals[0], poi_vals[-1]]

        return poi_vals

    def _try_qmodel_v7(self, poi_vals: List[int]) -> List[int]:
        """Attempts POI prediction using the QModel Onyx (v7) engine.

        NOTE: The POST point is not predicted with this model and is simply filled!

        Args:
            poi_vals: The current list of POI indices.

        Returns:
            The updated list of POI indices if successful; otherwise, returns
            the original `poi_vals` and sets `self.model_result` to -1 for fallback.
        """
        if not Constants.QModel7_predict:
            return poi_vals

        # Skip inference if XML already provided a full set of valid points
        if self.prior_points_in_xml:
            self.model_result = poi_vals
            self.model_engine = "QModel Onyx skipped (using prior points)"
            return poi_vals

        msg = "Auto-fitting points with QModel Onyx..."
        Log.w(f"{msg} (may take a few seconds)")
        self._text1.setHtml(f"<span style='font-size: 14pt'>{msg}</span>")
        self.graphWidget.addItem(self._text2, ignoreBounds=True)
        QtCore.QCoreApplication.processEvents()

        try:
            # File access and inference
            with secure_open(self.loaded_datapath, "r", "capture") as f:
                fh = BytesIO(f.read())

            predict_result, detected_channels = self.QModel_v7_predictor.predict(
                file_buffer=fh, progress_signal=self.v7_predict_progress
            )

            if not self.parent.num_channels:
                self.parent.num_channels = detected_channels

            # Extract predictions
            predictions = []
            candidates = []

            for i in range(6):
                data = predict_result.get(f"POI{i + 1}", {})
                indices = data.get("indices", [-1]) or [-1]
                confidences = data.get("confidences", [-1]) or [-1]

                predictions.append(indices[0])
                candidates.append((indices, confidences))

            # Update model state
            self.model_run_this_load = True
            self.model_result = predictions
            self.model_candidates = candidates
            self.model_engine = f"QModel Onyx - {detected_channels}ch"

            # Validate
            # NOTE: Legacy POI3 (POST point) is ignored here!
            if isinstance(self.model_result, list) and len(self.model_result) == 6:
                poi_vals = list(self.model_result)
                if poi_vals[2] == -1 and poi_vals[1] != -1:
                    poi_vals[2] = poi_vals[1] + 2
            else:
                self.model_result = -1

        except Exception as e:
            self._log_traceback(debug=True)
            Log.e(f"Error using 'QModel Onyx': {e}")
            Log.e(TAG, "Falling back to next available model.")
            self.model_result = -1

        return poi_vals

    def _try_qmodel_v6(self, poi_vals: List[int]) -> List[int]:
        """Attempts POI prediction using the QModel v6 (YOLO26) engine.

        NOTE: The POST point is not predicted with this model and is simply filled!

        Args:
            poi_vals: The current list of POI indices.

        Returns:
            The updated list of POI indices if successful; otherwise, returns
            the original `poi_vals` and sets `self.model_result` to -1 for fallback.
        """
        if not Constants.QModel6_predict:
            return poi_vals

        # Skip inference if XML already provided a full set of valid points
        if self.prior_points_in_xml:
            self.model_result = poi_vals
            self.model_engine = "QModel v6 (YOLO26) skipped (using prior points)"
            return poi_vals

        msg = "Auto-fitting points with QModel v6 (YOLO26)..."
        Log.w(f"{msg} (may take a few seconds)")
        self._text1.setHtml(f"<span style='font-size: 14pt'>{msg}</span>")
        self.graphWidget.addItem(self._text2, ignoreBounds=True)
        QtCore.QCoreApplication.processEvents()

        try:
            # File access and inference
            with secure_open(self.loaded_datapath, "r", "capture") as f:
                fh = BytesIO(f.read())

            # self._QModel_create_new_progress_dialog()
            # self.progressBarDiag.setRange(0, 100)

            predict_result, detected_channels = self.QModel_v6_predictor.predict(
                file_buffer=fh, progress_signal=self.v6_predict_progress
            )
            # QtCore.QTimer.singleShot(1000, self.progressBarDiag.hide)

            if not self.parent.num_channels:
                self.parent.num_channels = detected_channels

            # Extract predictions
            predictions = []
            candidates = []

            for i in range(6):
                data = predict_result.get(f"POI{i + 1}", {})
                indices = data.get("indices", [-1]) or [-1]
                confidences = data.get("confidences", [-1]) or [-1]

                predictions.append(indices[0])
                candidates.append((indices, confidences))

            # Update model state
            self.model_run_this_load = True
            self.model_result = predictions
            self.model_candidates = candidates
            self.model_engine = f"QModel v6 (YOLO26) - {detected_channels}ch"

            # Validate
            # NOTE: Legacy POI3 (POST point) is ignored here!
            if isinstance(self.model_result, list) and len(self.model_result) == 6:
                poi_vals = list(self.model_result)
                if poi_vals[2] == -1 and poi_vals[1] != -1:
                    poi_vals[2] = poi_vals[1] + 2
            else:
                self.model_result = -1

        except Exception as e:
            self._log_traceback(debug=True)
            Log.e(f"Error using 'QModel v6 (YOLO26)': {e}")
            Log.e(TAG, "Falling back to next available model.")
            self.model_result = -1

        return poi_vals

    def _try_qmodel_v4(self, poi_vals: List[int]) -> List[int]:
        """Attempts POI prediction using the QModel v4 (Fusion) engine.

        NOTE: The POST point is not predicted with this model and is simply filled!

        Args:
            poi_vals: The current list of POI indices.

        Returns:
            The updated list of POI indices if successful; otherwise, returns
            the original `poi_vals` and sets `self.model_result` to -1.
        """
        if not Constants.QModel4_predict:
            return poi_vals

        msg = "Auto-fitting points with QModel v4 (Fusion)..."
        Log.w(f"{msg} (may take a few seconds)")
        self._text1.setHtml(f"<span style='font-size: 14pt'>{msg}</span>")
        self.graphWidget.addItem(self._text2, ignoreBounds=True)
        QtCore.QCoreApplication.processEvents()

        try:
            with secure_open(self.loaded_datapath, "r", "capture") as f:
                fh = BytesIO(f.read())

            predict_result = self.QModel_v4_predictor.predict(
                file_buffer=fh,
                visualize=False,
                progress_signal=self.v4_predict_progress,
                use_partial_fills=self.partial_fills_checkbox.isChecked(),
            )

            predictions = []
            candidates = []

            for i in range(6):
                data = predict_result.get(f"POI{i + 1}", {})
                indices = data.get("indices", [-1]) or [-1]
                confidences = data.get("confidences", [-1]) or [-1]
                predictions.append(indices[0])
                candidates.append((indices, confidences))

            # Update model state
            self.model_run_this_load = True
            self.model_result = predictions
            self.model_candidates = candidates
            self.model_engine = "QModel v4 (Fusion)"

            # Validate
            # NOTE: Legacy POI3 (POST point) is ignored here!
            if isinstance(self.model_result, list) and len(self.model_result) == 6:
                poi_vals = list(self.model_result)
                if poi_vals[2] == -1 and poi_vals[1] != -1:
                    poi_vals[2] = poi_vals[1] + 2
            else:
                self.model_result = -1

        except Exception as e:
            self._log_traceback(debug=True)
            Log.e(f"Error using 'QModel v4 (Fusion)': {e}")
            self.model_result = -1

        return poi_vals

    def _try_model_data(
        self,
        poi_vals: List[int],
        relative_time: np.ndarray,
        resonance_frequency: np.ndarray,
        dissipation: np.ndarray,
    ) -> List[int]:
        """Attempts POI prediction using the legacy ModelData predictor.

        This serves as the final algorithmic fallback tier if everything went wrong :)

        NOTE: Unlike the YOLO models, this method directly clears and repopulates
        the provided `poi_vals`!

        Args:
            poi_vals: The current list of POI indices to be updated.
            relative_time: Array of time offsets.
            resonance_frequency: Array of frequency shift data.
            dissipation: Array of dissipation data.

        Returns:
            The updated list of POI indices. Returns the original list if the
            feature is disabled or a critical error occurs.
        """
        if not Constants.ModelData_predict:
            return poi_vals

        try:
            self.model_run_this_load = True
            # IdentifyPoints returns a list of indices or -1 on failure
            result = self.dataModel.IdentifyPoints(
                self.loaded_datapath, relative_time, resonance_frequency, dissipation
            )
            self.model_result = result
            self.model_engine = "ModelData"

            if isinstance(result, list):
                poi_vals.clear()
                self.model_select = []
                self.model_candidates = []

                for point in result:
                    self.model_select.append(0)
                    if isinstance(point, list):
                        self.model_candidates.append(point)
                        # Extract the index (first element of the first candidate)
                        poi_vals.append(point[0][0])
                    else:
                        # Data format: simple index integer
                        self.model_candidates.append([point])
                        poi_vals.append(point)

            elif result == -1:
                Log.w("ModelData failed to auto-calculate points for this run.")
            else:
                Log.e("ModelData returned an unexpected response format.")

        except Exception as e:
            self._log_traceback(debug=False)
            Log.e(f"Legacy ModelData execution failed: {e}")

        return poi_vals

    def _apply_signal_corrections(
        self,
        dissipation: np.ndarray,
        resonance_frequency: np.ndarray,
        poi_vals: List[int],
        operation: str,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Applies drop-effect correction vectors to signal data.

        If the drop-effect correction UI option is enabled, this method invokes
        a correction algorithm to adjust the dissipation and resonance frequency
        arrays based on the provided POIs.

        Args:
            dissipation: Array of raw dissipation values.
            resonance_frequency: Array of raw resonance frequency values.
            poi_vals: List of indices identifying key POIs.
            operation: Analysis stage requesting the correction (for debug).

        Returns:
            A tuple of (dissipation, resonance_frequency). Arrays will be the
            corrected versions if the feature is active and valid; otherwise,
            the original input arrays are returned.
        """
        if not self.drop_effect_cancelation_checkbox.isChecked():
            Log.d(
                TAG,
                "Drop effect correction skipped (disabled): "
                f"operation={operation}, file={self.loaded_datapath}",
            )
            return dissipation, resonance_frequency

        corrected_diss, corrected_rf = self._correct_drop_effect(
            self.loaded_datapath, poi_vals, "process", operation=operation
        )

        if corrected_diss is not None:
            dissipation = corrected_diss

        if corrected_rf is not None:
            resonance_frequency = corrected_rf

        return dissipation, resonance_frequency

    def _compute_smooth_params(self, xs: np.ndarray) -> Tuple[int, int, bool, int]:
        """Derives Savitzky-Golay window sizes and the 90-second split index.

        Calculates smoothing factors based on total runtime. It defines a 'split index'
        at the 90-second mark to allow for different smoothing intensities between
        the initial phase and extended data.

        Args:
            xs: Array of time samples (assumed to be sorted).

        Returns:
            A tuple containing:
                - smooth_factor (int): Primary window size (forced odd, 3-69).
                - t_split (int): Index of the first sample past 90s.
                - extend_data (bool): True if there is sufficient data beyond 90s.
                - extend_smf (int): Coarser window size for extended data (forced odd).
        """
        total_runtime = xs[-1]

        # Compute primary smooth factor
        smooth_factor = int(total_runtime * Constants.smooth_factor_ratio)
        if smooth_factor % 2 == 0:
            smooth_factor += 1
        smooth_factor = max(3, min(69, smooth_factor))

        Log.i(TAG, f"Total run time: {total_runtime} secs")
        Log.d(TAG, f"Smoothing: {smooth_factor} | Applying for first 90s.")

        # np.searchsorted uses binary search O(log n) vs the O(n) generator next()
        t_split = int(np.searchsorted(xs, 90, side="right"))
        extend_data = total_runtime > 90

        # Compute extended smoothing factor (forced to odd)
        extend_smf = int(smooth_factor / 20)
        if extend_smf % 2 == 0:
            extend_smf += 1

        # Check if there is enough "padding" to apply extended smoothing
        if extend_data and len(xs) < (t_split + 2 * extend_smf):
            Log.w(
                "Insufficient points after 90s for effective downsampling. "
                "Disabling extended smoothing."
            )
            t_split = len(xs)
            extend_data = False

        return smooth_factor, t_split, extend_data, extend_smf

    def _apply_savgol(
        self,
        signal: np.ndarray,
        smooth_factor: int,
        t_split: int,
        extend_data: bool,
        extend_smf: int,
        savgol_filter: Callable[..., np.ndarray],
        deriv: int = 0,
    ) -> np.ndarray:
        """Applies a Savitzky-Golay filter with an optional dual-window strategy.

        Smoothes the input signal using a primary window size up to the split point.
        If extended data processing is enabled, it applies a secondary (usually
        coarser) window to the remainder of the signal and concatenates the results.

        Args:
            signal: The input numerical array to be smoothed.
            smooth_factor: Window length for the primary segment (must be odd).
            t_split: The index at which to split the signal for dual-window processing.
            extend_data: Whether to apply a different smoothing factor beyond t_split.
            extend_smf: Target window length for the extended segment.
            savgol_filter: The filter function (e.g., scipy.signal.savgol_filter).
            deriv: The order of the derivative to compute. Defaults to 0 (smoothing).

        Returns:
            A smoothed NumPy array of the same length as the input signal.
        """
        # Process the primary segment (up to t_split)
        primary_window = max(smooth_factor, 3)
        result = savgol_filter(signal[:t_split], primary_window, 1, deriv)

        if not extend_data:
            return result

        # Process the extended segment
        remainder = signal[t_split:]
        rem_len = len(remainder)

        if rem_len > 0:
            # Window size must be odd and: 1 < window_size <= segment_length
            ext_window = min(rem_len, extend_smf)
            if ext_window % 2 == 0:
                ext_window = max(3, ext_window - 1)
            ext_window = max(3, ext_window)

            ext = savgol_filter(remainder, ext_window, 1, deriv)
            return np.concatenate((result, ext))

        return result

    def _compute_signal_curves(
        self,
        relative_time: np.ndarray,
        resonance_frequency: np.ndarray,
        dissipation: np.ndarray,
        poi_vals: list,
        savgol_filter: Callable,
        argrelextrema: Callable,
    ) -> Tuple[dict, list[int, int]]:
        """Compute all smoothed signal curves and derive initial run-boundary candidates.

        Applies Savitzky-Golay smoothing to the raw dissipation, resonance-
        frequency shift, and computed difference signals.  Uses the two highest
        2nd-derivative maxima of the smoothed dissipation to locate the rough
        analysis window, then refines the start/stop indices using a noise-floor
        threshold on the difference curve.

        Args:
            relative_time: 1-D monotonically increasing array of sample timestamps
                in seconds.
            resonance_frequency: 1-D array of raw resonance-frequency measurements
                aligned with `relative_time`.
            dissipation: 1-D array of raw dissipation measurements aligned with
                `relative_time`.
            poi_vals: Current candidate POI indices.  Used only to suppress
                spurious boundary-detection warnings when a model or XML has
                already provided valid points.
            savgol_filter: `scipy.signal.savgol_filter`.
            argrelextrema: `scipy.signal.argrelextrema`.

        Returns:
            tuple[dict, list[int, int]]: A two-element tuple `(curves,
            start_stop)` where `curves` is a dict with keys `xs`, `ys`,
            `ys_freq`, `ys_diff`, `ys_fit`, `ys_freq_fit`,
            `ys_diff_fit`, `ys_diss_2ndd`, and `smooth_factor`; and
            `start_stop` is `[begin_idx, end_idx]` representing the estimated
            analysis window in sample-index space.

        NOTE: Several arrays that existed in the original implementation
            (`ys_diss_diff_avg`/ `zeros3`, `minima_*`, `ys_diff_fine`,
            `ys_diff_diff`, `ys_diff_2ndd`) were computed but never used. These have been
            removed!
        """
        xs = relative_time
        n = len(xs)
        smooth_factor, t_split, extend_data, extend_smf = self._compute_smooth_params(
            xs
        )

        def sg(sig: np.ndarray, deriv: int = 0) -> np.ndarray:
            """Convenience closure over the smoothing parameters"""
            return self._apply_savgol(
                sig,
                smooth_factor,
                t_split,
                extend_data,
                extend_smf,
                savgol_filter,
                deriv,
            )

        # Dissipation smoothing and 2nd derivative
        ys_fit_raw = sg(dissipation)
        ys_diss_diff = sg(ys_fit_raw, deriv=1)
        ys_diss_2ndd = sg(ys_diss_diff, deriv=1)

        # Rough boundary detection via the two highest 2nd-derivative maxima
        maxima_idx = argrelextrema(ys_diss_2ndd, np.greater)[0]
        maxima_val = ys_diss_2ndd[maxima_idx]

        if len(maxima_idx) < 2:
            # Degenerate signal: fall back to a full-width window
            t_start, t_stop = 0, n - 1
        else:
            top2_pos = np.argpartition(maxima_val, -2)[-2:]
            top2_idx = np.sort(maxima_idx[top2_pos])  # ascending by sample position
            t_start = int(top2_idx[0])
            t_stop = int(top2_idx[1]) + 3 * smooth_factor

        no_model_no_poi = not self.model_run_this_load and len(poi_vals) == 0
        if t_stop < n / 2 or t_stop >= n:
            if no_model_no_poi:
                Log.w(
                    f"Stop time index was {t_stop} out of {n} but that seems unlikely!"
                )
                Log.w('Please confirm "End Point" during Step 1 point selection.')
            t_stop = n - 1
        if t_stop - t_start < n / 3 or t_start > n / 2:
            if no_model_no_poi:
                Log.w(
                    f"Start time index was {t_start} out of {n} but that seems unlikely!"
                )
                Log.w('Please confirm "Begin Point" during Step 1 point selection.')
            t_start = 100

        # Baseline window (first ~0.5-2 s of the run)
        if xs[t_start] < 0.5:
            t_0p5 = 0
        else:
            t_0p5 = min(int(np.searchsorted(xs, 0.5, side="right")), n - 1)

        if xs[t_start] < 2.0:
            t_1p0 = t_start
        else:
            t_1p0 = min(int(np.searchsorted(xs, 2.0, side="right")), n - 1)

        if t_0p5 == t_1p0:
            t_1p0 = min(int(np.searchsorted(xs, xs[t_1p0] + 1.5, side="right")), n - 1)
            if t_1p0 == t_0p5:
                # still equal at the array boundary
                t_1p0 = min(t_0p5 + 1, n - 1)

        # Scale dissipation relative to the baseline resonance frequency
        avg = np.mean(resonance_frequency[t_0p5:t_1p0])
        scale = avg / 2
        ys = dissipation * scale
        ys_fit = ys_fit_raw * scale
        offset = np.amin(ys_fit)
        ys -= offset
        ys_fit -= offset

        # Resonance frequency shift and smoothed fit
        ys_freq = avg - resonance_frequency
        ys_freq_fit = sg(ys_freq)

        # Difference factor and difference curve
        diff_factor = Constants.default_diff_factor
        if self.difference_factor_optimizer_checkbox.isChecked():
            self.diff_factor = self._optimize_curve(self.loaded_datapath)
        if hasattr(self, "diff_factor"):
            diff_factor = self.diff_factor

        ys_diff = ys_freq - diff_factor * ys

        # Invert when the drop was applied at the outlet (negative initial deltas)
        if np.mean(np.abs(ys_freq_fit)) < np.mean(np.abs(diff_factor * ys_fit)) and abs(
            ys_diff[t_1p0:].min()
        ) > 5 * abs(ys_diff[t_1p0:].max()):
            Log.w("Inverting DIFFERENCE curve due to negative initial fill deltas")
            ys_diff *= -1

        ys_diff_fit = sg(ys_diff)

        Log.d(f"Difference factor: {diff_factor:.3f}x")
        Log.d("Setting diff_factor on Advanced Settings menu")
        self.tbox_diff_factor.setText(f"{diff_factor:.3f}")

        # Noise-floor parameters for start/stop thresholding
        eh1 = float(abs(np.amax(ys_diff[t_0p5:t_1p0])))
        em2 = float(np.amax(ys_diff_fit))
        am2 = int(np.argmax(ys_diff_fit))
        eh2 = eh1 * 2  # start threshold: 2x baseline noise

        # Start candidate
        t0 = t_start
        above = np.where(ys_diff_fit[t_1p0 + 1 :] > 5 * eh2)[0]
        if above.size:
            t0 = t_1p0 + 1 + int(above[0])
        elif no_model_no_poi:
            Log.w("Failed to locate rough start point using noise floor approximation.")
            Log.w('Please confirm "Begin Point" during Step 1 point selection.')

        # Walk backward to the true fill start
        going_up = ys[t0] < 5
        while True:
            if not (0 <= t0 < n):
                if no_model_no_poi:
                    Log.w("Hit a limit (start)")
                t0 = 0
                break
            if ys[t0] < 5:
                t0 += 1
                if not going_up:
                    break
            else:
                t0 -= 1
                if going_up:
                    break

        # End candidate.
        t1 = am2
        below = np.where(ys_diff_fit[am2:] < em2 - eh2)[0]
        if below.size:
            t1 = am2 + int(below[0])
        elif no_model_no_poi:
            Log.w("Failed to locate rough end point using noise floor approximation.")
            Log.w('Please confirm "End Point" during Step 1 point selection.')

        # Walk backward to the true end
        while True:
            if t1 - 50 < 0:
                if no_model_no_poi:
                    Log.w("Hit a limit (end)")
                t1 = n - 1
                break
            if ys_diff_fit[t1 - 50] > ys_diff_fit[t1]:
                t1 -= 1
            else:
                break

        curves = {
            "xs": xs,
            "ys": ys,
            "ys_freq": ys_freq,
            "ys_diff": ys_diff,
            "ys_fit": ys_fit,
            "ys_freq_fit": ys_freq_fit,
            "ys_diff_fit": ys_diff_fit,
            "ys_diss_2ndd": ys_diss_2ndd,
            "smooth_factor": smooth_factor,
        }
        return curves, [t0, t1]

    def _recover_missing_curves(
        self,
        curves: dict,
        relative_time: np.ndarray | None,
        resonance_frequency: np.ndarray | None,
        dissipation: np.ndarray | None,
        savgol_filter,
    ) -> dict:
        """Reconstruct any signal arrays missing from curves after a partial failure.

        Called unconditionally from the `finally` block of `analyze_data` so
        that the UI can always fall back to manual POI selection even when signal
        processing threw partway through.  Each key is only written when absent,
        so pre-existing values are always preserved.

        NOTE: Reconstruction order matters: later entries depend on keys built earlier
        in this function (e.g. `ys_diff` needs `ys_freq` and `ys`).

        Args:
            curves: Partially or fully populated signal dict.  Modified in-place
                and returned.  Keys that are already present are never overwritten.
            relative_time: Raw timestamp array, or `None` when data loading
                failed before it could be read.
            resonance_frequency: Raw resonance-frequency array, or `None`.
                Together with `dissipation`, required for any reconstruction;
                if either is `None` the dict is returned unchanged.
            dissipation: Raw dissipation array, or `None`.
            savgol_filter: `scipy.signal.savgol_filter`

        Returns:
            dict: The same curves dict, with any previously absent required keys
            now populated with zero-smoothing fallback values.
        """

        required_keys: frozenset = frozenset(
            {
                "xs",
                "ys",
                "ys_fit",
                "ys_freq",
                "ys_freq_fit",
                "ys_diff",
                "ys_diff_fit",
                "ys_diss_2ndd",
                "smooth_factor",
            }
        )

        if not (required_keys - curves.keys()):
            return curves

        # Without raw sensor data no reconstruction is possible.
        if resonance_frequency is None or dissipation is None:
            return curves

        Log.w(
            "Correcting missing parameters for manual point selection (no smoothing)..."
        )

        # Use the first sample as the baseline resonance value.
        avg = float(resonance_frequency[0])

        if "xs" not in curves and relative_time is not None:
            curves["xs"] = relative_time

        # ys / ys_fit
        if "ys" not in curves or "ys_fit" not in curves:
            scaled = dissipation * (avg / 2)
            offset = float(np.amin(scaled))
            curves["ys"] = scaled - offset
            curves["ys_fit"] = scaled - offset  # independent array; same values

        if "ys_freq" not in curves:
            curves["ys_freq"] = avg - resonance_frequency

        if "ys_freq_fit" not in curves:
            curves["ys_freq_fit"] = curves["ys_freq"]

        if "ys_diff" not in curves:
            curves["ys_diff"] = (
                curves["ys_freq"] - Constants.default_diff_factor * curves["ys"]
            )
        if "ys_diff_fit" not in curves:
            curves["ys_diff_fit"] = curves["ys_diff"]
        if "ys_diss_2ndd" not in curves:
            try:
                ys_diss_diff = savgol_filter(curves["ys_fit"], 2, 1, 1)
                curves["ys_diss_2ndd"] = savgol_filter(ys_diss_diff, 2, 1, 1)
            except Exception:
                Log.e("Unable to calculate 2nd derivative of 'ys' data!")
                curves["ys_diss_2ndd"] = curves["ys_fit"]

        if "smooth_factor" not in curves:
            curves["smooth_factor"] = 3

        return curves

    def _log_traceback(self, debug: bool = False) -> None:
        """Logs the full traceback of the currently handled exception.

        Args:
            debug: If True, logs each line at the DEBUG level (Log.d).
                If False, logs at the ERROR level (Log.e).
        """
        log_func: Callable[[str], None] = Log.d if debug else Log.e
        exc_traceback: str = traceback.format_exc()
        for line in exc_traceback.strip().split("\n"):
            log_func(line)

    def _wait_for_progress_bar(self) -> None:
        """Spins the Qt event loop until the background scan completes or times out.

        This method prevents the UI from freezing during a background scan by
        manually processing pending events. It includes a safety timeout to
        prevent infinite loops. Once finished, it connects the progress bar's
        value change signal to the internal updater.
        """
        timeout_limit = 300
        iterations = 0

        Log.d("Waiting on progress bar to finish background scan...")

        while self.progress_value_scanning and iterations < timeout_limit:
            iterations += 1
            QtCore.QCoreApplication.processEvents()
            sleep(0.01)
        try:
            self.progressBar.valueChanged.disconnect(self._update_progress_value)
        except (TypeError, RuntimeError):
            pass
        self.progressBar.valueChanged.connect(self._update_progress_value)
        Log.d(
            f"Progress bar wait completed after {iterations} iterations. Proceeding..."
        )

    def _render_analysis_plots(
        self, curves: Dict[str, Any], poi_vals: List[int], start_stop: Tuple[int, int],
        render_inplace: bool
    ) -> None:
        """Coordinates the rendering of signal data and analysis markers.

        This top-level coordinator manages the visual pipeline by setting up
        graph axes, drawing the primary signal curves, and overlaying channel/POI markers.
        It delegates specific rendering tasks to specialized sub-helper methods.

        Args:
            curves: A dictionary containing signal data. Expected keys include:
                - 'xs': The shared x-axis (time) array.
                - Individual signal keys (e.g., 'df', 'dg') containing y-axis arrays.
            poi_vals: A list of indices representing the detected POI.
            start_stop: A tuple of (start_index, stop_index) defining the active
                analysis window.
        """
        self._setup_graph_axes(curves, render_inplace)
        self._plot_signal_curves(curves)
        self._add_poi_markers(curves["xs"], poi_vals, start_stop)

        if render_inplace and self.stateStep in [1, 2]:
            self.fit_1.setAlpha(0, False)
            self.fit_2.setAlpha(0, False)
            self.fit_3.setAlpha(0, False)

            px = self._current_visible_poi_index()
            if px < 0 or px >= len(self.poi_markers):
                return
            
            tt1 = self.poi_markers[px].value()
            xs = curves["xs"]
            tx1 = next(x for x, y in enumerate(xs) if y >= tt1)

            pos1 = np.column_stack((xs[tx1], curves["ys_freq"][tx1]))
            pos2 = np.column_stack((xs[tx1], curves["ys_diff"][tx1]))
            pos3 = np.column_stack((xs[tx1], curves["ys"][tx1]))
            
            self.star1.setData(pos=pos1)
            self.star2.setData(pos=pos2)
            self.star3.setData(pos=pos3)

    def _setup_graph_axes(self, curves: Dict[str, Any], render_inplace: bool) -> None:
        """Configures titles, labels, ranges, grids, and legends for all four axes.

        This method clears existing plots, initializes the progress UI, sets specific
        titles and colors for four distinct graph widgets, and establishes the
        coordinate ranges based on the provided curve data.

        Args:
            curves: A dictionary containing the data to be plotted.
                Expected keys include:
                - 'xs': The x-axis data (typically time).
                - 'ys': Primary y-axis data.
                - 'ys_freq': Frequency-related y-axis data.
                - 'ys_diff': Difference-related y-axis data.
        """
        ax, ax1, ax2, ax3 = (
            self.graphWidget,
            self.graphWidget1,
            self.graphWidget2,
            self.graphWidget3,
        )

        ax.clear()
        ax1.clear()
        ax2.clear()
        ax3.clear()

        if render_inplace and self.stateStep in [1, 2]:
            pass  # do nothing
        else:
            xs = curves["xs"]
            ys = curves["ys"]
            ys_freq = curves["ys_freq"]
            ys_diff = curves["ys_diff"]

            self._update_progress_value(1, "Step 1 of 6: Select Begin and End Points")
            self.setDotStepMarkers(1)

            ax.setTitle(None)
            ax.addLegend()
            ax1.setTitle("Resonance", color="green")
            ax2.setTitle("Difference", color="blue")
            ax3.setTitle("Dissipation", color="red")

            style = {"color": "b", "font-size": "12px"}
            ax.showAxis("left")
            ax.setLabel("left", "Frequency (Hz)", **style)
            ax.showAxis("bottom")
            ax.setLabel("bottom", "Time (secs)", **style)

            ax.showButtons()
            ax1.hideButtons()
            ax2.hideButtons()
            ax3.hideButtons()

            ax.showGrid(x=True, y=True)
            ax1.showGrid(x=True, y=True)
            ax2.showGrid(x=True, y=True)
            ax3.showGrid(x=True, y=True)

            ax.setXRange(0, xs[-1], padding=0.05)
            ax.setYRange(
                0, max(np.amax(ys_freq), np.amax(ys), np.amax(ys_diff)), padding=0.05
            )

            self.lowerGraphs.setVisible(False)

    def _plot_signal_curves(self, curves: Dict[str, np.ndarray]) -> None:
        """Adds fit lines, scatter dots, and star highlights to all graph widgets.

        This method populates the main graph and the three specialized sub-graphs
        (Resonance, Difference, Dissipation) with raw data points, fitted curves,
        and interactive star markers representing POI.

        Args:
            curves: A dictionary containing NumPy arrays for plotting.
                Required keys:
                - 'xs': Shared x-axis time values.
                - 'ys', 'ys_freq', 'ys_diff': Raw signal data.
                - 'ys_fit', 'ys_freq_fit', 'ys_diff_fit': Calculated fit line data.
        """
        ax, ax1, ax2, ax3 = (
            self.graphWidget,
            self.graphWidget1,
            self.graphWidget2,
            self.graphWidget3,
        )
        xs = curves["xs"]
        ys = curves["ys"]
        ys_freq = curves["ys_freq"]
        ys_diff = curves["ys_diff"]
        ys_fit = curves["ys_fit"]
        ys_freq_fit = curves["ys_freq_fit"]
        ys_diff_fit = curves["ys_diff_fit"]

        mask = np.arange(0, len(xs), 1)
        noPen = pg.mkPen(color=(255, 255, 255), width=0, style=QtCore.Qt.DotLine)

        # Main graph - fit lines
        self.fit1 = ax.plot(xs[mask], ys_freq_fit[mask], pen="green", name="Resonance")
        self.fit2 = ax.plot(xs[mask], ys_diff_fit[mask], pen="blue", name="Difference")
        self.fit3 = ax.plot(xs[mask], ys_fit[mask], pen="red", name="Dissipation")

        # Main graph - scatter dots (nearly transparent)
        self.scat1 = ax.plot(
            xs[mask],
            ys_freq[mask],
            pen=noPen,
            symbol="o",
            symbolSize=5,
            symbolBrush="green",
        )
        self.scat2 = ax.plot(
            xs[mask],
            ys_diff[mask],
            pen=noPen,
            symbol="o",
            symbolSize=5,
            symbolBrush="blue",
        )
        self.scat3 = ax.plot(
            xs[mask], ys[mask], pen=noPen, symbol="o", symbolSize=5, symbolBrush="red"
        )
        self.scat1.setAlpha(0.01, False)
        self.scat2.setAlpha(0.01, False)
        self.scat3.setAlpha(0.01, False)

        # Sub-graphs - fit lines
        self.fit_1 = ax1.plot(
            xs[mask], ys_freq_fit[mask], pen="green", name="Resonance"
        )
        self.fit_2 = ax2.plot(
            xs[mask], ys_diff_fit[mask], pen="blue", name="Difference"
        )
        self.fit_3 = ax3.plot(xs[mask], ys_fit[mask], pen="red", name="Dissipation")

        # Sub-graphs - scatter dots
        self.scat_1 = ax1.plot(
            xs[mask],
            ys_freq[mask],
            pen=noPen,
            symbol="o",
            symbolSize=5,
            symbolBrush="green",
        )
        self.scat_2 = ax2.plot(
            xs[mask],
            ys_diff[mask],
            pen=noPen,
            symbol="o",
            symbolSize=5,
            symbolBrush="blue",
        )
        self.scat_3 = ax3.plot(
            xs[mask], ys[mask], pen=noPen, symbol="o", symbolSize=5, symbolBrush="red"
        )

        # Star markers (current-POI highlights)
        pos1 = np.column_stack((xs[0], ys_freq[0]))
        pos2 = np.column_stack((xs[0], ys_diff[0]))
        pos3 = np.column_stack((xs[0], ys[0]))

        self.star1 = pg.ScatterPlotItem(pos=pos1, symbol="star", size=25, brush="black")
        self.star2 = pg.ScatterPlotItem(pos=pos2, symbol="star", size=25, brush="black")
        self.star3 = pg.ScatterPlotItem(pos=pos3, symbol="star", size=25, brush="black")
        ax1.addItem(self.star1)
        ax2.addItem(self.star2)
        ax3.addItem(self.star3)

        self.gstars1 = pg.ScatterPlotItem(
            pos=pos1, symbol="star", size=10, brush="gray"
        )
        self.gstars2 = pg.ScatterPlotItem(
            pos=pos2, symbol="star", size=10, brush="gray"
        )
        self.gstars3 = pg.ScatterPlotItem(
            pos=pos3, symbol="star", size=10, brush="gray"
        )
        ax1.addItem(self.gstars1)
        ax2.addItem(self.gstars2)
        ax3.addItem(self.gstars3)

    def _add_poi_markers(
        self, xs: np.ndarray, poi_vals: List[int], start_stop: List[int]
    ) -> None:
        """Places movable InfiniteLine POI markers on the main graph.

        This method initializes vertical markers (POI) on the
        graphWidget. If `poi_vals` is provided, it undergoes validation to ensure
        indices are within the bounds of the `xs` array. Validated `poi_vals`
        will take precedence over the `start_stop` values.

        Args:
            xs: The x-axis data array used to determine marker coordinate bounds.
            poi_vals: A list of integer indices representing predefined POIs.
                Indices that are out of bounds (except -1) are reset to -1 and logged.
            start_stop: A fallback list of integer indices used if `poi_vals`
                is not provided or to define the initial marker set.
        """
        ax = self.graphWidget

        if poi_vals:
            for i, pt in enumerate(poi_vals):
                if pt != -1 and not 0 <= pt < len(xs):
                    Log.w(f"Model point {pt} cannot be used. Skipping point {i + 1}.")
                    poi_vals[i] = -1
            start_stop = poi_vals

        self.poi_markers = []
        for idx, pt in enumerate(start_stop):
            marker = pg.InfiniteLine(
                pos=xs[pt],
                angle=90,
                pen="b",
                bounds=[xs[0], xs[-1]],
                movable=True,
            )
            marker.setPen(color="blue")
            marker.addMarker("<|>")
            if idx == 2:
                marker.setVisible(False)
            ax.addItem(marker)
            marker.sigPositionChangeFinished.connect(self.markerMoveFinished)
            self.poi_markers.append(marker)

    def _save_analysis_state(
        self,
        curves: Optional[Dict[str, Any]],
        relative_time: Union[np.ndarray, List[float]],
        resonance_frequency: Union[np.ndarray, List[float]],
        dissipation: Union[np.ndarray, List[float]],
    ) -> None:
        """Persists computed signal arrays and raw sensor data to instance attributes.

        This method acts as the primary data synchronization point, moving processed
        results from local function scope into the class instance attributes. This
        allows downstream analysis steps, exports, or UI updates to access the
        most recent calculation results.

        Args:
            curves: A dictionary containing processed signal arrays and metadata.
                If None or empty, the save operation is aborted.
                Expected keys include:
                - 'xs', 'ys', 'ys_freq', 'ys_diff': Raw/Processed signal data.
                - 'ys_fit', 'ys_freq_fit', 'ys_diff_fit': Fit results.
                - 'ys_diss_2ndd': Second derivative or dissipation data.
                - 'smooth_factor': The value used for signal smoothing.
            relative_time: Array of time values relative to the experiment start.
            resonance_frequency: Array of calculated resonance frequency values.
            dissipation: Array of calculated dissipation values.
        """
        if not curves:
            return  # Nothing to save i.e., a very early failure occurred

        self.xs = curves["xs"]
        self.ys = curves["ys"]
        self.ys_freq = curves["ys_freq"]
        self.ys_diff = curves["ys_diff"]
        self.ys_fit = curves["ys_fit"]
        self.ys_freq_fit = curves["ys_freq_fit"]
        self.ys_diff_fit = curves["ys_diff_fit"]
        self.ys_diss_2ndd = curves["ys_diss_2ndd"]
        self.smooth_factor = curves["smooth_factor"]
        self.data_time = relative_time
        self.data_freq = resonance_frequency
        self.data_diss = dissipation

    def _advance_analysis_step(self, poi_vals: List[int]) -> None:
        """Determines the next UI state based on model results and POI completeness.

        This method acts as a workflow controller. It evaluates whether the
        automated model successfully identified all six POIs.
        If successful, it advances the application to the summary step
        (Step 6); otherwise, it prompts the user for manual intervention.

        Args:
            poi_vals: A list of indices representing the POI
                identified by the model or loaded from a previous session.
                A complete set must contain exactly six points to trigger
                automated advancement.
        """
        if self.model_run_this_load and self.stateStep != 6:
            # Model produced a guess and there is no prior analysis to show
            if len(poi_vals) == 6:
                Log.i("Model successfully calculated POIs for this dataset.")
                Log.d(f"Model Result = {self.model_engine}: {self.model_result}")
                self.stateStep = 6
                self._log_model_confidences()
                self.detect_change()
            else:
                Log.e("Please manually select POIs to Analyze this dataset.")
        else:
            # Model was not run this load
            if self.stateStep == 6:
                Log.i("Loaded POIs from a prior run of Analyze tool.")
            else:
                Log.e("Please manually select POIs to Analyze this dataset.")

        if self.stateStep == 6:
            Log.d("Skipping to summary step")
            self.getPoints()  # show summary when all six points are already known

        if self.show_analysis_immediately:
            Log.d("Showing analysis immediately")
            self.getPoints()  # confirm and run full analysis for prior-result view

    # def _position_floating_widget(self):
    #     pos_X = 20 + self.parent.mode_window.pos().x() + self.parent.mode_window.ui0.modemenu.width() + \
    #         (self.width() - self.QModel_widget.width()) // 2
    #     pos_Y = self.parent.mode_window.pos().y() + 250
    #     self.QModel_widget.move(pos_X, pos_Y)

    def _log_model_confidences(self):
        def get_logger_for_confidence(confidence):
            logger = Log.e  # less than 33%
            if confidence > 66:
                logger = Log.i  # greater than 66%
            elif confidence > 33:
                logger = Log.w  # from 33% to 66%
            return logger

        try:
            point_names = ["start", "end_fill", "post", "ch1", "ch2", "ch3"]
            for i, (candidates, confidences) in enumerate(self.model_candidates):
                if i == 2:
                    # do not print confidence of "post" point, it doesn't matter
                    continue
                point_name = point_names[i]
                # issue: QModel is returning a single `float` instead of a `list`
                if type(confidences) is float:
                    confidences = [confidences]
                confidence = 100 * confidences[0] if len(confidences) > 0 else 0
                num_spaces = len(point_names[1]) - len(point_name) + 1
                get_logger_for_confidence(confidence)(
                    tag=f"[{self.model_engine}]",
                    msg=f"Confidence @ {point_name}:{' '*num_spaces}{confidence:2.0f}%",
                )
        except:
            Log.e("Error logging confidences from QModel response.")

    def resizeEvent(self, event):
        # # Position relative to main window
        # if self.QModel_widget.isVisible():
        #     QtCore.QTimer.singleShot(100, self._position_floating_widget)
        # if self.AI_SelectTool_Frame.isVisible():
        #     self.AI_SelectTool_Frame.setVisible(
        #         False
        #     )  # require re-click to show popup tool incorrect position
        pass

    def _optimize_curve(self, data_path: str) -> float:
        """
        Optimizes the difference factor for a given data file.

        This method reads a data file securely, processes its header, and runs a
        curve optimization algorithm to determine the optimal difference factor
        and its associated score. If an optimal factor is found, it is returned.
        Otherwise, the default difference factor is used.

        Args:
            data_path (str): Path to the data file to be optimized.

        Returns:
            float: The optimal difference factor if found; otherwise, the default
            difference factor (`Constants.default_diff_factor`).

        Raises:
            Any exception during the secure file operation or optimization process
            will propagate and should be handled by the caller.

        Example:
            optimal_factor = self._optimize_curve("path/to/data/file")
        """
        try:
            optimal_factor = None
            with secure_open(data_path, "r", "capture") as f:
                file_header = BytesIO(f.read())
                optimizer = DifferenceFactorOptimizer(data_path, file_header)
                optimal_factor, lb, rb = optimizer.optimize()
                Log.i(
                    TAG,
                    f"Using difference factor {optimal_factor} optimized between {lb}s and {rb}s.",
                )

            if optimal_factor is not None:
                Log.d(TAG, f"Reporting difference factor of {optimal_factor}.")
                return optimal_factor
            else:
                Log.d(
                    TAG,
                    f"No optimal difference factor found, reporting default of {Constants.default_diff_factor}.",
                )
                return Constants.default_diff_factor
        except Exception as e:
            Log.e(
                TAG,
                f"Difference factor optimizer failed due to error. Using default factor.",
            )
            Log.e(TAG, f"Error Details: {str(e)}")
            return Constants.default_diff_factor

    def _correct_drop_effect(
        self,
        file_path: str,
        poi_vals: list,
        context: str = "process",
        operation: str = "unspecified",
    ) -> tuple:
        """
        Corrects the dissipation and resonance drop effect in the provided file.

        This method reads the contents of the file specified by `file_path`,
        applies a drop effect correction algorithm using the specified
        difference factor, and returns the corrected data if successful.

        Args:
            file_path (str): Path to the file containing the data to be corrected.
            poi_vals (list): List of points-of-interest passed from QModel or user-input.
            context (str): Indicate the context of the call. Values: 'process', 'worker'.
            operation (str): Analysis stage that requested the correction (for debug).

        Returns:
            tuple or None: The corrected data if the correction is successful;
            otherwise, returns None and logs that the original data will be used.

        Logs:
            - Debug: Indicates the start of the drop effect cancellation process with the difference factor.
            - Info: Indicates the drop effect result when successful.
            - Warning: Indicates the drop effect result when not result was returned.
            - Error: Indicates the drop effect result when an unhandled error occurred.

        Raises:
            IOError: If there is an issue opening or reading the file.
            Exception: For any unexpected errors during the correction process.
        """
        try:
            with secure_open(file_path, "r", "capture") as f:
                file_buffer = BytesIO(f.read())
                if hasattr(self, "diff_factor"):
                    diff_factor = self.diff_factor
                else:
                    diff_factor = 2.0

                Log.d(
                    TAG,
                    f"Performing drop effect cancelation with difference factor {diff_factor}.",
                )

                try:
                    drop_effect_correction_version = int(self.drop_effect_cancelation_combobox.currentText())
                except:
                    Log.e("Failed to parse drop effect correction version from Advanced Settings; using V3")
                    drop_effect_correction_version = 3
                if drop_effect_correction_version == 1:
                    dec = DropEffectCorrectionV1(
                        file_path=file_path,
                        file_buffer=file_buffer,
                        initial_diff_factor=diff_factor,
                        bounds=poi_vals,
                    )
                elif drop_effect_correction_version == 2:
                    dec = DropEffectCorrectionV2(
                        file_path=file_path,
                        file_buffer=file_buffer,
                        initial_diff_factor=diff_factor,
                        bounds=poi_vals,
                    )
                else:  # if drop_effect_correction_version == 3:
                    dec = DropEffectCorrectionV3(
                        file_path=file_path,
                        file_buffer=file_buffer,
                        initial_diff_factor=diff_factor,
                        bounds=poi_vals,
                    )
                region_bounds = (
                    dec._left_bound["index"],
                    dec._right_bound["index"],
                )
                Log.d(
                    TAG,
                    f"Drop effect correction dispatch: operation={operation}, "
                    f"class={type(dec).__name__}, "
                    f"version=V{drop_effect_correction_version}, "
                    f"poi_bounds={poi_vals}, region_bounds={region_bounds}, "
                    f"difference_factor={diff_factor}, file={file_path}",
                )
                Log.d(TAG, f"Loaded DropEffectCorrectionV{drop_effect_correction_version}")
                corrected_data = dec.correct_drop_effects(
                    save_corrections=True if context == "worker" else False
                )

            if corrected_data is not None:
                Log.i(TAG, f"Drop effect cancelation successful.")
                return corrected_data
            else:
                Log.w(TAG, f"Drop effect cancelation failed. Using original data.")
                return [None, None]
        except Exception as e:
            Log.e(
                TAG,
                f"Drop effect cancelation failed due to error. Using original data.",
            )
            Log.e(TAG, f"Error Details: {str(e)}")
            return [None, None]


class AnalyzerWorker(QtCore.QObject):
    finished = QtCore.pyqtSignal()
    progress = QtCore.pyqtSignal(int, str)

    # Keep these up-to-date for progress bar accuracy
    FIRST_LOOP = True
    LOOP_BLOCK_COUNT = 2
    LOOP_BLOCK_START = 9185
    LOOP_BLOCK_STOP = 10292

    def __init__(self, parent, data_path, xml_path, poi_vals, diff_factor):
        super().__init__()
        self.parent = parent
        self._exitSuccess = False

        # set global expectations
        self.loaded_datapath = data_path
        self.xml_path = xml_path
        self.poi_vals = poi_vals
        if diff_factor != None:
            self.diff_factor = diff_factor
        # else: self.diff_factor not set

        self._running = False
        self.progress.connect(self._started)
        self.progress.connect(QtCore.QCoreApplication.processEvents)
        self.finished.connect(self._stopped)

    def _started(self, val, status):
        self._running = True

    def _stopped(self):
        self._running = False

    def is_running(self):
        return self._running

    def exitCode(self):
        return self._exitSuccess

    def run(self):
        try:
            # self.progress.emit(0, "Analyzing...")
            status_label = "Analyzing..."
            self.update(status_label)

            # lazy load required modules
            import matplotlib.backends.backend_pdf
            import matplotlib.pyplot as plt
            from matplotlib.backends.backend_qt5agg import (
                FigureCanvasQTAgg,
            )
            from matplotlib.backends.backend_qt5agg import (
                NavigationToolbar2QT as NavigationToolbar,
            )
            from scipy.optimize import curve_fit
            from scipy.signal import argrelextrema, savgol_filter

            matplotlib.use("Qt5Agg")

            # data, rows, cols = [
            #     {
            #         "A": ["", "", "", ""],
            #         "B": ["", "", "", ""],
            #         "C": ["", "", "", ""],
            #         "D": ["", "", "", ""],
            #     },
            #     4,
            #     4,
            # ]
            # results_table = TableView(data, rows, cols)
            # results_figure = pg.PlotWidget()
            # results_figure.setBackground("w")
            # plot_text = pg.TextItem("", (51, 51, 51), anchor=(0.5, 0.5))
            # plot_text.setHtml("<span style='font-size: 10pt'>Analyze in-progress...</span>")
            # plot_text.setPos(0.5, 0.5)
            # results_figure.addItem(plot_text, ignoreBounds=True)
            # self.parent.results_split.replaceWidget(0, results_table)
            # self.parent.results_split.replaceWidget(1, results_figure)
            # self.parent.results_split.setEnabled(False)

            # self.progress.emit(50, "Analyzing...")

            confirm_envelopeSize = False
            confirm_startIndex = False
            confirm_stopIndex = False
            confirm_postIndex = False
            confirm_blipIndices = False

            poi_vals = self.poi_vals
            # poi_vals = np.insert(poi_vals, 2, poi_vals[1]+2)

            data_path = self.loaded_datapath
            data_title = os.path.splitext(os.path.basename(data_path))[0]
            Log.i("Starting Analysis process of file: {}".format(data_path))

            self.update(status_label)

            batch_input_type = "none"
            batch = "N/A"
            xml_path = (
                data_path[0:-4] + ".xml" if self.xml_path == None else self.xml_path
            )
            xml_params = {}
            if os.path.exists(xml_path):
                doc = minidom.parse(xml_path)
                params = doc.getElementsByTagName("params")[-1]  # most recent element

                for p in params.childNodes:
                    if p.nodeType == p.TEXT_NODE:
                        continue  # only process elements

                    name = p.getAttribute("name")
                    value = p.getAttribute("value")

                    # Normalize file encoding so it can be logged as UTF-8
                    xml_params[name] = value.encode(
                        encoding="ascii", errors="xmlcharrefreplace"
                    ).decode(encoding="utf-8", errors="ignore")

                    if name == "batch_number" and p.hasAttribute("input"):
                        batch_input_type = p.getAttribute("input")

                    # if name == "bioformulation":
                    # if name == "protein":
                    # if name == "surfactant":
                    # if name == "concentration":
                    # if name == "surface_tension":
                    # if name == "contact_angle":
                    # if name == "density":

                    # if name == "protein_type":
                    # if name == "protein_concentration":
                    # if name == "buffer_type":
                    # if name == "buffer_concentration":
                    # if name == "surfactant_type":
                    # if name == "surfactant_concentration":
                    # if name == "stabilizer_type":
                    # if name == "stabilizer_concentration":

                batch = str(
                    xml_params.get("batch_number", "N/A")
                )  # used later on to pull batch params during analysis

                # START BATCH PARAMS INSERT #
                batch_params_old = {}
                batch_params_xml = doc.getElementsByTagName("batch_params")
                if len(batch_params_xml) > 0:
                    # most recent element
                    batch_params_xml = batch_params_xml[-1]
                    for p in batch_params_xml.childNodes:
                        if p.nodeType == p.TEXT_NODE:
                            continue  # only process elements

                        name = p.getAttribute("name")
                        value = p.getAttribute("value")
                        batch_params_old[name] = value
                else:
                    batch_params_xml = None

                batch_found = Constants.get_batch_param(batch)
                batch_params_all = Constants.get_batch_param(
                    batch, "ALL"
                )  # dictionary of {param_names:param_vals}
                batch_params_now = {}
                batch_params_now["BATCH"] = batch
                batch_params_now.update(
                    batch_params_all
                )  # update dict so that "BATCH" comes first, followed by other params

                # Look for changes
                changes = True
                if batch_params_xml != None:
                    changes = False
                    for key, val in batch_params_old.items():
                        if key in batch_params_now.keys():
                            if batch_params_now[key] != val:
                                changes = True
                                break
                        else:
                            changes = True
                            break
                    if not changes:
                        for key, val in batch_params_now.items():
                            if key in batch_params_old.keys():
                                if batch_params_old[key] != val:
                                    changes = True
                                    break
                            else:
                                changes = True
                                break

                # Add changed <batch_params> to XML
                if changes:
                    xml = doc.documentElement

                    # create new batch_params element
                    recorded_at = dt.datetime.now().isoformat()
                    batch_params = doc.createElement("batch_params")
                    batch_params.setAttribute("recorded", recorded_at)
                    xml.appendChild(batch_params)

                    # param = doc.createElement('batch_param')
                    # param.setAttribute('name', str("BATCH"))
                    # param.setAttribute('value', str(batch))
                    # batch_params.appendChild(param)

                    for k, v in batch_params_now.items():
                        param = doc.createElement("batch_param")
                        param.setAttribute("name", str(k))
                        param.setAttribute("value", str(v))
                        if k.upper() == "BATCH":
                            param.setAttribute("found", str(batch_found))
                        batch_params.appendChild(param)

                    hash = hashlib.sha256()
                    for p in batch_params.childNodes:
                        for name, value in p.attributes.items():
                            hash.update(name.encode())
                            hash.update(value.encode())
                    signature = hash.hexdigest()
                    batch_params.setAttribute("signature", signature)

                    try:
                        with open(self.xml_path, "w", encoding="utf-8") as f:
                            xml_str = doc.toxml(encoding="ascii").decode(
                                encoding="utf-8", errors="ignore"
                            )
                            f.write(xml_str)
                            Log.d(f"Added <batch_params> to XML file: {self.xml_path}")
                    except OSError as ose:  # FileNotFoundError
                        Log.e(f"Filesystem error writing XML: {self.xml_path}")
                        Log.e("Error Details:", ose.strerror)
                    except UnicodeError as ue:  # UnicodeEncodeError, UnicodeDecodeError
                        Log.e(f"Unicode error writing XML: {self.xml_path}")
                        Log.e("Error Details:", ue.reason)
                # END BATCH PARAMS INSERT #

            self.update(status_label)

            Log.d(f"xml_path = {xml_path}")
            Log.d(f"xml_found = {os.path.exists(xml_path)}")
            Log.d(xml_params)

            BIOFORMULATION = xml_params.get("bioformulation", "False") == "True"
            ST = float(xml_params.get("surface_tension", 72.0))
            CA = float(xml_params.get("contact_angle", 55.0))
            DENSITY = float(xml_params.get("density", 1.2))

            # only do this if "contact_angle" is auto-calculated (NOT if 'manual')
            if (
                batch_input_type == "auto" or True
            ):  # Per Zehra 2023-10-09, do this ALWAYS
                CA += float(Constants.get_batch_param(batch, "CA_offset"))

            self.update(status_label)

            if True:
                with secure_open(data_path, "r", "capture") as f:
                    csv_headers = next(f)

                    if isinstance(csv_headers, bytes):
                        csv_headers = csv_headers.decode()

                    if "Ambient" in csv_headers:
                        csv_cols = (2, 4, 6, 7)
                    else:
                        csv_cols = (2, 3, 5, 6)

                    data = loadtxt(
                        f.readlines(), delimiter=",", skiprows=0, usecols=csv_cols
                    )

            self.update(status_label)

            relative_time = data[:, 0]
            temperature = data[:, 1]
            resonance_frequency = data[:, 2]
            dissipation = data[:, 3]

            self.update(status_label)

            # check for and remove time jumps that would break analysis
            t_last = 0
            rows_to_toss = []
            for x, t in enumerate(relative_time):
                if t < t_last:
                    rows_to_toss.append(x - 1)
                t_last = t
            if len(rows_to_toss) > 0:
                Log.w(
                    f"Warning: time jump(s) observed at the following indices: {rows_to_toss}"
                )
                relative_time = np.delete(relative_time, rows_to_toss)
                temperature = np.delete(temperature, rows_to_toss)
                resonance_frequency = np.delete(resonance_frequency, rows_to_toss)
                dissipation = np.delete(dissipation, rows_to_toss)
                Log.w(
                    "Time jumps removed from dataset for analysis purposes (original file unchanged)"
                )

            self.update(status_label)

            poi_path = os.path.join(
                os.path.split(data_path)[0], f"{data_title}_poi.csv"
            )
            cal_path = os.path.join(
                os.path.split(data_path)[0], f"{data_title}_cal.csv"
            )

            # NOTE: Temp CA offset removed from support as of 2025-03-17
            # # calculate and apply temperature adjusted contact angle offset
            # real_temps = [x for x in temperature if ~np.isnan(x)]
            # avg_run_temp = round(np.average(real_temps),
            #                      1) if len(real_temps) else 25.0
            # CA_temp_factor = round(
            #     (avg_run_temp - 25.0) * Constants.temp_adjusted_CA_factor, 1
            # )
            # Log.d(f"Applying temperature adjusted CA offset:")
            # Log.d(
            #     f"Temp CA offset = ({avg_run_temp}-25.0)*{Constants.temp_adjusted_CA_factor} = {CA_temp_factor}"
            # )
            # Log.d(
            #     f"Changing CA from {CA} to {CA + CA_temp_factor} with temperature offset {CA_temp_factor}"
            # )
            # CA += CA_temp_factor

            START_IDX = 0  # start-of-fill
            FILL_IDX = 1  # end-of-fill
            # NORMAL_PTS: 2-5 # 20%, 40%, 60%, 80%
            BLIP1_IDX = 6  # ch 1 fill
            # MIDP2_IDX = 6   # not used
            BLIP2_IDX = 7  # ch 2 fill
            # MIDP3_IDX = 8   # not used
            BLIP3_IDX = 8  # ch 3 fill

            # NOTE: start, eof, mid1, blip1, mid2, blip2, mid3, blip3
            # Support flexible array formatting in batch params lookup file:
            # [1.15, 1.61, 2.17, 2.67, 3.23, 5.00, 10.90, 16.2]  -or-
            # [1.15,1.61,2.17,2.67,3.23,5.00,10.90,16.2] -or-
            # [1.15 1.61 2.17 2.67 3.23 5.00 10.90 16.2]
            distances = str(Constants.get_batch_param(batch, "distances"))
            distances = (
                distances.replace("[", "")
                .replace("]", "")
                .replace(",", " ")
                .replace("  ", " ")
            )  # remove array chars: '[],'
            distances = np.fromstring(
                distances, sep=" "
            ).tolist()  # convert string to numpy array and then to a list
            self.start_distances = distances.copy()
            normal_pts = [0.2, 0.4, 0.6, 0.8]

            self.update(status_label)

            # Computes initial difference cancelations for difference, resonance frequency
            # and dissipation and applies them to the UI curves.
            canceled_diss, canceled_rf = None, None
            if self.parent.drop_effect_cancelation_checkbox.isChecked():
                canceled_diss, canceled_rf = self.parent._correct_drop_effect(
                    self.loaded_datapath,
                    poi_vals,
                    "worker",
                    operation="analysis-worker",
                )
                if canceled_diss is not None:
                    dissipation = canceled_diss
                if canceled_rf is not None:
                    resonance_frequency = canceled_rf

            # raw data
            xs = relative_time
            ys = dissipation
            na_val = len(xs) - 1

            self.update(status_label)

            # use rough smoothing based on total runtime to figure start/stop
            total_runtime = xs[-1]
            smooth_factor = total_runtime * Constants.smooth_factor_ratio
            smooth_factor = int(smooth_factor) + (int(smooth_factor + 1) % 2)
            if smooth_factor < 3:
                smooth_factor = 3
            if smooth_factor > 69:
                smooth_factor = 69
            Log.i(TAG, f"Total run time: {total_runtime} secs")
            # the nearest odd number of seconds (runtime)
            Log.d(TAG, f"Smoothing: {smooth_factor}")
            Log.d(TAG, f"Applying smooth factor for first 90s ONLY.")

            t_first_90_split = (
                len(xs)
                if total_runtime <= 90
                else next(x for x, t in enumerate(xs) if t > 90)
            )
            extend_data = True if total_runtime > 90 else False
            # downsample factor for extended data > 90s
            extend_smf = int(smooth_factor / 20)
            extend_smf += int(extend_smf + 1) % 2  # force to odd number

            if extend_data and len(xs) < t_first_90_split + 2 * extend_smf:
                Log.w(
                    "Not enough points after 90s to downsample effectively when analyzing. Not downsampling this dataset!"
                )
                t_first_90_split = len(xs)
                extend_data = False

            ys_fit = savgol_filter(ys[:t_first_90_split], smooth_factor, 1)
            if extend_data:
                ys_fit_ext = savgol_filter(
                    ys[t_first_90_split:],
                    min(len(ys[t_first_90_split:]), extend_smf),
                    1,
                )
                ys_fit = np.concatenate((ys_fit, ys_fit_ext))

            ys_diss_diff = savgol_filter(ys_fit[:t_first_90_split], smooth_factor, 1, 1)
            if extend_data:
                ys_diss_diff_ext = savgol_filter(
                    ys_fit[t_first_90_split:],
                    min(len(ys_fit[t_first_90_split:]), extend_smf),
                    1,
                    1,
                )
                ys_diss_diff = np.concatenate((ys_diss_diff, ys_diss_diff_ext))

            ys_diss_2ndd = savgol_filter(
                ys_diss_diff[:t_first_90_split], smooth_factor, 1, 1
            )
            if extend_data:
                ys_diss_2ndd_ext = savgol_filter(
                    ys_diss_diff[t_first_90_split:],
                    min(len(ys_diss_diff[t_first_90_split:]), extend_smf),
                    1,
                    1,
                )
                ys_diss_2ndd = np.concatenate((ys_diss_2ndd, ys_diss_2ndd_ext))

            ys_diss_diff_avg = np.average(
                ys_diss_diff
            )  # AJR TODO 4/14: pick up here, this line is too high for the 109cp run
            ys_diss_diff_offset = ys_diss_diff - ys_diss_diff_avg
            zeros3 = np.where(np.diff(np.sign(ys_diss_diff_offset)))[0]
            while len(zeros3) < 2:
                zeros3 = np.append(zeros3, 100)
            ys_diss_diff_avg = np.average(ys_diss_diff[zeros3[1] :])

            self.update(status_label)

            minima_idx = argrelextrema(ys_diss_2ndd, np.less)[0]
            minima_val = ys_diss_2ndd[minima_idx]
            minima_dict = {minima_idx[i]: minima_val[i] for i in range(len(minima_idx))}
            minima_sort = sorted(minima_dict.items(), key=lambda kv: (kv[0]))

            maxima_idx = argrelextrema(ys_diss_2ndd, np.greater)[0]
            maxima_val = ys_diss_2ndd[maxima_idx]
            maxima_dict = {maxima_idx[i]: maxima_val[i] for i in range(len(maxima_idx))}
            maxima_sort = sorted(maxima_dict.items(), key=lambda kv: (kv[1], kv[0]))

            self.update(status_label)

            start_stop = sorted(maxima_sort[-2:])
            start_stop = [start_stop[0][0], start_stop[1][0]]
            t_start = np.amin(start_stop)
            t_stop = np.amax(start_stop) + (3 * smooth_factor)
            if t_stop < len(xs) / 2 or t_stop >= len(xs):
                Log.d(
                    f"Warning: t_stop was {t_stop} out of {len(xs)} but that was deemed too big/small! (This can usually be ignored.)"
                )
                t_stop = len(xs) - 1
            if t_stop - t_start < len(xs) / 3 or t_start > len(xs) / 2:
                Log.d(
                    f"Warning: t_start was {t_start} out of {len(xs)} but that was deemed too big/small! (This can usually be ignored.)"
                )
                t_start = 100

            if total_runtime < 3:
                Log.e(
                    "ERROR: Data run must be at least 3 seconds in total runtime to analyze."
                )
                return

            self.update(status_label)

            # get indices for 0.5 seconds to start of run
            t_0p5 = (
                0
                if xs[t_start] < 0.5
                else next((x for x, t in enumerate(xs) if t > 0.5), 0)
            )
            t_1p0 = (
                t_start
                if xs[t_start] < 2.0
                else next((x for x, t in enumerate(xs) if t > 2.0), 1)
            )
            if t_0p5 == t_1p0:
                t_1p0 = next(
                    (x for x, t in enumerate(xs) if t > xs[t_1p0] + 1.5), t_1p0 + 1
                )

            # new maths for resonance and dissipation (scaled)
            avg = np.average(resonance_frequency[t_0p5:t_1p0])
            ys = ys * avg / 2

            ys_fit = ys_fit * avg / 2
            ys = ys - np.amin(ys_fit)
            ys_fit = ys_fit - np.amin(ys_fit)
            ys_freq = avg - resonance_frequency

            ys_freq_fit = savgol_filter(ys_freq[:t_first_90_split], smooth_factor, 1)
            if extend_data:
                ys_freq_fit_ext = savgol_filter(
                    ys_freq[t_first_90_split:],
                    min(len(ys_freq[t_first_90_split:]), extend_smf),
                    1,
                )
                ys_freq_fit = np.concatenate((ys_freq_fit, ys_freq_fit_ext))

            self.update(status_label)

            # # APPLY DROP EFFECT VECTORS
            # drop_offsets = np.zeros(ys.shape)
            # try:
            #     if self.parent.correct_drop_effect.isChecked():
            #         # baseline = np.average(ys[t_0p5:t_1p0])
            #         # base_std = np.std(ys[t_0p5:t_1p0])
            #         # next(x - 1 for x,y in enumerate(ys) if y > baseline + 4*base_std and x > t_1p0)
            #         drop_start = poi_vals[0]
            #         # next(ys[x + 2] for x,y in enumerate(ys) if y > Constants.drop_effect_cutoff_freq / 2 and x > t_1p0)
            #         drop_diss = ys[drop_start]
            #         if drop_diss > Constants.drop_effect_cutoff_freq:
            #             self.diff_factor = Constants.drop_effect_multiplier_high
            #         else:
            #             self.diff_factor = Constants.drop_effect_multiplier_low
            #         with open("QATCH/resources/lookup_drop_effect.csv", "r") as f:
            #             data = np.loadtxt(
            #                 f.readlines(), delimiter=",", skiprows=1)
            #             col = (
            #                 1
            #                 if self.diff_factor == Constants.drop_effect_multiplier_low
            #                 else 2
            #             )
            #             RR_offset = data[:, col]
            #             if drop_start + len(RR_offset) > len(drop_offsets):
            #                 # RR vector is longer than the actual run data, truncate it
            #                 drop_offsets[drop_start:] = RR_offset[
            #                     : len(drop_offsets) - drop_start
            #                 ]
            #             else:
            #                 # RR vector is shorter and needs to be padded with the final value
            #                 drop_offsets[drop_start: drop_start + len(RR_offset)] = (
            #                     RR_offset
            #                 )
            #                 drop_offsets[drop_start +
            #                              len(RR_offset):] = RR_offset[-1]
            #         Log.d(
            #             f"Applying vectors starting at time 't = {xs[drop_start]:1.3f}s'"
            #         )
            #         Log.d(
            #             f"Drop effect 'cutoff' dissipation frequency is {drop_diss:1.1f}Hz"
            #         )
            #         Log.d(
            #             f"Using {'low' if col == 1 else 'high'} viscosity drop effect 'diff_factor' and vector"
            #         )
            # except Exception as e:
            #     Log.e("ERROR:", e)

            # Automatically compute optimal difference factor
            if self.parent.difference_factor_optimizer_checkbox.isChecked():
                self.diff_factor = self.parent._optimize_curve(self.loaded_datapath)

            baseline = np.average(dissipation[t_0p5:t_1p0])
            diff_factor = (
                Constants.default_diff_factor
            )  # 1.0 if baseline < 50e-6 else 1.5
            if hasattr(self, "diff_factor"):
                diff_factor = self.diff_factor
            ys_diff = ys_freq - (diff_factor * ys)

            # Invert difference curve if drop applied to outlet
            if np.average(np.abs(ys_freq_fit)) < np.average(
                np.abs(diff_factor * ys_fit)
            ) and abs(ys_diff[t_1p0:].min()) > 5 * abs(ys_diff[t_1p0:].max()):
                Log.w("Inverting DIFFERENCE curve due to negative initial fill deltas")
                ys_diff *= -1

            ys_diff_fit = savgol_filter(ys_diff[:t_first_90_split], smooth_factor, 1)
            if extend_data:
                ys_diff_fit_ext = savgol_filter(
                    ys_diff[t_first_90_split:],
                    min(len(ys_diff[t_first_90_split:]), extend_smf),
                    1,
                )
                ys_diff_fit = np.concatenate((ys_diff_fit, ys_diff_fit_ext))
            Log.d(f"Difference factor: {diff_factor:1.3f}x")

            self.update(status_label)

            smf = max(3, int(smooth_factor / 10))
            if smf % 2 == 0:
                smf += 1  # force odd number
            ys_diff_fine = savgol_filter(ys_diff, smf, 1)
            ys_diff_diff = savgol_filter(
                ys_diff, smf, 1, 1
            )  # difference derivatives, not dissipation
            ys_diff_2ndd = savgol_filter(ys_diff_diff, smf, 1, 1)

            self.update(status_label)

            # plt.ion()
            fig = plt.figure(figsize=(12, 6))
            ax = fig.add_subplot(2, 3, (1, 3))
            ax2 = fig.add_subplot(234)
            ax3 = fig.add_subplot(235)
            ax4 = fig.add_subplot(236)
            ax.set_title(f"Confirm: {data_title}")

            self.update(status_label)

            mask = np.arange(0, len(xs), 1)

            ax.legend(["Resonance", "Difference", "Dissipation"])

            d_avg = np.average(ys_diff[t_0p5:t_1p0])
            d_max = np.amax(ys_diff[t_0p5:t_1p0])
            d_min = np.amin(ys_diff[t_0p5:t_1p0])
            envelope_size = int(d_max - d_min)

            start_stop.clear()

            self.update(status_label)

            if len(poi_vals) > 0:
                t0 = poi_vals[0]
            t0_was = t0
            cw = max(10, int(smooth_factor / 10))  # context width
            while confirm_startIndex:
                ax2.cla()  # clear axis state without closing it
                ax3.cla()
                ax4.cla()
                ax2.plot(
                    xs[t0 - cw : t0 + cw],
                    ys_freq[t0 - cw : t0 + cw],
                    "g.",
                    label="freq",
                )
                ax2.scatter(xs[t0], ys_freq[t0], marker="*", s=75, c="black", zorder=10)
                ax3.plot(
                    xs[t0 - cw : t0 + cw],
                    ys_diff[t0 - cw : t0 + cw],
                    "b.",
                    label="diff",
                )
                ax3.scatter(xs[t0], ys_diff[t0], marker="*", s=75, c="black", zorder=10)
                ax4.plot(
                    xs[t0 - cw : t0 + cw], ys[t0 - cw : t0 + cw], "r.", label="diss"
                )
                ax4.scatter(xs[t0], ys[t0], marker="*", s=75, c="black", zorder=10)
                t0, done = QtWidgets.QInputDialog.getDouble(
                    None, "Input Dialog", "Confirm precise start index:", value=t0
                )
                if t0.is_integer() and int(t0) in [-1] + list(
                    range(t0_was - cw, t0_was + cw)
                ):
                    t0 = int(t0)
                else:
                    try:
                        t0 = next(x for x, t in enumerate(xs) if t > t0)
                    except StopIteration:
                        Log.d("Re-interpreting user input as an index, not a timestamp")
                        t0 = int(t0)
                if not done:
                    return
                ax2.cla()  # clear axis state without closing it
                ax3.cla()
                ax4.cla()
                if t0_was == t0:
                    break
                t0_was = t0
            start_stop.append(t0)

            self.update(status_label)

            if len(poi_vals) > 1:
                t1 = poi_vals[1]
            t1_was = t1
            cw = max(10, int(smooth_factor / 2))  # context width
            while confirm_stopIndex:
                ax2.cla()  # clear axis state without closing it
                ax3.cla()
                ax4.cla()
                ax2.plot(
                    xs[t1 - cw : t1 + cw],
                    ys_freq[t1 - cw : t1 + cw],
                    "g.",
                    label="freq",
                )
                ax2.scatter(xs[t1], ys_freq[t1], marker="*", s=75, c="black", zorder=10)
                ax3.plot(
                    xs[t1 - cw : t1 + cw],
                    ys_diff[t1 - cw : t1 + cw],
                    "b.",
                    label="diff",
                )
                ax3.scatter(xs[t1], ys_diff[t1], marker="*", s=75, c="black", zorder=10)
                ax4.plot(
                    xs[t1 - cw : t1 + cw], ys[t1 - cw : t1 + cw], "r.", label="diss"
                )
                ax4.scatter(xs[t1], ys[t1], marker="*", s=75, c="black", zorder=10)
                t1, done = QtWidgets.QInputDialog.getDouble(
                    None, "Input Dialog", "Confirm precise stop index:", value=t1
                )
                if t1.is_integer() and int(t1) in [-1] + list(
                    range(t1_was - cw, t1_was + cw)
                ):
                    t1 = int(t1)
                else:
                    try:
                        t1 = next(x for x, t in enumerate(xs) if t > t1)
                    except StopIteration:
                        Log.d("Re-interpreting user input as an index, not a timestamp")
                        t1 = int(t1)
                if not done:
                    return
                ax2.cla()  # clear axis state without closing it
                ax3.cla()
                ax4.cla()
                if t1_was == t1:
                    break
                t1_was = t1
            start_stop.append(t1)

            self.update(status_label)

            tp = t1 + 2
            if len(poi_vals) > 2:
                tp = poi_vals[2]
            tp_was = tp
            while confirm_postIndex:
                ax2.cla()  # clear axis state without closing it
                ax3.cla()
                ax4.cla()
                ax2.plot(
                    xs[tp - cw : tp + cw],
                    ys_freq[tp - cw : tp + cw],
                    "g.",
                    label="freq",
                )
                ax2.scatter(xs[tp], ys_freq[tp], marker="*", s=75, c="black", zorder=10)
                ax3.plot(
                    xs[tp - cw : tp + cw],
                    ys_diff[tp - cw : tp + cw],
                    "b.",
                    label="diff",
                )
                ax3.scatter(xs[tp], ys_diff[tp], marker="*", s=75, c="black", zorder=10)
                ax4.plot(
                    xs[tp - cw : tp + cw], ys[tp - cw : tp + cw], "r.", label="diss"
                )
                ax4.scatter(xs[tp], ys[tp], marker="*", s=75, c="black", zorder=10)
                tp, done = QtWidgets.QInputDialog.getDouble(
                    None, "Input Dialog", "Confirm precise post index:", value=tp
                )
                if tp.is_integer() and int(tp) in [-1] + list(
                    range(tp_was - cw, tp_was + cw)
                ):
                    tp = int(tp)
                else:
                    try:
                        tp = next(x for x, t in enumerate(xs) if t > tp)
                    except StopIteration:
                        Log.d("Re-interpreting user input as an index, not a timestamp")
                        tp = int(tp)
                if not done:
                    return
                ax2.cla()  # clear axis state without closing it
                ax3.cla()
                ax4.cla()
                if tp_was == tp:
                    break
                tp_was = tp

            self.update(status_label)

            # offset time by start point
            xs -= xs[t0]

            # zero all three datasets (and their fits) at start point
            ys_fit -= ys[t0]
            ys_freq_fit -= ys_freq[t0]
            ys_diff_fit -= ys_diff[t0]
            ys -= ys[t0]
            ys_freq -= ys_freq[t0]
            ys_diff -= ys_diff[t0]

            self.update(status_label)

            def monoLine(x, m, b):
                return m * x + b

            def monoCube(x, a, b, c):
                return a * (x**3) + b * (x**2) + c * x

            def monoCurve(x, a, b, c, d):
                return a * np.exp(b * x + c) + d

            # Determine the data source to use for initial fill analysis.
            if INITIAL_FILL_DATA_SOURCE is DataSource.resonance_frequency:
                ys_init = ys_freq  # frequency
            elif INITIAL_FILL_DATA_SOURCE is DataSource.dissipation:
                ys_init = ys  # dissipation
            elif INITIAL_FILL_DATA_SOURCE is DataSource.difference:
                ys_init = ys_diff  # difference
            else:
                raise ValueError(f"Unknown DataSource: {INITIAL_FILL_DATA_SOURCE}")

            # calculate normalized curve
            normal_x = xs[t0 : t1 + 1]
            normal_y = ys_init[t0 : t1 + 1]
            n_max = np.amax(normal_y)
            n_min = np.amin(normal_y)

            self.update(status_label)

            if len(normal_y) <= 5:
                Log.w("Initial fill region contains too few points to apply smoothing.")

            sm1 = min(len(normal_y), max(5, int(len(normal_y) / 2)))
            if sm1 % 2 == 0:
                sm1 -= 1  # force odd number
            initial_fill = normal_y  # save for later plot
            initial_smooth = (
                savgol_filter(initial_fill, sm1, 1) if sm1 > 1 else initial_fill
            )

            # approximate linear fit
            n_slope = 1 / (normal_x[-1] - normal_x[0])
            n_offset = -n_slope * normal_x[0]

            self.update(status_label)

            p0 = (0, 0, n_slope)  # start with values near those we expect
            a, b, n_slope = p0  # default, not yet optimized
            best_fit_pts = normal_y  # default, not yet optimized
            try:
                fit_ignore = 0  # int((t1 - t0) / 4)
                params, cv = curve_fit(
                    monoCube, normal_x[fit_ignore:], normal_y[fit_ignore:], p0
                )
                a, b, n_slope = params
                best_fit_pts = monoCube(normal_x, a, b, n_slope)
                Log.d(f"Normalized fit coeffs: {params}")
            except:
                Log.w(
                    'Curve fit 1 failed to find optimal parameters for Figure 1 "Normalized" curve.'
                )
                Log.w("Using raw points in place of fit line.")

            self.update(status_label)

            Df = n_max - n_min

            # normalize both raw data and best fit points
            y_max = np.amax(normal_y)
            y_offset = np.amin(normal_y)
            normal_y = (normal_y - y_offset) / (y_max - y_offset)
            y_max = np.amax(best_fit_pts)
            y_offset = np.amin(best_fit_pts)
            best_fit_pts = (best_fit_pts - y_offset) / (y_max - y_offset)

            #############################################################
            ### TODO: THIS IS A "BAND-AID" IMPLEMENTATION - REMOVE IT ###
            ### PURPOSE: APPLY POLYNOMIAL CORRECTION TO INITIAL FILL  ###
            ###          WHEN FILLING TIME IS GREATER THAN 1 SECOND.  ###
            ### DATE ADDED: 2024-01-14                                ###
            #############################################################
            enable_bandaid_code = True  # Use to disable modified behavior
            line1_x = normal_x
            t_filling = line1_x[-1]
            Log.i(f"t_filling = {t_filling} secs")
            if enable_bandaid_code and t_filling > 1.5:  # t_filling > 1 sec
                Log.w(
                    "Applying polynomial correction to initial fill region (for long runs)"
                )
                line1_y = np.sqrt(np.polyval([0.1, 0.9, 0], normal_y)) * distances[0]
                line1_y_fit = (
                    np.sqrt(np.polyval([0.1, 0.9, 0], best_fit_pts)) * distances[0]
                )
            else:
                line1_y = np.sqrt(normal_y) * distances[0]
                line1_y_fit = np.sqrt(best_fit_pts) * distances[0]
            line1_y[np.isnan(line1_y)] = 0
            line1_y_fit[np.isnan(line1_y_fit)] = 0
            ### END OF CODE BLOCK: "BAND-AID" IMPLEMENTATION ############

            self.update(status_label)

            line1_smooth = savgol_filter(line1_y, sm1, 3) if sm1 > 3 else line1_y
            line1_smooth[0] = 0  # force first value to zero
            mask = np.where(line1_smooth < 0)
            line1_smooth[mask] = 0

            self.update(status_label)

            # start with values near those we expect
            p0 = (-1, -1, 1, distances[0])
            a, b, c, d = p0  # default, not yet optimized
            line1_curve = line1_y  # default, not yet optimized
            try:
                fit_ignore = 0  # int((t1 - t0) / 4)
                params, cv = curve_fit(
                    monoCurve, line1_x[fit_ignore:], line1_y[fit_ignore:], p0
                )
                a, b, c, d = params
                line1_curve = monoCurve(line1_x, a, b, c, d)
            except:
                Log.w(
                    'Curve fit 2 failed to find optimal parameters for Figure 1 "Position" curve.'
                )
                Log.w("Using raw points in place of fit line.")

            self.update(status_label)

            x_fit_pts = 0
            for x in range(len(line1_x)):
                if line1_curve[x] < line1_y[x]:
                    x_fit_pts = x + 1
                    break
            x_fit_val = np.linspace(0, line1_curve[x_fit_pts], x_fit_pts)
            for x in range(x_fit_pts - 1):
                line1_curve[x] = x_fit_val[x]

            self.update(status_label)

            # normalize endpoint to max of 1.15mm
            y_ratio = np.amax(line1_smooth) / distances[0]
            line1_y /= y_ratio
            line1_smooth /= y_ratio
            a_max = np.amax(line1_curve)
            line1_curve -= np.amin(line1_curve)
            line1_curve *= a_max / np.amax(line1_curve)
            y_ratio = np.amax(line1_curve) / distances[0]
            line1_curve /= y_ratio

            self.update(status_label)

            Log.d(TAG, f"Df = {Df}")
            Log.d(TAG, f"# pts = {t1+1-t0}")

            # search for locations of blips @ 5.6mm, 11.3mm, 15.7mm
            times = []

            # find zero2 crossings
            zeros2 = np.where(np.diff(np.sign(ys_diss_2ndd)))[0]

            # find zero3 crossings
            ys_diss_diff_offset = ys_diss_diff - ys_diss_diff_avg
            zeros3 = np.where(np.diff(np.sign(ys_diss_diff_offset)))[0]
            Log.d(zeros3)

            self.update(status_label)

            # define rough blip zones
            # t0 = next(t for t in zeros if t > t0) # first zero crossing to right of max value
            # t3r = t0 + np.argmin(ys_diss_diff[t0:])
            t0 = (
                t1  # t1 is from different context, refers to end of initial fill period
            )
            t3 = t_stop
            td = int((t3 - t0) / 3)
            t1 = t0 + td
            t2 = t1 + td
            t0r = float(t0)
            t1r = float(t1)
            t2r = float(t2)
            t3r = float(t3)

            self.update(status_label)

            # search for precise blips
            blips = [1, 2, 3]
            range_list = []
            # Log.d(zeros2)
            for key, val in maxima_sort[::-1]:  # iterate from big to small
                this_max = key
                try:
                    this_min = next(t for t, y in minima_sort if t > key)
                    this_zero = next(t for t in zeros2 if t > key)
                except StopIteration:
                    this_min = len(ys_diss_2ndd) - 1
                    this_zero = len(ys_diss_2ndd) - 2
                if this_max > this_zero or this_min < this_zero:
                    if ys_diss_2ndd[this_max] > 0 and ys_diss_2ndd[this_min] < 0:
                        # Log.w("Warning: ")
                        Log.d(
                            TAG,
                            "Something is off! The maxima MUST come before the minima, with the zero crossing in between. (This can usually be ignored.)",
                        )
                    continue
                x_range = this_min - this_max
                y_range = ys_diss_2ndd[this_max] - ys_diss_2ndd[this_min]
                # Log.d((this_max, this_zero, this_min), xs[key], ys_diss_2ndd[this_max], ys_diss_2ndd[this_min], y_range)
                zone = -1
                if key > t0r and key < t1r:
                    zone = 1
                if key > t1r and key < t2r:
                    zone = 2
                if key > t2r and key <= t3r:
                    zone = 3
                range_list.append((this_zero, zone, x_range, y_range))
            range_sort = sorted(range_list, key=lambda kv: (kv[3], kv[1]))

            self.update(status_label)

            # Log.d(range_sort)
            # iterate from big to small
            for key, zone, x, y in range_sort[::-1]:
                # Log.d(xs[key], zone, y)
                if zone in blips:
                    blips.remove(zone)
                    # Log.d("Using:", zone, key, xs[key])
                    if zone == 1:
                        t1 = key
                    if zone == 2:
                        t2 = key
                    if zone == 3:
                        t3 = key
                        t3r = min(len(xs) - 1, int(key + x))
                if len(blips) == 0:
                    break

            self.update(status_label)

            # overload blips for new method (test)
            idx = 0
            t_num = 0
            t_len = 0
            t_minima = []
            t_size = []
            while True:
                if len(zeros3) > idx + 1:
                    mid_val = ys_diss_diff_offset[
                        int((zeros3[idx] + zeros3[idx + 1]) / 2)
                    ]
                    min_pt = zeros3[idx] + np.argmin(
                        ys_diss_diff_offset[zeros3[idx] : zeros3[idx + 1]]
                    )
                    this_size = zeros3[idx + 1] - zeros3[idx]
                    idx += 1
                    if mid_val > ys_diss_diff_offset[zeros3[idx]]:
                        continue  # skip if this interval is a maximum, not a minimum
                    t_minima.append(min_pt)
                    t_size.append(this_size)
                else:
                    break

            self.update(status_label)

            v_minima = []
            v_size = []
            for i in range(len(t_minima)):
                if t_size[i] > t_len:
                    v_minima.append(t_minima[i])
                    v_size.append(t_size[i])
                    t_len = t_size[i]

            self.update(status_label)

            if len(v_minima) == 3:
                t1 = int((v_minima[0] + v_minima[1]) / 2)
                t2 = v_minima[2]
            if len(v_minima) == 2:
                t1 = v_minima[0]
                t2 = v_minima[1]
            if len(v_minima) == 1:
                t1 = v_minima[0]
                t2 = t_minima[-1] + np.argmin(ys_diss_diff_offset[t_minima[-1] :])

            self.update(status_label)

            np.asarray(t_minima)

            start_idx = int(zeros3[0]) if len(zeros3) else 0
            if len(zeros3) == 0:
                Log.w(
                    "No zero-crossings found in ys_diss_diff_offset; plotting full range."
                )
            plot_len = min(len(xs), len(ys_diss_diff_offset))
            ax2.plot(
                xs[start_idx:plot_len], ys_diss_diff_offset[start_idx:plot_len], "b:"
            )
            ax2.plot(xs[t_minima], ys_diss_diff_offset[t_minima], "rx")
            ax2.plot(xs[t1], ys_diss_diff_offset[t1], "gx")
            ax2.plot(xs[t2], ys_diss_diff_offset[t2], "gx")
            ax2.axhline(y=0)  # ys_diss_diff_avg)

            self.update(status_label)

            if len(poi_vals) > 5:
                # write prior blips
                times.append(poi_vals[3])
                times.append(poi_vals[4])
                times.append(poi_vals[5])
            else:
                # write found blips
                times.append(t1)
                times.append(t2)
                times.append(t3r)
            Log.d(times)

            self.update(status_label)

            bounds = [int(t0r), int(t1r), int(t2r), int(t3r)]
            for b in range(len(times)):
                # confirm blips (if desired)
                time = times[b]
                time_was = time
                cw = max(10, int(smooth_factor * 3))  # context width
                while confirm_blipIndices:
                    ax.cla()  # clear axis state without closing it
                    num_points = int((bounds[b + 1] - bounds[b]) / 2)
                    mask = np.arange(
                        max(0, time - num_points),
                        min(len(xs) - 1, time + num_points),
                        1,
                    ).astype(
                        int
                    )  # keep centered in wide-context window
                    time = int(time)
                    Log.d(mask)
                    ax.plot(
                        xs[mask], ys_freq_fit[mask], ":", color="green", label="fit"
                    )
                    ax.plot(xs[mask], ys_diff_fit[mask], ":", color="blue", label="fit")
                    ax.plot(xs[mask], ys_fit[mask], ":", color="red", label="fit")
                    ax.plot(xs[mask], ys_freq[mask], "g,", label="freq")
                    ax.scatter(
                        xs[time],
                        ys_freq_fit[time],
                        marker="*",
                        s=75,
                        c="black",
                        zorder=10,
                    )
                    ax.plot(xs[mask], ys_diff[mask], "b,", label="diff")
                    ax.scatter(
                        xs[time],
                        ys_diff_fit[time],
                        marker="*",
                        s=75,
                        c="black",
                        zorder=10,
                    )
                    ax.plot(xs[mask], ys[mask], "r,", label="diss")
                    ax.scatter(
                        xs[time], ys_fit[time], marker="*", s=75, c="black", zorder=10
                    )
                    ax.legend(["Resonance", "Difference", "Dissipation"])
                    ax2.cla()  # clear axis state without closing it
                    ax3.cla()
                    ax4.cla()
                    ax2.plot(
                        xs[time - cw : time + cw],
                        ys_freq[time - cw : time + cw],
                        "g,",
                        label="freq",
                    )
                    ax2.plot(
                        xs[time - cw : time + cw],
                        ys_freq_fit[time - cw : time + cw],
                        "g.",
                        label="freq",
                    )
                    ax2.scatter(
                        xs[time],
                        ys_freq_fit[time],
                        marker="*",
                        s=75,
                        c="black",
                        zorder=10,
                    )
                    ax3.plot(
                        xs[time - cw : time + cw],
                        ys_diff[time - cw : time + cw],
                        "b,",
                        label="diff",
                    )
                    ax3.plot(
                        xs[time - cw : time + cw],
                        ys_diff_fit[time - cw : time + cw],
                        "b.",
                        label="diff",
                    )
                    ax3.scatter(
                        xs[time],
                        ys_diff_fit[time],
                        marker="*",
                        s=75,
                        c="black",
                        zorder=10,
                    )
                    ax4.plot(
                        xs[time - cw : time + cw],
                        ys[time - cw : time + cw],
                        "r,",
                        label="diss",
                    )
                    ax4.plot(
                        xs[time - cw : time + cw],
                        ys_fit[time - cw : time + cw],
                        "r.",
                        label="diss",
                    )
                    ax4.scatter(
                        xs[time], ys_fit[time], marker="*", s=75, c="black", zorder=10
                    )
                    time, done = QtWidgets.QInputDialog.getDouble(
                        None,
                        "Input Dialog",
                        f"Confirm precise blip_{b+1} index:",
                        value=time,
                    )
                    if time.is_integer():
                        time = int(time)
                    else:
                        try:
                            time = next(x for x, t in enumerate(xs) if t > time)
                        except StopIteration:
                            Log.d(
                                "Re-interpreting user input as an index, not a timestamp"
                            )
                            time = int(time)
                    if not done:
                        return
                    ax2.cla()  # clear axis state without closing it
                    ax3.cla()
                    ax4.cla()
                    if time_was == time:
                        break
                    time_was = time
                times[b] = time

                self.update(status_label)

            # display and export selected points
            points_of_interest = np.concatenate((start_stop, [tp], times))
            Log.d(f"POIs (index only): {points_of_interest}")
            Log.i(f"POIs: {points_of_interest} {xs[points_of_interest]}")
            np.savetxt(poi_path, points_of_interest, fmt="%i")

            self.update(status_label)

            # pop blips if user input -1 or na_val
            initial_fill_only = False
            while len(times):
                if times[-1] in [-1, na_val]:
                    times.pop(-1)
                else:
                    break
            if not len(times):
                # no valid times to process,
                # use initial fill data only
                initial_fill_only = True
                times.append(na_val)

            # Log.d(times)
            # Log.d("times:", xs[times]) #-xs[times[0]])

            self.update(status_label)

            t_start = max(0, np.amin(start_stop) - 50)
            t_stop = min(len(xs), np.amax(times) + 50)

            self.update(status_label)

            ax.cla()  # clear axis state without closing it
            ax2.cla()
            ax3.cla()
            ax4.cla()
            ax.set_title(f"Raw Data: {data_title}")
            ax.grid(axis="y", which="major")
            mask = np.arange(t_start, t_stop, 1)
            ax.plot(xs[mask], ys_freq_fit[mask], "--", color="green", label="freq fit")
            ax.plot(xs[mask], ys_diff_fit[mask], "--", color="blue", label="diff fit")
            ax.plot(xs[mask], ys_fit[mask], "--", color="red", label="diss fit")

            self.update(status_label)

            ax.plot(xs[mask], ys_freq[mask], "g,", label="freq")
            ax.plot(xs[mask], ys[mask], "r,", label="diss")
            ax.plot(xs[mask], ys_diff[mask], "b,", label="diff")

            # ax.plot(xs[mask], ys_diff_fine[mask], ":", color="blue", label="diff fine")
            # ax.plot(xs[mask], ys_diff_diff[mask], ':', color="orange", label="diss diff")
            # ax.plot(xs[mask], ys_diff_2ndd[mask], ':', color="red", label="freq fit")
            # ax.plot([0, xs[times[-1]]], [0, 0], "-", color="black", markersize=0)

            ax.plot(xs[start_stop], ys_diff[start_stop], "d", color="black")
            ax.plot(xs[times], ys_fit[times], "d", color="black")
            ax.legend(["Resonance", "Difference", "Dissipation"])

            ax2.plot(normal_x, initial_fill, "r.", label="init")
            ax2.plot(normal_x, initial_smooth, "-", label="fit")
            leg = ax2.legend(
                ["Initial Fill"], handlelength=0, handletextpad=0, fancybox=True
            )
            for item in leg.legend_handles:
                item.set_visible(False)

            self.update(status_label)

            mask = np.where(normal_y >= 0)
            ax3.plot(normal_x[mask], normal_y[mask], "r.", label="normal")
            ax3.plot(normal_x, best_fit_pts, "-", label="fit")
            leg = ax3.legend(
                ["Normalized"], handlelength=0, handletextpad=0, fancybox=True
            )
            for item in leg.legend_handles:
                item.set_visible(False)

            mask = np.where(line1_y >= 0)
            ax4.plot(line1_x[mask], line1_y[mask], "r.", label="line1")
            ax4.plot(line1_x, line1_y_fit, "-", label="curve")
            # ax4.plot(line1_x, line1_smooth, ':', label="fit")
            leg = ax4.legend(
                ["Position"], handlelength=0, handletextpad=0, fancybox=True
            )
            for item in leg.legend_handles:
                item.set_visible(False)

            self.update(status_label)

            # show final constructed distance vs time curve
            times.append(
                t0 if not initial_fill_only else na_val
            )  # overloaded: end of inital fill
            times.sort()

            # insert midpoints into "times" array (to match length of "distances" array)
            Log.i("(The following midpoints are shown as blue Xs on Figure 1):")

            if len(times) >= 2:
                # NOTE: Channel 1 midpoint uses dissipation deliberately
                #       whereas 2nd and 3rd channels are frequency derived
                midpoint_ch1_y = (ys_fit[times[1]] + ys_fit[times[0]]) / 2
                midpoint_ch1_i = next(
                    (x for x, y in enumerate(ys_fit) if y > midpoint_ch1_y),
                    int(np.average([times[0:2]])),
                )
                midpoint_ch1_x = xs[midpoint_ch1_i]
                Log.i(
                    f"1st channel dissipation midpoint = {midpoint_ch1_y:2.2f} Hz @ {midpoint_ch1_x:2.2f} secs"
                )
                # ax.plot(midpoint_ch1_x, midpoint_ch1_y, "bd")
                # times.append(midpoint_ch1_i)
            else:
                Log.w(
                    "1st channel midpoint not available from dataset. Confirm Precise Fill Points 3 and 4 for accuracy."
                )
                Log.w(
                    "See Figure 2 to check if one of these points is being dropped due to time delta not being 2x last."
                )

            self.update(status_label)

            if len(times) >= 4:
                midpoint_ch2_y = (ys_freq_fit[times[2]] + ys_freq_fit[times[1]]) / 2
                midpoint_ch2_i = next(
                    (x for x, y in enumerate(ys_freq_fit) if y > midpoint_ch2_y),
                    int(np.average([times[1:3]])),
                )
                midpoint_ch2_x = xs[midpoint_ch2_i]
                Log.i(
                    f"2nd channel frequency midpoint = {midpoint_ch2_y:2.2f} Hz @ {midpoint_ch2_x:2.2f} secs"
                )
                # ax.plot(midpoint_ch2_x, midpoint_ch2_y, "bd")  # MIDP2
                # times.append(midpoint_ch2_i)                   # mid2
            else:
                Log.w(
                    "2nd channel midpoint not available from dataset. Confirm Precise Fill Points 4 and 5 for accuracy."
                )
                Log.w(
                    "See Figure 2 to check if one of these points is being dropped due to time delta not being 2x last."
                )

            self.update(status_label)

            if len(times) >= 6:
                midpoint_ch3_y = (ys_freq_fit[times[3]] + ys_freq_fit[times[2]]) / 2
                midpoint_ch3_i = next(
                    (x for x, y in enumerate(ys_freq_fit) if y > midpoint_ch3_y),
                    int(np.average([times[2:4]])),
                )
                midpoint_ch3_x = xs[midpoint_ch3_i]
                Log.i(
                    f"3rd channel frequency midpoint = {midpoint_ch3_y:2.2f} Hz @ {midpoint_ch3_x:2.2f} secs"
                )
                # ax.plot(midpoint_ch3_x, midpoint_ch3_y, "bd")  # MIDP3
                # times.append(midpoint_ch3_i)                   # mid3
            else:
                Log.w(
                    "3rd channel midpoint not available from dataset. Confirm Precise Fill Points 5 and 6 for accuracy."
                )
                Log.w(
                    "See Figure 2 to check if one of these points is being dropped due to time delta not being 2x last."
                )

            self.update(status_label)

            # downsample factor for extended data > 90s
            fine_smf = int(smooth_factor / 2.5)
            fine_smf += int(fine_smf + 1) % 2  # force to odd number
            ys_fit_fine = savgol_filter(ys, fine_smf, 1)

            # fine fit points: smoothed, but only a little for accurate fast fill
            ys_normal = ys_fit_fine - ys_fit_fine[tp]
            ys_normal /= ys_fit_fine[times[1]] - ys_fit_fine[tp]
            ys_normal = ys_normal[tp : times[1]]

            debug = False
            if debug:
                import matplotlib.pyplot as plt

                fig_dbg = plt.figure(figsize=(12, 9))
                ax_dbg = fig_dbg.add_subplot(111)

                # raw points
                xs_dbg = xs[tp : times[1]]
                ys_normal2 = ys - ys_fit_fine[tp]
                ys_normal2 /= ys_fit_fine[times[1]] - ys_fit_fine[tp]
                ys_normal2 = ys_normal2[tp : times[1]]

                Log.i("ys_normal: ")
                Log.i(ys_normal)
                ax_dbg.plot(xs_dbg, ys_normal, color="red", marker=",")
                ax_dbg.plot(xs_dbg, ys_normal2, color="green", marker=",")
                # ax_dbg.plot(xs, ys_fit_fine, color="blue", marker=",")

                Log.i("times:")
                Log.i(times)
                Log.i(xs[times])
                ax_dbg.plot(xs[times[0]], 0, color="black", marker="X")
                ax_dbg.plot(xs[times[1]], 1, color="black", marker="X")

                fig_dbg.show()

            idx_of_normal_pts_to_remove = []
            idx_of_normal_pts_to_retain = []
            if initial_fill_only:
                normal_pts = []  # none, skip next for loop
            for p in normal_pts:
                try:
                    midpoint_p_i = (
                        next(x for x, y in enumerate(ys_normal) if y >= p) + tp
                    )
                except StopIteration:
                    Log.w(f"Failed to find 1st channel dissipation @ {p:0.1f}")
                    continue
                midpoint_p_x = xs[midpoint_p_i]
                midpoint_p_y = ys_fit[midpoint_p_i]
                Log.i(
                    f"1st channel dissipation @ {p:0.1f} = {midpoint_p_y:2.2f} Hz @ {midpoint_p_x:2.2f} secs"
                )
                ax.plot(
                    midpoint_p_x, midpoint_p_y, color="blue", marker="d", markersize=4
                )
                if debug:
                    ax_dbg.plot(midpoint_p_x, p, color="blue", marker="X")
                times.append(midpoint_p_i)
                # Issue #392: Remove 80% too; only 60% used (if not too off)
                if p == 0.2 or p == 0.4 or p == 0.8:
                    idx_of_normal_pts_to_remove.append(midpoint_p_i)
                else:
                    idx_of_normal_pts_to_retain.append(midpoint_p_i)
            times.sort()  # sort again, so midpoints are in proper order

            self.update(status_label)

            last_window_size = 0
            last_x = 0
            bad_idx = []
            bad_times = []
            bad_distances = []
            for x in range(1, len(times)):
                this_window_size = xs[times[x]] - xs[times[last_x]]
                # Log.e(f"Compare {times[x]} to {na_val}...")
                if not initial_fill_only and (
                    this_window_size < 0.75 * last_window_size
                    or na_val in times[last_x : x + 1]
                ):
                    bad_x = x
                    if bad_x == 5:  # trust channel 1 pt more than estimated 80% point
                        bad_x = 4
                    Log.w(
                        f"Point {bad_x} @ {xs[times[bad_x]]}s is 'bad' and will be ignored!"
                    )
                    bad_idx.append(bad_x)
                    bad_times.append(times[bad_x])
                    bad_distances.append(distances[bad_x])
                if (
                    x == 5
                ):  # set ch1 window size compared to start, not estimated points
                    this_window_size = xs[times[x]] - xs[times[0]]
                last_window_size = this_window_size
                last_x = x

            self.update(status_label)

            # hide bad points from Figure 3 and Figure 4
            for x in bad_idx[::-1]:
                times.pop(x)
                distances.pop(x)

            np.asarray(times)
            np.asarray(bad_times)
            distances = np.asarray(distances)[0 : len(times)]

            self.update(status_label)

            ext_line1_x = np.linspace(0, xs[times[-1]], 1000)
            ext_index = np.concatenate(([start_stop[0]], times))
            ext_times = np.concatenate(([0], xs[times]))
            ext_dists = np.concatenate(([0], distances))
            all_times = np.sort(
                np.concatenate([[points_of_interest[0]], times, bad_times])
            ).astype(int)
            Log.i("times and distances:")
            Log.d("indexes: {}".format(ext_index))
            Log.i(ext_times)
            Log.i(ext_dists)
            ext_line1_curve = np.interp(ext_line1_x, ext_times, ext_dists)

            self.update(status_label)

            fig2 = plt.figure(figsize=(12, 6))
            ax5 = fig2.add_subplot(111)
            ax5.plot(line1_x[0], 0, "d", color="black")
            ax5.plot(ext_line1_x, ext_line1_curve, ":", color="orange")
            for i in range(len(distances)):
                if not distances[i] in bad_distances:
                    ax5.plot(xs[times[i]], distances[i], "d", color="black")
            ax5.plot(xs[bad_times], bad_distances, "x", color="red")
            ax5.set_title(f"Position: {data_title}")
            ax5.set_xlabel("Time (s)")
            ax5.set_ylabel("Position (mm)")

            self.update(status_label)

            if not initial_fill_only:
                norm_fit_xs = xs[start_stop[1] : times[-1]]
                norm_fit_dists = ys_fit[start_stop[1] : times[-1]]
                norm_fit_dists -= norm_fit_dists[0]
                norm_fit_dists /= norm_fit_dists[-1]
                norm_fit_dists *= distances[-1] - distances[0]
                norm_fit_dists += distances[0]

            # Generate log() plot curves for velocity and position^-1
            log_velocity = np.concatenate((line1_y / line1_x, distances / xs[times]))
            log_position = np.concatenate((1 / line1_y, 1 / distances))

            if not initial_fill_only:
                raw_velocity = norm_fit_dists / norm_fit_xs
                raw_position = 1 / norm_fit_dists

            self.update(status_label)

            log_velocity = np.log10(log_velocity)
            log_position = np.log10(log_position)

            if not initial_fill_only:
                raw_velocity = np.log10(raw_velocity)
                raw_position = np.log10(raw_position)

            self.update(status_label)

            log_velocity[np.isnan(log_velocity)] = 0
            log_position[np.isnan(log_position)] = 0

            if not initial_fill_only:
                raw_velocity[np.isnan(raw_velocity)] = 0
                raw_position[np.isnan(raw_position)] = 0

            log_velocity[np.isinf(log_velocity)] = 0
            log_position[np.isinf(log_position)] = 0

            if not initial_fill_only:
                raw_velocity[np.isinf(raw_velocity)] = 0
                raw_position[np.isinf(raw_position)] = 0

            # fit_ignore = next(x for x,y in enumerate(log_velocity) if y > 0)
            # log_velocity = log_velocity[fit_ignore:]
            # log_position = log_position[fit_ignore:]

            self.update(status_label)

            # Parallel view of initial_fill that will undergo the same filter pipeline
            # as the initial-fill portion of log_velocity / log_velocity_46.
            initial_fill_tracked = np.asarray(initial_fill, dtype=float).copy()
            dropUnder2 = 0
            ####################################
            # NEW CODE for 2023-11-07 TESTING:
            # Drop 5 Hz or 3.33% of initial fill (whichever is larger)
            # default, if/when Band-Aid #2 disabled
            # dropBelowPct = float(1 / 30)
            #######################################
            # Band-Aid #2: Drop more initial fill
            # To disable: Comment out line below:
            # dropBelowPct = 0.10  # 0.15 if BIOFORMULATION else 0.40
            # Log.w(
            #     f"Dropping {int(dropBelowPct * 100)}% of initial fill region...")
            ### END Band-Aid #2 ###################
            dropFreqBelow = 2  # max(5, initial_fill[-1] * dropBelowPct)
            ### END NEW CODE ###################
            for i in range(len(initial_fill)):
                if initial_fill[i] > dropFreqBelow:
                    Log.d(f"Dropped {i} initial samples under 2 Hz threshold")
                    log_velocity = log_velocity[i:]
                    log_position = log_position[i:]
                    initial_fill_tracked = initial_fill_tracked[i:]
                    dropUnder2 = i
                    ####################################
                    # NEW CODE for 02/03/2023 TESTING:
                    # REMOVED 2023-11-07:
                    # if initial_fill[-1] > 1.1*DENSITY*300:
                    #     dropUnder2 = int(np.floor(len(initial_fill)/5))
                    # else:
                    #     dropUnder2 = i
                    ### END NEW CODE ###################
                    Log.d(f"dropUnder2 = {dropUnder2}")
                    break

            self.update(status_label)

            log_velocity_46 = log_velocity
            log_position_46 = log_position
            Log.d(f"log_velocity = {log_velocity}")
            Log.d(f"initial_fill_tracked = {initial_fill_tracked}")
            if initial_fill_tracked[-1] < 90:
                log_velocity_46 = log_velocity_46[-len(distances) :]
                log_position_46 = log_position_46[-len(distances) :]
                cp = xs[all_times[FILL_IDX]] / 2
                ax2.annotate("Not Analyzed", (cp, 0), ha="center")
                ax3.annotate("Not Analyzed", (cp, 0), ha="center")
                ax4.annotate("Not Analyzed", (cp, 0), ha="center")
            else:
                drop_46 = 0
                for i in range(len(initial_fill_tracked)):
                    if initial_fill_tracked[i] > 46:
                        drop_46 = i
                        Log.d(f"Dropped {i} initial samples under 46 Hz threshold.")
                        break

                # Never trim into the distances region. The subsequent
                # np.delete calls assume at least len(distances) samples remain.
                max_drop = max(0, len(log_velocity_46) - len(distances))
                if drop_46 > max_drop:
                    Log.w(
                        f"46 Hz threshold at tracked index {drop_46} would leave "
                        f"fewer than len(distances)={len(distances)} samples; "
                        f"clamping to {max_drop}"
                    )
                    drop_46 = max_drop

                log_velocity_46 = log_velocity_46[drop_46:]
                log_position_46 = log_position_46[drop_46:]

            self.update(status_label)

            def reject_outliers(data, m):
                d = np.abs(data - np.median(data))
                mdev = np.median(d)
                s = d / mdev if mdev else 0.0
                # Log.d(f"reject_s = {s}")
                return s < m

            self.update(status_label)

            keep_ids = reject_outliers(log_velocity[0 : -len(distances)], 11.0)
            if isinstance(keep_ids, bool):
                keep_ids = [keep_ids]
            trues = [True for x in distances]
            keep_ids = np.concatenate((keep_ids, trues))
            if len(keep_ids) != len(log_velocity):
                Log.w("Mismatched array lengths when rejecting initial fill outliers!")
                while len(keep_ids) < len(log_velocity):
                    keep_ids = np.concatenate((keep_ids, [True]))  # lengthen, if needed
                keep_ids = keep_ids[: len(log_velocity)].astype(
                    "bool"
                )  # shorten, if needed
            log_velocity_skip = log_velocity[~keep_ids]
            log_position_skip = log_position[~keep_ids]
            log_velocity = log_velocity[keep_ids]
            log_position = log_position[keep_ids]
            # Apply the same filter to the tracked initial-fill view. keep_ids is sized
            # to log_velocity (initial fill + distances)
            initial_fill_keep = keep_ids[: len(initial_fill_tracked)]
            initial_fill_tracked = initial_fill_tracked[initial_fill_keep]
            Log.d(
                f"Rejected {len(log_position_skip)} samples as initial outliers: {log_position_skip}"
            )

            self.update(status_label)

            # See issue #410: Reduce Initial Fill Point Weighting in n_coeff Calculation
            end_fill_idx = max(0, len(log_velocity_46) - len(distances))
            fill_velocity = log_velocity_46[:end_fill_idx]
            fill_position = log_position_46[:end_fill_idx]
            best_fit_idx = log_velocity_46.tolist()
            best_fit_pts = log_position_46.tolist()
            best_fill_idx = np.asarray(
                best_fit_idx, dtype=float
            )  # copy for later plotting
            best_fill_pts = np.asarray(
                best_fit_pts, dtype=float
            )  # copy for later plotting
            try:
                if initial_fill_only:
                    raise StopIteration("Initial fill only in this dataset.")
                if len(fill_velocity) and len(fill_position):
                    # Shown as black squares on "velocity vs position" plot
                    num_fill_pts = min(5, len(fill_velocity))
                    target_offsets = np.linspace(
                        1, len(fill_velocity), num_fill_pts, endpoint=False
                    )
                    selected_offsets = np.unique(
                        np.clip(
                            np.rint(target_offsets).astype(int) - 1,
                            0,
                            len(fill_velocity) - 1,
                        )
                    )
                    selected_offsets.sort()
                    best_fit_idx.extend(fill_velocity[selected_offsets].tolist())
                    best_fit_pts.extend(fill_position[selected_offsets].tolist())
                best_fill_idx = np.asarray(
                    best_fit_idx, dtype=float
                )  # copy for later plotting
                best_fill_pts = np.asarray(
                    best_fit_pts, dtype=float
                )  # copy for later plotting
                best_fit_idx.extend(log_velocity_46[end_fill_idx:])
                best_fit_pts.extend(log_position_46[end_fill_idx:])
                # kludgy code to remove the 20% and 40% fill points from fit
                best_fit_idx = np.delete(best_fit_idx, len(best_fill_idx) + 2)
                best_fit_idx = np.delete(best_fit_idx, len(best_fill_idx) + 1)
                best_fit_pts = np.delete(best_fit_pts, len(best_fill_pts) + 2)
                best_fit_pts = np.delete(best_fit_pts, len(best_fill_pts) + 1)
            except StopIteration:
                Log.w(
                    "Skipped initial fill point weighting for initial fill only dataset."
                )
                # kludgy code to remove the 20% and 40% fill points from fit
                best_fit_idx = np.delete(best_fit_idx, -2)
                best_fit_idx = np.delete(best_fit_idx, -1)
                best_fit_pts = np.delete(best_fit_pts, -2)
                best_fit_pts = np.delete(best_fit_pts, -1)
            except Exception as e:
                Log.e(
                    "An error occurred while finding the initial fill points median value"
                )
                best_fit_idx = log_velocity_46
                best_fit_pts = log_position_46

            p0 = (1, 0)  # start with values near those we expect
            n_slope, n_offset = p0  # default, not yet optimized
            try:
                params, cv = curve_fit(monoLine, best_fit_idx, best_fit_pts, p0)
                n_slope, n_offset = params
                best_fit_pts = monoLine(log_velocity_46, n_slope, n_offset)
            except:
                Log.w(
                    'Curve fit 3 failed to find optimal parameters for Figure 3 "slope" fit.'
                )
                Log.w('Using raw points in place of fit line (assuming "slope = 1").')
                best_fit_pts = log_position_46

            n_rounded = max(
                0.05, min(1, round((n_slope + 0.05) * 20) / 20)
            )  # round up to nearest 0.05, max of 1
            n = n_rounded

            self.update(status_label)

            ####################################
            # NEW CODE for 2022-12-06 TESTING:
            # ADDED `try-except` protection on 2025-02-17
            # Initialize result velocity and position lists.
            log_velocity_20p = []
            log_position_20p = []
            try:
                # Ensure that log_velocity_46 and log_position_46 have the same length
                if len(log_velocity_46) != len(log_position_46):
                    raise ValueError(
                        "log_velocity_46 and log_position_46 must be the same length."
                    )

                # Compute m based on ==> m = |initial_fill| - |log_velocity| - |lov_velocity_46|.
                m = len(initial_fill) - (len(log_velocity) - len(log_velocity_46))
                if m < 5:
                    raise ValueError(
                        "Not enough valid data points based on initial_fill and log_velocity lengths."
                    )

                # Calculate the chunk length (mlen) and ensure it is positive.
                mlen = int(np.floor(m / 5))
                if mlen <= 0:
                    raise ValueError(
                        "Calculated mlen is not positive. Check input lengths."
                    )

                # Ensure that the maximum index needed is within bounds.
                required_length = max(
                    [mlen] + [(hh + 1) * mlen - 1 for hh in range(1, 4)]
                )
                if required_length > len(log_velocity_46):
                    raise ValueError(
                        "Not enough entries in log_velocity_46 for the computed mlen."
                    )

                # Process the first mlen elements.
                for hh in range(mlen):
                    if hh >= len(log_velocity_46) or hh >= len(log_position_46):
                        raise IndexError(
                            f"Index {hh} out of range for log_velocity_46 or log_position_46."
                        )
                    log_velocity_20p.append(log_velocity_46[hh])
                    log_position_20p.append(log_position_46[hh])

                # Process the remaining four chunks using slicing and averaging.
                for hh in range(1, 4):
                    start_index = hh * mlen
                    end_index = (hh + 1) * mlen - 1

                    # Clamp the end_index to the length of the list if necessary.
                    if end_index > len(log_velocity_46):
                        end_index = len(log_velocity_46)
                    if end_index > len(log_position_46):
                        end_index = len(log_position_46)

                    # Create velocity & position slices.
                    slice_vel = log_velocity_46[start_index:end_index]
                    slice_pos = log_position_46[start_index:end_index]

                    # Check that the velocity and position slices are not empty.
                    if len(slice_vel) == 0 or len(slice_pos) == 0:
                        raise ValueError(
                            f"Slice from {start_index} to {end_index} resulted in an empty list."
                        )

                    # Compute the averages of velocity and position slices.
                    avg_vel = np.average(slice_vel)
                    avg_pos = np.average(slice_pos)

                    log_velocity_20p.append(avg_vel)
                    log_position_20p.append(avg_pos)
            except Exception as e:
                Log.w(
                    TAG, f"Bad initial fill region, skipping analysis of this region."
                )
                Log.d(TAG, f"With error: {e}")
            ### END NEW CODE ###################

            self.update(status_label)

            fig3 = plt.figure(figsize=(12, 6))
            ax6 = fig3.add_subplot(111)
            ax6.plot(log_velocity_20p, log_position_20p, ".", color="red")
            ax6.plot(log_velocity_46, log_position_46, ":", color="orange")
            ax6.plot(log_velocity_46, best_fit_pts, "-", color="blue")
            ax6.plot(
                best_fill_idx, best_fill_pts, "s", color="black"
            )  # initial fill (avg)
            try:
                ax6.set_title(
                    f"Power log coefficient: {data_title}\nn = {n:.2f}"
                    + r"$ \pm $"
                    + "0.05"
                )
                for i in range(-len(distances), 0):
                    ax6.plot(log_velocity_46[i], log_position_46[i], "d", color="black")

                if initial_fill_only:
                    # mark non-initial-fill points as not being included in the fit approximation
                    for i in range(-len(distances), 0):
                        ax6.plot(
                            log_velocity_46[i],
                            log_position_46[i],
                            "x",
                            color="red",
                        )
                    raise StopIteration("Initial fill only in this dataset.")
    
                # mark the 20%, 40%, and 80% points as not being included in the fit approximation
                ax6.plot(
                    log_velocity_46[end_fill_idx + 1],
                    log_position_46[end_fill_idx + 1],
                    "x",
                    color="red",
                )
                ax6.plot(
                    log_velocity_46[end_fill_idx + 2],
                    log_position_46[end_fill_idx + 2],
                    "x",
                    color="red",
                )
                ax6.plot(
                    log_velocity_46[end_fill_idx + 4],
                    log_position_46[end_fill_idx + 4],
                    "x",
                    color="red",
                )
            except StopIteration:
                Log.w(
                    "Skipped initial fill point fit approximation for initial fill only dataset."
                )
            except Exception as e:
                Log.e(TAG, "An error occurred while annotating Figure 3")
            ax6.set_xlabel("Log(velocity) (mm/s)")
            ax6.set_ylabel("Log(1/position) (1/mm)")

            self.update(status_label)

            Log.d("the distances were:", distances)
            Log.d("the times were:", times)
            Log.d("the times to remove are:", idx_of_normal_pts_to_remove)
            for i in idx_of_normal_pts_to_remove:
                try:
                    if i not in times:
                        Log.w(
                            f"Midpoint @ {i} already removed, skipping removal of bad point..."
                        )
                        continue
                    idx = times.index(i)
                    Log.d(
                        f"Removing index {idx} from distances with value {distances[idx]}."
                    )
                    distances = np.delete(distances, idx)
                    Log.d(f"Removing index {idx} from times with value {i}.")
                    times.remove(i)
                except Exception as e:
                    Log.e("Error removing midpoint from dataset:", str(e))
            Log.d("the distances are now:", distances)
            Log.d("the times are now:", times)

            all_pos = np.concatenate((line1_y[dropUnder2:], distances))
            all_time = np.concatenate((line1_x[dropUnder2:], xs[times]))

            lb = t0
            ub = t0 + len(line1_x[dropUnder2:])
            # safety check: prevent upper bound larger than array end
            if ub > len(temperature):
                overflow = ub - len(temperature)
                lb = max(0, lb - overflow)
                ub = len(temperature)
            # safety check: prevent lower bound less than array start
            if lb < 0:
                lb = 0
                ub = min(len(temperature), len(line1_x[dropUnder2:]))

            all_temp = np.concatenate((temperature[lb:ub], temperature[times]))

            len_pos = len(all_pos)
            len_time = len(all_time)
            len_temp = len(all_temp)
            if len_pos == len_time == len_temp:
                Log.d("CHECK PASS: ALL arrays are the same length!")
            else:
                Log.w(
                    "CHECK FAIL: ALL arrays are different lengths. Truncating to shortest one."
                )
                len_req = min(len_pos, len_time, len_temp)
                if len_pos != len_req:
                    Log.w(f"Array `all_pos` resized from {len_pos} to {len_req}")
                    all_pos = all_pos[:len_req]
                if len_time != len_req:
                    Log.w(f"Array `all_time` resized from {len_time} to {len_req}")
                    all_time = all_time[:len_req]
                if len_temp != len_req:
                    Log.w(f"Array `all_temp` resized from {len_temp} to {len_req}")
                    all_temp = all_temp[:len_req]

            avg_temp = np.average(temperature[t0 : times[-1]])
            all_velocity = all_pos / all_time
            # all_velocity[-7] /= 2 # 1.61 (#2 in distances)
            # all_velocity[-6] /= 1.5 # 2.17 (#3 in distances)
            # all_velocity[-5] /= 1 # 2.67 (#4 in distances)

            fill_pos = line1_y_fit[dropUnder2:]
            fill_time = line1_x[dropUnder2:]
            fill_velocity = fill_pos / fill_time

            self.update(status_label)

            Log.d(f"Channel thickness = {Constants.channel_thickness}")

            ### LOOP_BLOCK_START ###

            for i in range(self.LOOP_BLOCK_COUNT):
                self.FIRST_LOOP = i == 0

                # first loop: calculate viscosity using ST = 72
                if BIOFORMULATION and self.FIRST_LOOP:
                    ST = 72
                # else: use "surface_tension" from XML -or-
                # recalculate on 2nd loop with corrected ST

                viscosity = (
                    ST
                    * np.cos(np.radians(CA))
                    * all_time
                    * Constants.channel_thickness
                    / 6
                    / (all_pos**2)
                    * 1e6
                    * (3 * (n + 1) / (2 * n + 1))
                )
                shear_rate = (
                    6
                    * all_velocity
                    / Constants.channel_thickness
                    * (2 / 3 + 1 / 3 / n)
                    * 1e-3
                    / (n + 1)
                    * n
                )

                fill_visc = (
                    ST
                    * np.cos(np.radians(CA))
                    * fill_time
                    * Constants.channel_thickness
                    / 6
                    / (fill_pos**2)
                    * 1e6
                    * (3 * (n + 1) / (2 * n + 1))
                )
                fill_shear = (
                    6
                    * fill_velocity
                    / Constants.channel_thickness
                    * (2 / 3 + 1 / 3 / n)
                    * 1e-3
                    / (n + 1)
                    * n
                )

                self.update(status_label)

                fig4 = plt.figure(figsize=(12, 6))
                fig4.set_layout_engine(None)  # full control, no auto-layout adjustments
                fig4.subplots_adjust(
                    left=0.10, right=0.99, top=0.92, bottom=0.22, wspace=0.0, hspace=0.0
                )
                ax7 = fig4.add_subplot(111)

                # Create the annotation object (hidden by default)
                self.annot = ax7.annotate(
                    "",
                    xy=(0, 0),
                    xytext=(-40, 20),
                    textcoords="offset points",
                    bbox=dict(boxstyle="round", fc="w"),
                    arrowprops=dict(arrowstyle="->"),
                    picker=True,
                )
                self.annot.set_visible(False)
                self.annot.get_bbox_patch().set_alpha(0.8)

                # Connect the event listeners for click, hover and pick
                fig4.canvas.mpl_connect("button_press_event", self._click)
                fig4.canvas.mpl_connect("motion_notify_event", self.hover)
                fig4.canvas.mpl_connect("pick_event", self.on_annot_click)

                high_shear_5x = 0
                high_shear_15x = 0

                self.update(status_label)

                if len(all_times) > BLIP1_IDX and not initial_fill_only:
                    f0 = ys_freq[all_times[FILL_IDX]]
                    d0 = dissipation[all_times[FILL_IDX]]
                    f2 = ys_freq[all_times[BLIP1_IDX]]
                    d2 = dissipation[all_times[BLIP1_IDX]]
                    Log.i(f"f0 = {f0:2.2f} Hz")
                    Log.i(f"f2 = {f2:2.2f} Hz")
                    Log.i(f"f2-f0 = {f2-f0} Hz")

                    # PR #377: Guardrail: Check Frequency/Dissipation Ratio for High Shear-Rate Calculation
                    frequency_shift = f2 - f0
                    dissipation_shift = d2 - d0
                    ratio = frequency_shift / dissipation_shift * 1e-6

                    # Adjust limits for the guardrails as needed
                    freq_limit = 1000
                    ratio_limit = 40
                    if abs(frequency_shift) < freq_limit and abs(ratio) < ratio_limit:

                        # Calculate high shear-rate viscosity
                        high_shear_15x = 15e6

                        self.update(status_label)

                        if frequency_shift > float(
                            Constants.get_batch_param(batch, "freq_delta_15MHz")
                        ):
                            freq_factor_15MHz = float(
                                Constants.get_batch_param(batch, "freq_factor_15MHz")
                            )
                            high_shear_15y = (
                                (frequency_shift * freq_factor_15MHz) ** 2
                            ) / DENSITY
                            Log.i(
                                f"15MHz High shear = ((f2-f0) * {freq_factor_15MHz})^2 / {DENSITY} = {high_shear_15y:2.2f} cP"
                            )
                        else:
                            diss_factor1_15MHz = float(
                                Constants.get_batch_param(batch, "diss_factor1_15MHz")
                            )
                            diss_factor2_15MHz = float(
                                Constants.get_batch_param(batch, "diss_factor2_15MHz")
                            )
                            bandaid_compensate_high_shear_viscosity = False
                            if bandaid_compensate_high_shear_viscosity:
                                E3 = (
                                    ys_freq[all_times[FILL_IDX]]
                                    - ys_freq[all_times[START_IDX]]
                                )  # from CAL file (Freq_fill)
                                D = dissipation_shift - (
                                    (0.023112 * (E3) / DENSITY - 4.6868) * 1e-6
                                )
                                high_shear_15y = (
                                    (D * diss_factor1_15MHz - diss_factor2_15MHz) ** 2
                                ) / DENSITY
                            else:
                                high_shear_15y = (
                                    (
                                        dissipation_shift * diss_factor1_15MHz
                                        - diss_factor2_15MHz
                                    )
                                    ** 2
                                ) / DENSITY
                            Log.i(f"d0 = {d0:1.4E}")
                            Log.i(f"d2 = {d2:1.4E}")
                            Log.i(f"d2-d0 = {dissipation_shift:1.4E}")
                            if bandaid_compensate_high_shear_viscosity:
                                Log.i(f"E3 = {E3}")
                                Log.i(f"D = {D}")
                                Log.i(
                                    f"15MHz High shear = ({D} * {diss_factor1_15MHz}-{diss_factor2_15MHz})^2 / {DENSITY} = {high_shear_15y:2.2f} cP"
                                )
                            else:
                                Log.i(
                                    f"15MHz High shear = ((d2-d0) * {diss_factor1_15MHz}-{diss_factor2_15MHz})^2 / {DENSITY} = {high_shear_15y:2.2f} cP"
                                )
                        high_shear_15x = self.correctHighShear(
                            high_shear_15x, high_shear_15y
                        )
                        ax7.plot(high_shear_15x, high_shear_15y, "bd")
                        ax7.errorbar(
                            high_shear_15x,
                            high_shear_15y,
                            0.30 * high_shear_15y,
                            fmt="b.",
                            ecolor="blue",
                            capsize=3,
                        )

                        self.update(status_label)

                        if True:
                            data_path_fun = data_path.replace("_3rd.csv", "_lower.csv")
                            fun_file_exists = secure_open.file_exists(
                                data_path_fun, "capture"
                            )

                        if (
                            frequency_shift < 900 and fun_file_exists
                        ):  # frequency check added 2023-02-01
                            if True:
                                with secure_open(data_path_fun, "r", "capture") as f:
                                    csv_headers_fun = next(f)

                                    if isinstance(csv_headers_fun, bytes):
                                        csv_headers_fun = csv_headers_fun.decode()

                                    if "Ambient" in csv_headers_fun:
                                        csv_cols_fun = (2, 4, 6, 7)
                                    else:
                                        csv_cols_fun = (2, 3, 5, 6)

                                    data_fun = loadtxt(
                                        f.readlines(),
                                        delimiter=",",
                                        skiprows=0,
                                        usecols=csv_cols_fun,
                                    )

                            self.update(status_label)

                            relative_time_fun = data_fun[:, 0]
                            temperature_fun = data_fun[:, 1]
                            resonance_frequency_fun = data_fun[:, 2]
                            dissipation_fun = data_fun[:, 3]

                            self.update(status_label)

                            Log.i("Analyzing fundamental frequency dataset...")
                            times_fun = []
                            for i in range(len(all_times)):
                                t_fun = 0
                                try:
                                    t_fun = (
                                        next(
                                            x
                                            for x, t in enumerate(relative_time_fun)
                                            if t >= xs[all_times[i]] - xs[0]
                                        )
                                        - 1
                                    )
                                except StopIteration:
                                    Log.e(
                                        f"Failed to locate POI_{i} @ timestamp {xs[all_times[i]] - xs[0]} from fundamental dataset. Attempting to proceed with index 0..."
                                    )
                                Log.d(
                                    f"time[{i}] must be >= {xs[all_times[i]] - xs[0]}"
                                )
                                Log.d(
                                    f"time[{i}] = {relative_time_fun[t_fun]}, index {t_fun}"
                                )
                                times_fun.append(t_fun)
                            ys_freq_fun = (
                                np.average(
                                    resonance_frequency_fun[0 : times_fun[FILL_IDX]]
                                )
                                - resonance_frequency_fun
                            )
                            high_shear_5x = 5e6
                            xp = relative_time_fun
                            fp = ys_freq_fun
                            # absolute time of 15MHz start idx
                            t0 = xs[all_times[FILL_IDX]] - xs[0]
                            # absolute time of 15MHz blip1 idx
                            t2 = xs[all_times[BLIP1_IDX]] - xs[0]
                            f0 = np.interp(t0, xp, fp)
                            d0 = dissipation_fun[10]
                            f2 = np.interp(t2, xp, fp)
                            d2 = dissipation_fun[times_fun[BLIP1_IDX]]
                            Log.d(f"fun values to interpolate: [{t0}, {t2}]")
                            Log.d(f"{0}: ({xp[0]}, {fp[0]})")
                            Log.d("...")
                            for i in range(len(xp)):
                                if xp[i - 1] <= t0 and xp[i] >= t0:
                                    Log.d(f"{i-1}: ({xp[i-1]}, {fp[i-1]})")
                                    Log.d(f"## INTERP t0 HERE: ({t0}, {f0})")
                                    Log.d(f"{i+1}: ({xp[i+1]}, {fp[i+1]})")
                                    Log.d("...")
                                if xp[i - 1] <= t2 and xp[i] >= t2:
                                    Log.d(f"{i-1}: ({xp[i-1]}, {fp[i-1]})")
                                    Log.d(f"## INTERP t2 HERE: ({t2}, {f2})")
                                    Log.d(f"{i+1}: ({xp[i+1]}, {fp[i+1]})")
                                    Log.d("...")
                                # Log.d(f"{i}: ({xp[i]}, {fp[i]})")
                            # ending 'i' from last 'for' loop
                            Log.d(f"{i}: ({xp[i]}, {fp[i]})")
                            Log.i(f"f0 = {f0:2.2f} Hz")
                            Log.i(f"f2 = {f2:2.2f} Hz")
                            Log.i(f"f2-f0 = {f2-f0} Hz")
                            if f2 - f0 > float(
                                Constants.get_batch_param(batch, "freq_delta_5MHz")
                            ):
                                freq_factor_5MHz = float(
                                    Constants.get_batch_param(batch, "freq_factor_5MHz")
                                )
                                high_shear_5y = (
                                    ((f2 - f0) * freq_factor_5MHz) ** 2
                                ) / DENSITY
                                Log.i(
                                    f"5MHz High shear = ((f2-f0) * {freq_factor_5MHz})^2 / {DENSITY} = {high_shear_5y:2.2f} cP"
                                )
                            else:
                                diss_factor1_5MHz = float(
                                    Constants.get_batch_param(
                                        batch, "diss_factor1_5MHz"
                                    )
                                )
                                diss_factor2_5MHz = float(
                                    Constants.get_batch_param(
                                        batch, "diss_factor2_5MHz"
                                    )
                                )
                                high_shear_5y = (
                                    ((d2 - d0) * diss_factor1_5MHz - diss_factor2_5MHz)
                                    ** 2
                                ) / DENSITY
                                Log.i(f"d0 = {d0:1.4E}")
                                Log.i(f"d2 = {d2:1.4E}")
                                Log.i(f"d2-d0 = {d2-d0:1.4E}")
                                Log.i(
                                    f"5MHz High shear = ((d2-d0) * {diss_factor1_5MHz}-{diss_factor2_5MHz})^2 / {DENSITY} = {high_shear_5y:2.2f} cP"
                                )
                            high_shear_5x = self.correctHighShear(
                                high_shear_5x, high_shear_5y
                            )
                            ax7.plot(high_shear_5x, high_shear_5y, "bd")
                            ax7.errorbar(
                                high_shear_5x,
                                high_shear_5y,
                                0.30 * high_shear_5y,
                                fmt="b.",
                                ecolor="blue",
                                capsize=3,
                            )
                        else:
                            Log.w(
                                "5 MHz high-shear calculation not available from dataset."
                            )
                            if not fun_file_exists:
                                Log.w(
                                    "The 5 MHz mode does not exist in the dataset for this captured run."
                                )
                            else:
                                Log.w(
                                    "The frequency shift of the initial fill region is too small (<900 Hz) for high-shear calculation accuracy."
                                )
                    else:
                        Log.w(
                            "5 MHz high-shear calculation not available from dataset."
                        )
                        Log.w(
                            "15 MHz high-shear calculation not available from dataset."
                        )

                        if not frequency_shift < freq_limit:
                            Log.w("Reason: Frequency shift limit exceeded.")
                            Log.d(
                                f"Detail: Must be less than {freq_limit}. Actual: {frequency_shift:2.2f}."
                            )

                        if not ratio < ratio_limit:
                            Log.w("Reason: Ratio threshold limit exceeded.")
                            Log.d(
                                f"Detail: Must be less than {ratio_limit}. Actual: {ratio:2.2f}."
                            )
                else:
                    Log.w("5 MHz high-shear calculation not available from dataset.")
                    Log.w("15 MHz high-shear calculation not available from dataset.")

                    Log.w(
                        "Too few valid time points are available in Figure 2 for any high-shear calculation accuracy."
                    )
                    Log.w(
                        "See Figure 2 to check if any of these points is being dropped due to time delta not being 2x last."
                    )
                    Log.w(
                        "If so, please adjust the Precise Fill Points for this run accordingly and try this analysis again."
                    )

                self.update(status_label)

                # viscosity = ST*np.cos(np.radians(CA))*all_time*Constants.channel_thickness/6/(all_pos**2)*1e3*(3*(n+1)/(2*n+1))
                # viscosity = viscosity * 1000

                # viscosity_2 = ST*np.cos(np.radians(CA))*line1_x*Constants.channel_thickness/6/(line1_curve**2)*1e3*(3*(n+1)/(2*n+1))
                # viscosity_2 = viscosity_2 * 1000

                # keep_ids = reject_outliers(viscosity, 11.)
                # out_shear_rate = shear_rate[~keep_ids]
                # out_viscosity = viscosity[~keep_ids]
                in_shear_rate = shear_rate  # [keep_ids]
                in_viscosity = viscosity  # [keep_ids]
                in_temp = all_temp
                # outliers = np.where(keep_ids == False)
                # Log.d(f"in_visc = {viscosity}")
                # Log.d(f"outliers = {outliers}")

                self.update(status_label)

                if len(in_shear_rate) == 0 or len(in_viscosity) == 0:
                    in_shear_rate = shear_rate
                    in_viscosity = viscosity
                    in_temp = all_temp
                    Log.w(
                        "WARN: Initial fill region contains nothing but outlier. Attempting to continue with outliers."
                    )
                    Log.w("Please check the first 2 POIs for accuracy.")

                # remove NANs from datasets
                to_remove = np.isnan(in_shear_rate)
                to_remove |= np.isnan(in_viscosity)
                to_remove |= np.isinf(in_shear_rate)
                to_remove |= np.isinf(in_viscosity)
                in_shear_rate = in_shear_rate[~to_remove]
                in_viscosity = in_viscosity[~to_remove]
                in_temp = in_temp[~to_remove]

                self.update(status_label)

                if len(in_shear_rate) == 0 or len(in_viscosity) == 0:
                    in_shear_rate = shear_rate
                    in_viscosity = viscosity
                    in_temp = all_temp
                    Log.w(
                        "WARN: Initial fill region contains nothing but inf/nan. Attempting to continue with outliers."
                    )
                    Log.w("Please check the first 2 POIs for accuracy.")

                viscosity_at_1p15 = viscosity[-len(distances)]

                # Only do this check on the final time through the loop
                # Either: second loop -or- there won't be a second loop
                if self.FIRST_LOOP == False or BIOFORMULATION == False:
                    # PURPOSE: Hide 60% and/or 80% points when trending outside +/- 5% of POI2 and POI4
                    # NOTE: Historically, this used to be +/- 10%, but was changed with issue #314.
                    try:
                        if initial_fill_only:
                            raise StopIteration("Initial fill only in this dataset.")
                        normal_idxs = []
                        percent_pts = {}
                        for i in idx_of_normal_pts_to_retain:
                            if i in times:
                                normal_idxs.append(-len(distances) + times.index(i))
                            else:
                                Log.w(
                                    f"Index for {i} in `times` cannot be found in list. Skipping point"
                                )
                        if len(normal_idxs) == 0:
                            raise Exception("Empty list cannot be reduced further.")
                        idx0 = np.min(normal_idxs) - 1  # POI2
                        idx1 = np.max(normal_idxs) + 1  # POI4
                        # avg_viscosity = np.average(
                        #     [in_viscosity[idx0], in_viscosity[idx3]])
                        # std_viscosity = np.std(
                        #     np.delete(in_viscosity, [idx1, idx2])
                        # )  # all of in_viscosity, just not 2 points
                        min_visc = 0.95 * min(viscosity[idx0], viscosity[idx1])
                        max_visc = 1.05 * max(viscosity[idx0], viscosity[idx1])
                        Log.i(
                            f"Expected normal viscosity range = (min = {min_visc}, max = {max_visc})"
                        )
                        # Log.d("Indices 0-3 are:", [idx0, idx1, idx2, idx3])
                        for x, i in enumerate(normal_idxs):
                            pt = "60%" if x == 0 else "80%"
                            percent_pts[pt] = (in_shear_rate[i], in_viscosity[i])
                            if min_visc <= viscosity[i] <= max_visc:
                                continue
                            Log.w(
                                f"Removed {pt} point '{viscosity[i]}' for being outside the standard deviation of expected viscosity."
                            )
                            flag_warn = False
                            arrays_to_check = [
                                in_shear_rate,
                                in_viscosity,
                                in_temp,
                                viscosity,
                                shear_rate,
                                fill_visc,
                                fill_shear,
                                distances,
                            ]
                            if any(len(arr) < abs(i) for arr in arrays_to_check):
                                Log.w(
                                    "Unable to remove outlier consistently; leaving dataset unchanged."
                                )
                                continue
                            if len(in_shear_rate) >= abs(i):
                                in_shear_rate = np.delete(in_shear_rate, i)
                            else:
                                flag_warn = True
                            if len(in_viscosity) >= abs(i):
                                in_viscosity = np.delete(in_viscosity, i)
                            else:
                                flag_warn = True
                            if len(in_temp) >= abs(i):
                                in_temp = np.delete(in_temp, i)
                            else:
                                flag_warn = True
                            if len(viscosity) >= abs(i):
                                viscosity = np.delete(viscosity, i)
                            else:
                                flag_warn = True
                            if len(shear_rate) >= abs(i):
                                shear_rate = np.delete(shear_rate, i)
                            else:
                                flag_warn = True
                            if len(fill_visc) >= abs(i):
                                fill_visc = np.delete(fill_visc, i)
                            else:
                                flag_warn = True
                            if len(fill_shear) >= abs(i):
                                fill_shear = np.delete(fill_shear, i)
                            else:
                                flag_warn = True
                            if len(distances) >= abs(i):
                                distances = np.delete(distances, i)
                            else:
                                flag_warn = True
                            if flag_warn:
                                Log.w(
                                    "WARNING: Unable to remove all outliers from the dataset."
                                )
                    except StopIteration:
                        Log.w(
                            "Skipped initial fill trendline comparison for initial fill only dataset."
                        )
                    except Exception as e:
                        Log.e("ERROR:", e)
                        Log.e(
                            "Unable to remove outliers from the dataset prior to plotting."
                        )

                else:
                    Log.d(
                        "Skipping hide checks for 60% and/or 80% points on first pass."
                    )

                self.update(status_label)

                # np.linspace(lin_shear_rate[0], lin_shear_rate[-1]) # default: 50 points
                fit_shear = fill_shear
                fit_visc = (
                    # cube_fit(fit_shear) # plot this one, evenly spaced points
                    fill_visc
                )
                lin_viscosity = fill_visc

                debug = False
                if debug:
                    raw_shear = in_shear_rate[0 : -len(distances)]
                    raw_visc = in_viscosity[0 : -len(distances)]
                    import matplotlib.pyplot as plt

                    fig_dbg = plt.figure(figsize=(12, 9))
                    ax_dbg = fig_dbg.add_subplot(111)
                    # ax_dbg.scatter(raw_shear_out, raw_visc_out, color="red", marker="x")
                    ax_dbg.scatter(raw_shear, raw_visc, color="blue", marker=".")
                    ax_dbg.plot(fit_shear, fit_visc, color="black", marker=",")
                    fig_dbg.show()

                self.update(status_label)

                # ax7.annotate("START", (shear_rate[0],viscosity[0]),
                #    textcoords="offset points", xytext=(0,-15), ha='center')
                # ax7.plot(out_shear_rate, out_viscosity, 'rx')
                # ax7.plot(shear_rate, viscosity, 'r:')

                ### BANDAID #3 ###
                # PURPOSE: Hide initial fill points when trending in the wrong direction of high-shear
                enable_bandaid_3 = True
                # NOTE: This was only enabled for production builds, not dev/nightly builds
                #       As of issue #314 (2026-03-19): Band-Aid is enabled in all contexts.
                # if "_dev" in Constants.app_version or "_nightly" in Constants.app_version:
                #    enable_bandaid_3 = False
                hide_initial_fill = False  # if disabled, never force hide initial fill
                remove_initial_fill = False

                # New trendline variable for smoothing the initial fill small blue diamond points
                try:
                    sm_x = in_viscosity[: -len(distances)]
                    sm_wl = len(in_viscosity) - len(distances)
                    if len(sm_x) == 0:
                        raise ValueError("No initial fill points present in dataset.")
                    if sm_wl <= 1:
                        raise ValueError(
                            "Too few points for smoothing: `wl` must be greater than `polyorder`."
                        )
                    sm_trendline = savgol_filter(sm_x, sm_wl, 1)
                except (ValueError, IndexError) as e:
                    Log.e(
                        "Failed to generate initial fill region trendline. Skipping initial fill region analysis."
                    )
                    Log.d(f"Error Details: {e}")
                    hide_initial_fill = True

                point_factor_limit = 0.25
                if point_factor_limit < 0 or point_factor_limit > 1:
                    Log.e(
                        f"Invalid 'point_factor_limit' set: {point_factor_limit:2.2f} (Must be between zero and one)"
                    )
                    Log.e(
                        "Disabling initial fill limit check due to invalid parameter specified: 'point_factor_limit'"
                    )
                    enable_bandaid_3 = False

                # Checking for bandaid #3 moved ~100 lines lower to accommodate USE_NEW_FILL_METHOD
                ##################

                ### BANDAID #4 ###
                # PURPOSE: Hide 60% and/or 80% points when trending in the wrong direction surrounding POI2 and POI4
                # enable_bandaid_4 = True
                # if enable_bandaid_4:
                #     for i in idx_of_normal_pts_to_retain:
                #         try:
                #             idx = times.index(i)
                #             Log.d(
                #                 f"Removing index {idx} from distances with value {distances[idx]}."
                #             )
                #             distances = np.delete(distances, idx)
                #             Log.d(f"Removing index {idx} from times with value {i}.")
                #             times.remove(i)
                #         except Exception as e:
                #             Log.e("Error removing midpoint from dataset:", str(e))
                ##################

                if initial_fill[-1] >= 90 and not hide_initial_fill:
                    # Truncate the initial fill region to just a few evenly spaced points
                    # mlen = int(np.floor((len(in_shear_rate) - len(distances)) / 5))
                    # See issue #256 for details on why use dynamic number of fill points
                    min_fill_pts = 3
                    max_fill_pts = 8
                    target_num_pts = 10
                    num_fill_pts = max(
                        min_fill_pts, min(max_fill_pts, target_num_pts - len(distances))
                    )
                    shear_at_fill_start = in_shear_rate[0]
                    shear_at_fill_end = in_shear_rate[-len(distances) - 1]
                    shear_points = np.geomspace(  # like `linspace` but for log10
                        shear_at_fill_end, shear_at_fill_start, num_fill_pts
                    )
                    local_shear = []
                    local_visc = []
                    local_linv = []
                    local_temp = []
                    last_idx = -1
                    # skip first point, reverse order
                    for pt in shear_points[1:][::-1]:
                        try:
                            idx = next(
                                x for x, y in enumerate(in_shear_rate) if y <= pt
                            )
                        except StopIteration:
                            Log.e(
                                f"Failed to find index for shear point {pt:2.2f}. Cannot plot this index."
                            )
                            continue

                        if USE_NEW_FILL_METHOD:
                            # NEW METHOD:
                            if last_idx == -1:
                                mv = fill_pos[idx] / fill_time[idx]
                                mp = fill_pos[idx] / 2
                            else:
                                mv = (fill_pos[idx] - fill_pos[last_idx]) / (
                                    fill_time[idx] - fill_time[last_idx]
                                )
                                mp = (fill_pos[idx] + fill_pos[last_idx]) / 2

                            mid_visc = (
                                ST
                                * np.cos(np.radians(CA))
                                * Constants.channel_thickness
                                * 1e6
                                / ((mp * mv * 6) * (2 / 3 + 1 / 3 / n))
                            )
                            mid_shear = (
                                6
                                * mv
                                / Constants.channel_thickness
                                * (2 / 3 + 1 / 3 / n)
                                * 1e-3
                            )

                            # Use to show the old positions:
                            # ax7.scatter(
                            #     in_shear_rate[idx],
                            #     sm_trendline[idx],
                            #     marker="d",
                            #     s=15,
                            #     c="red",
                            # )

                            # See issue #436: Allowing this to proceed uninterrupted would add a NAN value to output data
                            if last_idx == idx:
                                Log.e(
                                    f"Failed to plot index {idx} for shear point {pt:2.2f}. Already plotted {in_shear_rate[idx]:2.2f}."
                                )
                                continue

                            # See issue #436: Add extra safety guards to protect against adding NAN values in arrays
                            if not np.isfinite(mid_visc):
                                Log.e(
                                    f"Failed to plot index {idx} for shear point {pt:2.2f}. Calculated viscosity is not finite."
                                )
                                continue
                            if not np.isfinite(mid_shear):
                                Log.e(
                                    f"Failed to plot index {idx} for shear point {pt:2.2f}. Calculated mid_shear is not finite."
                                )
                                continue

                            sm_trendline[idx] = mid_visc
                            in_shear_rate[idx] = mid_shear
                            last_idx = idx

                        local_shear.append(in_shear_rate[idx])
                        local_visc.append(sm_trendline[idx])
                        local_linv.append(lin_viscosity[idx])
                        local_temp.append(in_temp[idx])

                    if enable_bandaid_3 and high_shear_15x:
                        P1_value = in_viscosity[
                            -len(distances)
                        ]  # end of fill point (1st big diamond left of small diamonds)
                        P2_value = (
                            high_shear_15y  # exists only if high_Shear_15x is not zero
                        )
                        lower_factor = 1 - point_factor_limit
                        upper_factor = 1 + point_factor_limit
                        min_fit_end = min(P1_value, P2_value) * lower_factor
                        max_fit_end = max(P1_value, P2_value) * upper_factor
                        local_visc_array = np.array(local_visc)
                        Log.d(f"P1 value (End of Initial Fill) is: {P1_value:2.2f}")
                        Log.d(f"P2 value (High-Shear) is: {P2_value:2.2f}")
                        Log.d(
                            f"Point Factor Limit for Initial Fill is: {point_factor_limit:2.2f}x"
                        )
                        Log.d(
                            f"Trendline must be within range from {min_fit_end:2.2f} to {max_fit_end:2.2f}"
                        )
                        Log.d(
                            f"Initial Fill Trendline ranges from {local_visc_array.min():2.2f} to {local_visc_array.max():2.2f}"
                        )
                        if (
                            min_fit_end > local_visc_array.min()
                            or max_fit_end < local_visc_array.max()
                        ):  # Trendline is outside the allowable range
                            Log.w(
                                f"Dropping initial fill region due to being outside of the accepted limits (see Debug for more info)"
                            )
                            remove_initial_fill = True
                    if not remove_initial_fill:
                        ax7.scatter(
                            local_shear,
                            local_visc,
                            marker="d",
                            s=15,
                            c="blue",
                        )
                    for idx in range(len(distances)):
                        local_shear.append(in_shear_rate[-len(distances) + idx])
                        local_visc.append(in_viscosity[-len(distances) + idx])
                        # local_linv.append(lin_viscosity[-len(distances)+idx])
                        local_temp.append(in_temp[-len(distances) + idx])
                    in_shear_rate = local_shear
                    in_viscosity = local_visc
                    lin_viscosity = local_linv
                    in_temp = local_temp
                    # These plots are useful for debugging, but are not usually shown:
                    # ax7.scatter(
                    #     in_shear_rate, in_viscosity, marker="d", s=1, c="blue"
                    # )
                    # ax7.plot(in_shear_rate[:-len(distances)], sm_trendline,
                    #          color="black", marker=",")
                    # ax7.plot(fit_shear, fit_visc, color="black", marker=",")
                    # for hh in range(1, 5):
                    #     xp = np.average(
                    #         in_shear_rate[hh * mlen: (hh + 1) * mlen - 1])
                    #     yp = np.average(
                    #         in_viscosity[hh * mlen: (hh + 1) * mlen - 1])
                    #     stdev = np.std(
                    #         in_viscosity[hh * mlen: (hh + 1) * mlen - 1])
                    #     # ax7.plot(xp, yp, 'b.')
                    #     ax7.errorbar(xp, yp, stdev, fmt="b.",
                    #                  ecolor="blue", capsize=3)
                elif not initial_fill_only:
                    # Remove initial fill points from output table later
                    remove_initial_fill = True

                self.update(status_label)

                avg_viscosity = np.average(in_viscosity)
                std_viscosity = np.std(in_viscosity)
                # lin_viscosity = np.flip(lin_viscosity)
                for i in range(-len(distances), 0):
                    if initial_fill_only:
                        break  # skip
                    percent_error = (
                        abs(
                            (viscosity[i] - viscosity[-len(distances)])
                            / viscosity[-len(distances)]
                        )
                        * 100
                    )
                    Log.d(f"Percent error for calculated viscosity is: {percent_error}")
                    if percent_error < 20.0:
                        # show bigly if it's not an outlier
                        ax7.plot(shear_rate[i], viscosity[i], "bd")
                    else:
                        ax7.plot(
                            shear_rate[i], viscosity[i], "bd"
                        )  # show bigly even if it is (for now)

                    if lin_viscosity[-1] == viscosity[i] and i == -len(distances):
                        continue  # skip adding the first viscosity point if it is a duplicate
                    lin_viscosity = np.append(lin_viscosity, viscosity[i])
                if len(lin_viscosity) == len(in_shear_rate) - 1:
                    # re-add the skipped viscosity point if the lengths do not match
                    lin_viscosity = np.insert(
                        lin_viscosity, -len(distances), viscosity[-len(distances)]
                    )

                if remove_initial_fill:
                    # Remove initial fill points from output table
                    in_shear_rate = in_shear_rate[-len(distances) :]
                    in_viscosity = in_viscosity[-len(distances) :]
                    lin_viscosity = lin_viscosity[-len(distances) :]
                    in_temp = in_temp[-len(distances) :]

                if initial_fill_only:
                    # Only show initial fill points in output table
                    in_shear_rate = in_shear_rate[: -len(distances)]
                    in_viscosity = in_viscosity[: -len(distances)]
                    lin_viscosity = lin_viscosity[: -len(distances)]
                    in_temp = in_temp[: -len(distances)]

                in_shear_rate = np.flip(in_shear_rate)
                in_viscosity = np.flip(in_viscosity)
                lin_viscosity = np.flip(lin_viscosity)
                in_temp = np.flip(in_temp)
                if high_shear_5x != 0:
                    in_shear_rate = np.append(in_shear_rate, high_shear_5x)
                    in_viscosity = np.append(in_viscosity, high_shear_5y)
                    lin_viscosity = np.append(lin_viscosity, high_shear_5y)
                    in_temp = np.append(in_temp, avg_temp)
                if high_shear_15x != 0:
                    in_shear_rate = np.append(in_shear_rate, high_shear_15x)
                    in_viscosity = np.append(in_viscosity, high_shear_15y)
                    lin_viscosity = np.append(lin_viscosity, high_shear_15y)
                    in_temp = np.append(in_temp, avg_temp)

                self.update(status_label)

                ax7.set_title(f"Shear-rate vs. Viscosity: {data_title}")
                ax7.set_xlabel("Shear-rate (s⁻¹)")
                ax7.set_ylabel("Viscosity (cP)")
                lower_limit = np.amin(in_viscosity) / 1.5
                power = 1
                while power > -5:
                    if lower_limit > 10**power:
                        lower_limit = 10**power
                        break
                    power -= 1
                upper_limit = np.amax(in_viscosity) * 1.5
                power = 0
                while power < 5:
                    if upper_limit < 10**power:
                        upper_limit = 10**power
                        break
                    power += 1
                if lower_limit >= upper_limit:
                    Log.w(
                        "Limits were auto-calculated but are in an invalid range! Using ylim [0, 1000]."
                    )
                    ax7.set_ylim([0, 1000])
                elif np.isfinite(lower_limit) and np.isfinite(upper_limit):
                    Log.d(
                        f"Auto-calculated y-range limits for Figure 4 are: [{lower_limit}, {upper_limit}]"
                    )
                    ax7.set_ylim([lower_limit, upper_limit])
                else:
                    Log.w(
                        "Limits were auto-calculated but were not finite values! Using ylim [0, 1000]."
                    )
                    ax7.set_ylim([0, 1000])

                ax7.set_xscale("log")
                ax7.set_yscale("log")

                # redraw canvas on figure set (non-interactive mode)
                ax7.figure.canvas.draw()

                self.update(status_label)

                err_viscosity = []
                str_viscosity = []
                for i in range(len(in_shear_rate)):
                    err_viscosity.append(in_viscosity[i] * 0.10)
                    str_viscosity.append(
                        f"{in_viscosity[i]:2.2f} \u00b1 {err_viscosity[i]:2.2f}"
                    )  # plus-or-minus = \u00b1

                # On multiplex systems, all `in_temp` will be NaN
                # NOTE: Move this check to before marking "*...*" error cells
                real_temps = [x for x in in_temp if ~np.isnan(x)]

                # Annotate average viscosity and standard deviation on plot and in output CSV
                if len(log_velocity_46) == len(distances):  # not checked
                    Log.w(
                        "WARNING: Initial fill values are not considered to be reliably accurate for this run."
                    )
                    Log.w(
                        "Initial fill values are marked as 'light red' in the tabular data for reference only."
                    )

                    in_shear_rate = np.array(in_shear_rate, dtype=str)
                    in_viscosity = np.array(in_viscosity, dtype=str)
                    # str_viscosity = np.array(str_viscosity, dtype=str) # NOTE: Numpy doesn't handle unicode chars in array strings
                    in_temp = np.array(in_temp, dtype=str)

                    pts_to_modify = range(len(distances), len(in_shear_rate))
                    for i in range(len(in_shear_rate)):
                        is_error_cell = i in pts_to_modify
                        if in_shear_rate[i] in [str(5e6), str(15e6)]:
                            is_error_cell = False

                        if is_error_cell:
                            # Log.i(f"Converting {in_shear_rate[i]}")
                            # Log.i(f"into *{in_shear_rate[i]:2.2f}*")
                            in_shear_rate[i] = f"*{float(in_shear_rate[i]):2.2f}*"
                            in_viscosity[i] = f"*{float(in_viscosity[i]):2.2f}*"
                            str_viscosity[i] = f"*{str_viscosity[i]}*"
                            in_temp[i] = f"*{float(in_temp[i]):2.2f}*"
                        else:
                            in_shear_rate[i] = f"{float(in_shear_rate[i]):2.2f}"
                            in_viscosity[i] = f"{float(in_viscosity[i]):2.2f}"
                            # str_viscosity[i] = f"{str_viscosity[i]}"
                            in_temp[i] = f"{float(in_temp[i]):2.2f}"

                    # BUG: The data type started as np.ndarray before this block
                    #      so leave it as a numpy array type object for now...
                    #      it will be appropriately cast to a `list` later on.
                    # in_shear_rate = in_shear_rate.tolist()
                    # in_viscosity = in_viscosity.tolist()
                    # # str_viscosity = str_viscosity.tolist()
                    # in_temp = in_temp.tolist()

                # add data to table view of results
                data = {
                    "Shear Rate (s⁻¹)": in_shear_rate,
                    "Raw Viscosity (cP)": in_viscosity,
                    "Avg Viscosity (cP)": str_viscosity,
                    "Temperature (C)": in_temp,
                }
                rows = len(in_shear_rate)
                cols = len(data)

                # Store to global for hover/pick actions
                self.last_shear_rates = in_shear_rate
                self.last_distances = distances

                # On multiplex systems, all `in_temp` will be NaN
                if len(real_temps) == 0:
                    Log.w(
                        "Hiding \"Temperature (C)\" column, as all temperature values are 'nan'."
                    )
                    data.pop("Temperature (C)")
                    cols -= 1
                # data, rows, cols = [{"col1": ["Hello", "This"], "col2": ["World", "Is"], "col3": ["Foo", "A"], "col4": ["Bar", "Test"]}, 2, 4]

                self.update(status_label)

                # Create all result objects
                summary_text = "Summary text not set."
                plot_text = "Plot text not set."
                res_shear_rate = []
                res_viscosity = []
                res_percent_err = []
                res_temp = []
                res_n_coeff = []

                try:

                    if True:
                        # Highly non-Newtonian or Newtonian: use interpolated value at 1000 s⁻¹
                        # Interpolate across the entire dataset from POI1 (start-of-fill) to POI6 (ch3)
                        # excluding the 60% and 80% points from the initial fill region (if present)
                        shear_interp = 1000
                        in_shear_san_60_80: list = (
                            in_shear_rate
                            if type(in_shear_rate) is list
                            else in_shear_rate.tolist()
                        )
                        in_visco_san_60_80: list = (
                            in_viscosity
                            if type(in_viscosity) is list
                            else in_viscosity.tolist()
                        )
                        # Special case: remove asterisk ("*[xx.xx]*") data before casting to float
                        in_shear_san_60_80 = [
                            float(str(val))
                            for val in in_shear_san_60_80
                            if "*" not in str(val)
                        ]
                        in_visco_san_60_80 = [
                            float(str(val))
                            for val in in_visco_san_60_80
                            if "*" not in str(val)
                        ]
                        # Remove 60% and 80% points from data for interpolation
                        if "percent_pts" in locals():
                            for shear, visco in percent_pts.values():
                                if shear in in_shear_san_60_80:
                                    in_shear_san_60_80.remove(shear)
                                if visco in in_visco_san_60_80:
                                    in_visco_san_60_80.remove(visco)
                        interp_func = interp1d(
                            in_shear_san_60_80,
                            in_visco_san_60_80,
                            fill_value="extrapolate",
                        )
                        visc_interp = abs(float(interp_func(shear_interp)))
                        i_l, i_r = next(
                            (
                                (i - 1, i)
                                for i, s in enumerate(in_shear_san_60_80)
                                if s > shear_interp
                            ),
                            (-1, len(in_shear_san_60_80)),
                        )
                        if i_l == -1 or i_r == len(in_shear_san_60_80):
                            # indicate 10% error when extrapolating beyond left or right of the shear array
                            visc_error = visc_interp / 10
                        else:
                            # indicate half of absolute difference for left/right points when interpolating
                            visc_error = (
                                np.abs(
                                    in_visco_san_60_80[i_l] - in_visco_san_60_80[i_r]
                                )
                                / 2
                            )

                        summary_text = "Interpolated viscosity is {:2.2f} \u00b1 {:2.2f} cP for shear rate {:2.0f} s⁻¹.".format(
                            visc_interp, visc_error, shear_interp
                        )
                        plot_text = "{:2.2f} \u00b1 {:2.2f} cP @ {:2.0f} s⁻¹".format(
                            visc_interp, visc_error, shear_interp
                        )

                        res_shear_rate.append(f"{shear_interp:2.2f}")
                        res_viscosity.append(visc_interp)
                        res_percent_err.append(visc_error)
                        res_temp.append(avg_temp)
                        res_n_coeff.append(n)

                    if abs(n - 1.0) <= Constants.shear_interp_threshold:
                        # Nearly Newtonian: use current average method
                        # Calculate the average viscosity and standard deviation from POI2 (end-of-fill) to POI6 (ch3)
                        # Special case: remove asterisk ("*[xx.xx]*") data before casting to float
                        in_shear_local = [
                            float(str(val))
                            for val in in_shear_rate
                            if "*" not in str(val)
                        ]
                        in_visco_local = [
                            float(str(val))
                            for val in in_viscosity
                            if "*" not in str(val)
                        ]
                        values_to_average = len(distances)
                        # high_shear_counts = np.count_nonzero(
                        #     [high_shear_5x, high_shear_15x])
                        idx_start = 0
                        # keep within current arrays (handles extra high-shear rows appended at end)
                        idx_end = min(
                            len(in_shear_local) - 1,
                            len(in_visco_local) - 1,
                            max(2, values_to_average - 1),
                        )
                        # Make sure NOT to include high-shear(s) in average viscosity calculation
                        visc_subset = in_visco_local[idx_start : idx_end + 1]
                        if high_shear_15x != 0:
                            if high_shear_15y in visc_subset:
                                # assumes 15MHz is last in list
                                visc_subset = visc_subset[:-1]
                                idx_end -= 1
                        if high_shear_5x != 0:
                            if high_shear_5y in visc_subset:
                                # assumes 5MHz is last in list
                                visc_subset = visc_subset[:-1]
                                idx_end -= 1
                        # Calculate average +/- deviation from viscosity subset
                        visc_avg = np.average(visc_subset)
                        visc_std = np.std(visc_subset)
                        shear_min = in_shear_local[idx_start]
                        shear_max = in_shear_local[idx_end]

                        summary_text += "\nAverage viscosity is {:2.2f} \u00b1 {:2.2f} cP for shear rates {:2.0f} - {:2.0f} s⁻¹.".format(
                            visc_avg, visc_std, shear_min, shear_max
                        )
                        plot_text += "\n\n{:2.2f} \u00b1 {:2.2f} cP\n({:2.0f} - {:2.0f}) s⁻¹".format(
                            visc_avg, visc_std, shear_min, shear_max
                        )

                        res_shear_rate.append(f"{shear_min:2.2f}-{shear_max:2.2f}")
                        res_viscosity.append(visc_avg)
                        res_percent_err.append(visc_std)
                        res_temp.append(avg_temp)
                        res_n_coeff.append(n)

                    # Add optimally positioned label to plot data
                    self.plot_ax = ax7
                    self.plot_text = plot_text
                    self.place_text_avoiding_data()

                    # # Convert `in_shear_rate` to formatted strings
                    # for i in range(len(in_shear_rate)):
                    #     if type(in_shear_rate[i]) is not str:
                    #         in_shear_rate[i] = f"{in_shear_rate[i]:2.2f}"

                except Exception as e:
                    Log.e("Failed to calculate average viscosity summary.", str(e))

                if BIOFORMULATION and self.FIRST_LOOP:

                    if initial_fill_only:
                        A = in_viscosity[0]
                    elif len(res_viscosity) < 2:
                        A = in_viscosity[len(distances) - 1]
                    else:
                        A = res_viscosity[-1]
                    Log.d(f"Calculated 'A' = {A}")

                    C = float(xml_params.get("protein_concentration", 0.0))
                    Log.d(f"Calculated 'C' = {C}")

                    # Deprecated method (too complex):
                    # if A <= 5:
                    #     f_A = 1
                    # elif A < 20:
                    #     f_A = (-0.0111 * A) + 0.8335 + (1.11 / A)
                    # else:
                    #     f_A = 0.667
                    # Log.d(f"Calculated 'f({A:2.2f})' = {f_A}")
                    # if C <= 75:
                    #     g_C = 0
                    # elif C < 150:
                    #     g_C = (C - 75) / 75
                    # else:
                    #     g_C = 1
                    # Log.d(f"Calculated 'g({C:2.2f})' = {g_C}")
                    # CF_A_C = 1 - g_C * (1 - f_A)

                    # New simpler method (2026-11-05):
                    CF_A_C = (1 - (0.333 * min(C / 190, 1) *  min(A / 18, 1)))
                    Log.d(f"Calculated 'CF({A:2.2f}, {C:2.2f})' = {CF_A_C}")

                    ST *= CF_A_C  # adjust surface tension with correction factor
                    Log.d(f"Calculated 'ST' = {ST}")

                    continue  # proceed to send loop, recalculate
                else:
                    break  # skip second loop

            ### LOOP_BLOCK_STOP ###

            status_label = "Saving Results..."
            self.update(status_label)

            try:
                # Convert all output data to list type
                if type(in_shear_rate) is not list:
                    in_shear_rate = in_shear_rate.tolist()
                if type(in_viscosity) is not list:
                    in_viscosity = in_viscosity.tolist()
                if type(lin_viscosity) is not list:
                    lin_viscosity = lin_viscosity.tolist()
                if type(err_viscosity) is not list:
                    err_viscosity = err_viscosity.tolist()
                if type(in_temp) is not list:
                    in_temp = in_temp.tolist()

                # Convert all output lists from strings to floats (remove error cell indicators)
                out_shear_rate = [float(str(out).strip("*")) for out in in_shear_rate]
                out_viscosity_avg = [float(str(out).strip("*")) for out in in_viscosity]
                out_viscosity_err = [
                    float(str(out).strip("*")) for out in err_viscosity
                ]
                out_temp = [float(str(out).strip("*")) for out in in_temp]

                # export output data to csv
                export_path = data_path
                export_path = export_path.replace(".csv", Constants.export_file_format)
                export_path = export_path.replace("_fundamental", "")
                export_path = export_path.replace("_3rd", "")
                Log.i(f"Exporting analyze output to:\n\t{export_path}")
                np.savetxt(
                    export_path,
                    np.column_stack(
                        [
                            out_shear_rate,
                            out_viscosity_avg,
                            out_viscosity_avg,
                            out_viscosity_err,
                            out_temp,
                        ]
                    ),
                    fmt="%.2f",
                    delimiter=",",
                    header="shear_rate,viscosity_raw,viscosity_avg,percent_error,temperature",
                )
            except Exception as e:
                Log.e("Error generating output file: " + str(e))
                if not os.path.exists(export_path):
                    with open(export_path, "w") as f:
                        f.write(str(e))
                # raise e # Debug only!

            self.update(status_label)

            try:
                # Convert all result data to list type
                if type(res_shear_rate) is not list:
                    res_shear_rate = res_shear_rate.tolist()
                if type(res_viscosity) is not list:
                    res_viscosity = res_viscosity.tolist()
                if type(res_percent_err) is not list:
                    res_percent_err = res_percent_err.tolist()
                if type(res_temp) is not list:
                    res_temp = res_temp.tolist()
                if type(res_n_coeff) is not list:
                    res_n_coeff = res_n_coeffs_temp.tolist()

                # export result data to csv
                result_path = data_path
                result_path = result_path.replace(".csv", Constants.result_file_format)
                result_path = result_path.replace("_fundamental", "")
                result_path = result_path.replace("_3rd", "")
                Log.i(f"Exporting analyze result to:\n\t{result_path}")
                np.savetxt(
                    result_path,
                    np.column_stack(
                        [
                            # Force to object
                            np.asarray(res_shear_rate, dtype=object),
                            # Force to object
                            np.asarray(res_viscosity, dtype=object),
                            # Force to object
                            np.asarray(res_percent_err, dtype=object),
                            # Force to object
                            np.asarray(res_temp, dtype=object),
                            # Force to object
                            np.asarray(res_n_coeff, dtype=object),
                        ]
                    ),
                    # First column as string, rest as floats
                    fmt=["%s", "%.2f", "%.2f", "%.2f", "%.02f"],
                    delimiter=",",
                    header="shear_rate,viscosity_avg,percent_error,temperature_avg,n_coeff",
                )
            except Exception as e:
                Log.e("Error generating result file: " + str(e))
                if not os.path.exists(result_path):
                    with open(result_path, "w") as f:
                        f.write(str(e))
                # raise e # Debug only!

            self.update(status_label)

            # Add a footnote below and to the right side of the chart
            footnote = "Generated by {} {} ({}) at {}."
            for axis in [ax4, ax5, ax6, ax7]:
                axis.annotate(
                    footnote.format(
                        Constants.app_title,
                        Constants.app_version,
                        Constants.app_date,
                        strftime("%Y-%m-%d %I:%M:%S %p", localtime()),
                    ),
                    xy=(0.5, 1),
                    xycoords=("figure fraction", "figure pixels"),
                    ha="center",
                    va="bottom",
                    color="dimgray",
                    fontsize=8,
                )

            self.update(status_label)

            # def export_figures(fig1, fig2, fig3, fig4):
            # export figures to file
            Log.i("Saving figures to file...")
            # self.progress.emit(75, "Saving Results...")
            Log.i(f'Exporting Figure 1 to:\n\t{export_path.replace(".csv", "_1.pdf")}')
            fig.savefig(export_path.replace(".csv", "_1.pdf"))
            self.update(status_label)
            # self.progress.emit(80, "Saving Results...")
            Log.i(f'Exporting Figure 2 to:\n\t{export_path.replace(".csv", "_2.pdf")}')
            fig2.savefig(export_path.replace(".csv", "_2.pdf"))
            self.update(status_label)
            # self.progress.emit(85, "Saving Results...")
            Log.i(f'Exporting Figure 3 to:\n\t{export_path.replace(".csv", "_3.pdf")}')
            fig3.savefig(export_path.replace(".csv", "_3.pdf"))
            self.update(status_label)
            # self.progress.emit(90, "Saving Results...")
            Log.i(f'Exporting Figure 4 to:\n\t{export_path.replace(".csv", "_4.pdf")}')
            fig4.savefig(export_path.replace(".csv", "_4.pdf"))
            self.update(status_label)

            # Figures 1-3 are export-only (never embedded in the UI). pyplot keeps a
            # global reference to every figure created via plt.figure(), so unless they
            # are explicitly closed they accumulate across every Analyze press and the
            # process RSS grows without bound. Close them now that they are saved.
            # (fig4 is closed later, after its canvas is swapped out of the results view.)
            for _f in (fig, fig2, fig3):
                try:
                    plt.close(_f)
                except Exception:
                    pass

            enabled, error, expires = UserProfiles.checkDevMode()
            if enabled == False and (error == True or expires != ""):
                PopUp.warning(
                    self,
                    "Developer Mode Expired",
                    "Developer Mode has expired and these analysis results will now be encrypted.\n"
                    + 'An admin must renew or disable "Developer Mode" to suppress this warning.',
                )

            self.update(status_label)

            # Generate CAL file if dev mode is enabled, and not expired
            try:
                if enabled:

                    Log.i("Generating CAL file in output folder for manual analysis...")
                    cal_pts = np.array(
                        [
                            "start",
                            "fill",
                            "20%",
                            "40%",
                            "60%",
                            "80%",
                            "ch1",
                            "ch2",
                            "ch3",
                        ],
                        dtype=str,
                    )
                    cal_idxs = np.unique(
                        np.sort(
                            np.concatenate(
                                [
                                    [points_of_interest[0]],
                                    times,
                                    bad_times,
                                    idx_of_normal_pts_to_remove,
                                ]
                            )
                        ).astype(int)
                    )
                    while len(cal_idxs) < len(cal_pts):  # extend until at required size
                        cal_idxs = np.append(cal_idxs, na_val)
                    cal_times = np.array(np.round(xs[cal_idxs], 4), dtype=float)
                    cal_disss = np.array(
                        np.round(ys[cal_idxs] - ys[points_of_interest[0]], 4),
                        dtype=float,
                    )
                    cal_freqs = np.array(
                        np.round(ys_freq[cal_idxs] - ys_freq[points_of_interest[0]], 4),
                        dtype=float,
                    )
                    cal_notes = [
                        "Not Analyzed" if x in bad_times else "" for x in cal_idxs
                    ]

                    len_pts = len(cal_pts)
                    len_idxs = len(cal_idxs)
                    len_times = len(cal_times)
                    len_disss = len(cal_disss)
                    len_freqs = len(cal_freqs)
                    len_notes = len(cal_notes)

                    if (
                        len_pts
                        == len_idxs
                        == len_times
                        == len_disss
                        == len_freqs
                        == len_notes
                    ):
                        Log.d("CHECK PASS: CAL arrays are the same length!")
                    else:
                        Log.w(
                            "CHECK FAIL: CAL arrays are different lengths. Truncating to shortest one."
                        )
                        len_req = min(
                            len_pts,
                            len_idxs,
                            len_times,
                            len_disss,
                            len_freqs,
                            len_notes,
                        )
                        if len_pts != len_req:
                            Log.w(
                                f"Array `cal_pts` resized from {len_pts} to {len_req}"
                            )
                            cal_pts = cal_pts[:len_req]
                        if len_idxs != len_req:
                            Log.w(
                                f"Array `cal_idxs` resized from {len_idxs} to {len_req}"
                            )
                            cal_idxs = cal_idxs[:len_req]
                        if len_times != len_req:
                            Log.w(
                                f"Array `cal_times` resized from {len_times} to {len_req}"
                            )
                            cal_times = cal_times[:len_req]
                        if len_disss != len_req:
                            Log.w(
                                f"Array `cal_disss` resized from {len_disss} to {len_req}"
                            )
                            cal_disss = cal_disss[:len_req]
                        if len_freqs != len_req:
                            Log.w(
                                f"Array `cal_freqs` resized from {len_freqs} to {len_req}"
                            )
                            cal_freqs = cal_freqs[:len_req]
                        if len_notes != len_req:
                            Log.w(
                                f"Array `cal_notes` resized from {len_notes} to {len_req}"
                            )
                            cal_notes = cal_notes[:len_req]

                    cal_data = np.column_stack(
                        [cal_pts, cal_idxs, cal_times, cal_disss, cal_freqs, cal_notes]
                    )

                    np.savetxt(
                        cal_path,
                        cal_data,
                        delimiter=",",
                        fmt="%s",
                        header="Point,Index,Time,Diss,Freq,Notes",
                    )

                    Log.i("Successfully generated CAL file: " + cal_path)

            except Exception as e:
                Log.e("Error generating CAL file: " + str(e))
                if not os.path.exists(cal_path):
                    with open(cal_path, "w") as f:
                        f.write(str(e))
                # raise e # Debug only!

            self.update(status_label)

            # Move generated PDFs (and CSVs) to secure ZIP folder
            Log.i(f"Compressing exported files to ZIP...")
            QtCore.QCoreApplication.processEvents()

            num = 1
            fullpath = os.path.split(export_path)[0]
            folder = os.path.split(fullpath)[1]
            last_zn = None
            while True:
                zn = os.path.join(fullpath, f"analyze-{num}.zip")
                if os.path.exists(zn):
                    last_zn = zn
                    num += 1
                else:
                    break
            with pyzipper.AESZipFile(
                zn,
                "w",
                compression=pyzipper.ZIP_DEFLATED,
                allowZip64=True,
                encryption=pyzipper.WZ_AES,
            ) as zf:
                # Add a protected file to the zip archive
                friendly_name = f"{folder} ({dt.date.today()})"
                zf.comment = friendly_name.encode()  # run name
                if (
                    False and UserProfiles.count() > 0 and enabled == False
                ):  # NEVER do this (is this still CFR compliant?)
                    # create a protected archive
                    zf.setpassword(hashlib.sha256(zf.comment).hexdigest().encode())
                else:
                    zf.setencryption(None)
                    if enabled:
                        Log.w("Developer Mode is ENABLED - NOT encrypting ZIP file")

                copy_file = poi_path
                zf.write(copy_file, arcname=os.path.split(copy_file)[1])
                # os.remove(copy_file) # do not remove POIs file

                copy_file = result_path
                zf.write(copy_file, arcname=os.path.split(copy_file)[1])
                os.remove(copy_file)

                copy_file = export_path
                zf.write(copy_file, arcname=os.path.split(copy_file)[1])
                os.remove(copy_file)

                copy_file = export_path.replace(".csv", "_0.pdf")
                if os.path.exists(copy_file):  # Drop effect figure (optional)
                    zf.write(copy_file, arcname=os.path.split(copy_file)[1])
                    os.remove(copy_file)

                copy_file = export_path.replace(".csv", "_1.pdf")
                zf.write(copy_file, arcname=os.path.split(copy_file)[1])
                os.remove(copy_file)

                copy_file = export_path.replace(".csv", "_2.pdf")
                zf.write(copy_file, arcname=os.path.split(copy_file)[1])
                os.remove(copy_file)

                copy_file = export_path.replace(".csv", "_3.pdf")
                zf.write(copy_file, arcname=os.path.split(copy_file)[1])
                os.remove(copy_file)

                copy_file = export_path.replace(".csv", "_4.pdf")
                zf.write(copy_file, arcname=os.path.split(copy_file)[1])
                os.remove(copy_file)

                this_poi_csv_crc = str(hex(zf.getinfo(os.path.split(poi_path)[1]).CRC))
                this_out_csv_crc = str(
                    hex(zf.getinfo(os.path.split(export_path)[1]).CRC)
                )
                this_files_count = len(zf.namelist())

                Log.i(f"Compressed exported files to ZIP:\n\t{zn}")

            self.update(status_label)

            if last_zn != None and self.parent.option_remove_dups.isChecked():
                Log.d("Checking for duplicate analysis output file...")
                with pyzipper.AESZipFile(
                    last_zn,
                    "r",
                    compression=pyzipper.ZIP_DEFLATED,
                    allowZip64=True,
                    encryption=pyzipper.WZ_AES,
                ) as zf:
                    try:
                        last_poi_csv_crc = str(
                            hex(zf.getinfo(os.path.split(poi_path)[1]).CRC)
                        )
                        last_out_csv_crc = str(
                            hex(zf.getinfo(os.path.split(export_path)[1]).CRC)
                        )
                        last_files_count = len(zf.namelist())
                    except Exception as e:
                        Log.w(f"Error checking prior archive: {str(e)}")
                        last_poi_csv_crc = 0
                        last_out_csv_crc = 0
                        last_files_count = 0

                    Log.d(f"Last poi.csv CRC: {last_poi_csv_crc}")
                    Log.d(f"This poi.csv CRC: {this_poi_csv_crc}")
                    Log.d(f"Last out.csv CRC: {last_out_csv_crc}")
                    Log.d(f"This out.csv CRC: {this_out_csv_crc}")
                    Log.d(f"Last files count: {last_files_count}")
                    Log.d(f"This files count: {this_files_count}")

                    if (
                        last_poi_csv_crc == this_poi_csv_crc
                        and last_out_csv_crc == this_out_csv_crc
                        and last_files_count == this_files_count
                    ):
                        Log.w("Removing duplicate analysis output file.")
                        Log.w(f"See prior analyze output file:\n\t{last_zn}")
                        os.remove(zn)  # duplicate

            # self.progress.emit(99, "Showing Results...")
            status_label = "Showing Results..."
            self.update(status_label)
            Log.i("\tDONE!")
            # sub = threading.Thread(target=export_figures, args=(fig,fig2,fig3,fig4,))
            # sub.start()
            # sub.join()

            i = 0
            Log.d("Waiting for progressbar...")
            while (
                self.parent.progress_value_scanning and i < 300
            ):  # wait for progressBar to reach 99%
                i += 1
                QtCore.QCoreApplication.processEvents()

            Log.i("Showing results...")
            # sleep(1)

            self.parent.results_split.setEnabled(True)
            # self.parent.widget_h4.setStyleSheet("background-color: #ffk
            # Capture the outgoing results widgets before any `replaceWidget` call.
            # `replaceWidget()` reparents the old widget but does not destroy it.
            old_table = self.parent.results_split.widget(0)
            old_plot = self.parent.results_split.widget(1)
            try:
                # NOTE: Creation of `data`, `rows`, `cols`, `summary_text` and `plot_text` moved to section
                #       "Annotate average viscosity and standard deviation on plot and in output CSV" above

                # Add summary text to bottom of table data
                table_layout = QtWidgets.QVBoxLayout()
                tableWidgetWithFooter = QtWidgets.QWidget()
                tableWidgetWithFooter.setLayout(table_layout)
                tableWidget = TableView(data, rows, cols)
                # tableWidget.setStyleSheet("QScrollBar:vertical { width: 15px; }")
                # tableWidget.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
                table_layout.addWidget(tableWidget)
                tableLabel = QtWidgets.QLabel(summary_text)
                tableLabel.setStyleSheet(
                    "font-family: Roboto, Arial, Calibri, sans-serif; font-size: 12pt; font-weight: bold;"
                )
                tableLabel.setWordWrap(True)
                table_layout.addWidget(tableLabel)
                self.parent.results_split.replaceWidget(0, tableWidgetWithFooter)
                self.parent.results_split.setSizes(
                    self.parent.get_results_split_auto_sizes()
                )

            except Exception as e:
                Log.e("Failed to show average viscosity summary.", str(e))
                # Keep previously captured references so detached widgets
                # are still disposed below.
                if old_plot is None:
                    old_plot = self.parent.results_split.widget(1)

            # add figure to plot view of results
            sc = FigureCanvasQTAgg(fig4)
            mp_toolbar = NavigationToolbar(sc, self.parent)
            mp_layout = QtWidgets.QVBoxLayout()
            mp_layout.addWidget(mp_toolbar)
            mp_layout.addWidget(sc)
            plotWidget = QtWidgets.QWidget()
            plotWidget.setLayout(mp_layout)
            self.parent.results_split.replaceWidget(1, plotWidget)

            # Dispose the prior results widgets now that they are detached. Close the
            # matplotlib figure previously embedded in the old canvas so pyplot releases
            # it, then schedule the Qt widgets for deletion on the event loop.
            for _old in (old_plot, old_table):
                if _old is None or _old is plotWidget or _old is tableWidgetWithFooter:
                    continue
                try:
                    old_canvas = _old.findChild(FigureCanvasQTAgg)
                    if (
                        old_canvas is not None
                        and getattr(old_canvas, "figure", None) is not None
                    ):
                        plt.close(old_canvas.figure)
                except Exception:
                    pass
                # If the outgoing widget is (or contains) a pyqtgraph PlotWidget, clear
                # its items so the plotted curve arrays are released immediately.
                try:
                    if isinstance(_old, pg.PlotWidget):
                        _old.clear()
                    else:
                        for _pw in _old.findChildren(pg.PlotWidget):
                            _pw.clear()
                except Exception:
                    pass
                _old.setParent(None)
                _old.deleteLater()

            # force layout redraw now, and on any resize event
            sc.draw_idle()
            self._results_resize_filter = ResizeFilter(self, sc)
            sc.installEventFilter(self._results_resize_filter)

            # all_figs = [fig4] # [fig,fig2,fig3,fig4]
            # for f in all_figs:
            #     f.show()
            #     mngr = f.canvas.manager     # plt.get_current_fig_manager()
            #     mngr.window.showMaximized() # setGeometry(7, 30, 1503, 742)

            self.progress.emit(
                100, "Finishing..."
            )  # will change to "Progress: Finished" once finished() handlers fire
            Log.i("Analyze process finished.")
            self._exitSuccess = True

        except:
            limit = None
            t, v, tb = sys.exc_info()

            a_list = ["Traceback (most recent call last):"]
            a_list = a_list + format_tb(tb, limit)
            a_list.append(f"{t.__name__}: {str(v)}")
            for line in a_list:
                Log.e(line)

        finally:
            self.finished.emit()  # queue callback

    # Must come after `AnalyzeWorker.run()` for progress bar tracking
    def end(self):
        """Dummy method"""
        pass

    def place_text_avoiding_data(
        self,
        ax=None,
        text=None,
        candidates=None,
        pad=None,
        color=None,
        fontsize=None,
        bbox=False,
        return_all_scores=False,
    ):
        """
        Place text in an Axes while avoiding overlap with plotted data.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
        text : str
        candidates : list of dict
            Each dict must contain:
                {
                    "pos": (x, y) in axes-fraction coords,
                    "ha": horizontal alignment,
                    "va": vertical alignment,
                    "priority": lower = more preferred
                }
        pad : int or None
            pixel padding around detected overlaps
        color : int or None
            color to use when drawing the overlay text
        fontsize : int or None
            fontsize to use when drawing the overlay text
        bbox : bool
            draw background box around overlay text
        return_all_scores : bool
            debug option

        Returns
        -------
        matplotlib.text.Text
        """

        if ax is None:
            ax = getattr(self, "plot_ax", None)

        if text is None:
            text = getattr(self, "plot_text", None)

        if None in [ax, text]:
            return None

        if candidates is None:
            candidates = [
                {"pos": (0.50, 0.95), "ha": "center", "va": "top", "priority": 0},
                {"pos": (0.50, 0.05), "ha": "center", "va": "bottom", "priority": 1},
                {"pos": (0.95, 0.95), "ha": "right", "va": "top", "priority": 2},
                {"pos": (0.05, 0.05), "ha": "left", "va": "bottom", "priority": 3},
                {"pos": (0.95, 0.05), "ha": "right", "va": "bottom", "priority": 4},
                {"pos": (0.05, 0.95), "ha": "left", "va": "top", "priority": 5},
            ]

        # Sort candidates by priority (ascending)
        candidates = sorted(candidates, key=lambda x: x["priority"])

        if pad is None:
            pad = 10

        if color is None:
            color = "blue"

        if fontsize is None:
            fontsize = 10

        fig = ax.figure
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        # ---- collect data in display coords ----
        data_pts = []

        for line in ax.lines:
            # scatter plots are NOT lines; lines are lines
            try:
                x, y = line.get_data()
                if len(x) == 0:
                    continue

                pts = ax.transData.transform(np.column_stack([x, y]))
                data_pts.append(pts)

            except Exception:
                # ignore things that aren't lines or otherwise fail
                pass

        for col in ax.collections:
            # scatter plots are PathCollections
            try:
                offsets = col.get_offsets()
                if len(offsets) == 0:
                    continue

                pts = ax.transData.transform(offsets)
                data_pts.append(pts)

            except Exception:
                # ignore non-scatter collections (e.g., contours, bars, etc.)
                pass

        def score_bbox(bbox):
            """Count how many data points fall inside bbox."""
            if not data_pts:
                return 0

            pts = np.vstack(data_pts)
            x0, y0, x1, y1 = bbox

            inside = (
                (pts[:, 0] >= x0 - pad)
                & (pts[:, 0] <= x1 + pad)
                & (pts[:, 1] >= y0 - pad)
                & (pts[:, 1] <= y1 + pad)
            )
            return int(np.sum(inside))

        # delete best artist from prior redraws
        if getattr(self, "plot_text_obj", None):
            self.plot_text_obj.remove()

        # ---- selection tracking ----
        best_artist = None
        best_score = float("inf")
        best_priority = float("inf")
        debug_scores = []

        for c in candidates:
            x, y = c["pos"]
            ha = c.get("ha", "center")
            va = c.get("va", "center")
            priority = c.get("priority", 0)

            t = ax.text(
                x,
                y,
                text,
                transform=ax.transAxes,
                ha=ha,
                va=va,
                color=color,
                fontsize=fontsize,
                bbox=(
                    dict(facecolor="white", alpha=0.7, edgecolor="none")
                    if bbox
                    else None
                ),
                zorder=10,
            )

            # force render so bbox is correct
            fig.canvas.draw()
            bb = t.get_window_extent(renderer)

            score = score_bbox((bb.x0, bb.y0, bb.x1, bb.y1))

            debug_scores.append((c, score))

            # ---- lexicographic selection ----
            if (score < best_score) or (
                score == best_score and priority < best_priority
            ):
                if best_artist is not None:
                    best_artist.remove()
                best_artist = t
                best_score = score
                best_priority = priority
            else:
                t.remove()

            # stop early if nothing better can be found
            if not return_all_scores and score == 0:
                break

        # force render so final candidate is removed
        fig.canvas.draw()

        # store best artist for later redraws
        self.plot_text_obj = best_artist

        if return_all_scores:
            return best_artist, debug_scores
        return best_artist

    def get_point_index_from_shear_rate(self, shear_rate):
        try:
            if (
                hasattr(self, "last_shear_rates")
                and hasattr(self, "start_distances")
                and hasattr(self, "last_distances")
            ):
                distance_idxs = [
                    i
                    for i, d in enumerate(self.start_distances)
                    if d in self.last_distances
                ]
                distance_idxs.reverse()  # sort Channel 3 Fill to High-Shear (left-to-right)
                shear_index = np.where(self.last_shear_rates == shear_rate)[0][0]
                if shear_index < len(distance_idxs):
                    return distance_idxs[shear_index]
                if shear_index < len(self.last_shear_rates) - 2:
                    # all points between End of Initial Fill and High-Shear
                    # should be marked as Initial Fill on the plot label
                    return -1
                # check 2nd to last point for being the 5 MHz High-Shear point
                if shear_rate < 4e6:  # only consider anything above 4 MHz as High-Shear
                    return -1  # everything less than 4 MHz is just another Initial Fill
        except:
            Log.w("An exception occurred while updating the index on annotation text.")

        # label anything else as High-Shear, including on error (should only happen once per plot)
        return -2

    def update_annot(self, child, ind):
        """Define the update function"""
        ax = getattr(self, "plot_ax", None)
        if ax is None:
            Log.w("No points to annotate.")
            return
        point_labels = {
            -2: "High-Shear",
            -1: "Initial Fill",
            0: "End of Initial Fill",
            1: "20% Normal Fill",  # never shown
            2: "40% Normal Fill",  # never shown
            3: "60% Normal Fill",
            4: "80% Normal Fill",  # never shown
            5: "Channel 1 Fill",
            6: "Channel 2 Fill",
            7: "Channel 3 Fill",
        }
        label_idx_to_poi = {
            -2: 0,  # High-Shear
            -1: 1,  # Initial Fill
            0: 2,  # End of Initial Fill
            1: 2,  # 20% Normal Fill
            2: 2,  # 40% Normal Fill
            3: 2,  # 60% Normal Fill
            4: 2,  # 80% Normal Fill
            5: 3,  # Channel 1 Fill
            6: 4,  # Channel 2 Fill
            7: 5,  # Channel 3 Fill
        }
        # If the child is a Scatter plot (PathCollection)
        if hasattr(child, "get_offsets"):
            pos = child.get_offsets()[ind["ind"][0]]
        # If the child is a Line plot (Line2D)
        elif hasattr(child, "get_data"):
            xdata, ydata = child.get_data()
            idx = ind["ind"][0]
            pos = (xdata[idx], ydata[idx])
        else:
            return
        if tuple(pos) == (0, 0):
            # Log.d("Suppressed annotation update on errorbars hover event.")
            return
        idx = max(-2, min(self.get_point_index_from_shear_rate(pos[0]), 7))
        self.annot.xy = pos
        self.annot.set_text(
            f"POI: {label_idx_to_poi[idx]:.0f}\n"
            + f"{point_labels[idx]}\n"
            + f"{pos[0]:.2f} S⁻¹\n"
            + f"{pos[1]:.2f} cP\n"
            + "(Click to Modify)"
        )
        self.annot.get_bbox_patch().set_facecolor("lightblue")

    def _click(self, event):
        ax = getattr(self, "plot_ax", None)
        if ax is None:
            Log.w("No points to annotate.")
            return
        fig = ax.figure
        vis = self.annot.get_visible()
        self.annot.set_visible(not vis)
        fig.canvas.draw_idle()

    def hover(self, event):
        """Define the hover event listener"""
        ax = getattr(self, "plot_ax", None)
        if ax is None:
            Log.w("No points to annotate.")
            return
        fig = ax.figure
        vis = self.annot.get_visible()
        if event.inaxes == ax:
            # Loop through all children elements on the axes
            for child in ax.get_children():
                # Check if the child supports the 'contains' method
                if hasattr(child, "contains") and child != self.annot:
                    cont, ind = child.contains(event)
                    if cont:
                        # Update your annotation using the found child
                        self.update_annot(child, ind)
                        # self.annot.set_visible(True)
                        if vis:
                            fig.canvas.draw_idle()
                        return  # Exit once you find the hovered item
        # Hide annotation if mouse is not over any valid child
        if vis:
            self.annot.set_visible(False)
            fig.canvas.draw_idle()

    def on_annot_click(self, event):
        ax = getattr(self, "plot_ax", None)
        if ax is None:
            Log.w("No points to annotate.")
            return
        fig = ax.figure
        # Verify the clicked item is our specific annotation box
        if event.artist == self.annot:
            # Log.i(f"Success! You clicked the label. Current text: '{self.annot.get_text()}'")
            # Modify the label to visually show it was clicked
            # self.annot.get_bbox_patch().set_facecolor("lightgreen")
            # fig.canvas.draw_idle()
            self.parent.allow_modify = self.parent.tool_Modify.isChecked()
            if not self.parent.allow_modify:
                self.parent.tool_Modify.setChecked(True)
                self.parent.allow_modify = self.parent.tool_Modify.isChecked()
            idx = int(self.annot.get_text().splitlines()[0].split()[1]) + 2
            self.parent.gotoStepNum(None, idx)

    def update(self, status):
        try:
            from inspect import currentframe, getframeinfo

            frameinfo = getframeinfo(currentframe().f_back)
            # print(frameinfo.filename, frameinfo.lineno)
            start = self.run.__code__.co_firstlineno
            stop = self.end.__code__.co_firstlineno
            # extend line numbers for loop block running multiple times
            cnt = max(1, (self.LOOP_BLOCK_COUNT - 1))
            block_delta = abs(self.LOOP_BLOCK_STOP - self.LOOP_BLOCK_START) * cnt
            stop += block_delta
            lineno = frameinfo.lineno
            if lineno > self.LOOP_BLOCK_STOP or not self.FIRST_LOOP:
                lineno += block_delta
            pct = max(0, min(100 * (lineno - start) / (stop - start), 100))
            # Log.i(f"line #: {start}, {lineno}, {stop}, {pct}%")
            self.progress.emit(int(pct), status)

        except:
            limit = None
            t, v, tb = sys.exc_info()

            a_list = ["Traceback (most recent call last):"]
            a_list = a_list + format_tb(tb, limit)
            a_list.append(f"{t.__name__}: {str(v)}")
            for line in a_list:
                Log.e(line)

    def correctHighShear(self, initial, visc):
        output = initial
        try:
            # NOTE: Even when frozen the working path will have resource files
            with open("QATCH/resources/lookup_shear_correction.csv", "r") as f:
                data = np.loadtxt(f.readlines(), delimiter=",", skiprows=1)
                col = 1 if initial == 5e6 else 2
                lookup_visc = data[:, 0]
                lookup_freq = data[:, col]
                nearest_idx = (np.abs(lookup_visc - visc)).argmin()
                correction_factor = lookup_freq[nearest_idx]
                output *= correction_factor
        except Exception as e:
            Log.e("ERROR:", e)
        return np.round(output, 2)


class ResizeFilter(QtCore.QObject):
    def __init__(self, worker, parent=None):
        super().__init__(parent)
        self.worker = worker
        self._draw_pending = False
        self._draw_delay = 250  # ms

    def eventFilter(self, obj, event):
        if event.type() == QtCore.QEvent.Type.Resize:
            self._resize_time = monotonic()
            if not self._draw_pending:
                self._draw_pending = True
                QtCore.QTimer.singleShot(self._draw_delay, self._draw_idle)
        return super().eventFilter(obj, event)

    def _draw_idle(self):
        # convert secs -> ms: compare ms to ms
        if (monotonic() - self._resize_time) * 1000 < self._draw_delay:
            # resize event still occurring, try again later
            QtCore.QTimer.singleShot(self._draw_delay, self._draw_idle)
        else:
            # resize event finished, hysteresis elapsed: redraw!
            self.worker.place_text_avoiding_data()
            self._draw_pending = False


class RunScanWorker(QtCore.QThread):
    """Background thread to handle run scanning without freezing the UI.

    This worker offloads heavy filesystem I/O and XML parsing from the main
    event loop. It iterates through a list of devices, identifies data folders,
    and uses a ThreadPoolExecutor to parse individual run metadata in parallel
    within this background thread.

    Attributes:
        scan_finished (QtCore.pyqtSignal): Signal emitted after each device is
            processed. Emits:
            - List[Dict[str, Any]]: The parsed scan results.
            - str: The name of the device just scanned.
            - List[str]: Keys of runs that were not found on disk.
            - bool: True if this was the last device in the queue.
    """

    scan_finished = QtCore.pyqtSignal(list, str, list, bool)

    def __init__(
        self,
        devices_to_scan: List[str],
        known_timestamps: List[str],
        parent: Optional[QtCore.QObject] = None,
    ) -> None:
        """Initializes the worker with device and cache context.

        Args:
            devices_to_scan (List[str]): List of device names to be audited.
            known_timestamps (List[str]): Current keys in the timestamp cache
                to determine if a run needs a fresh XML parse.
            parent (Optional[QtCore.QObject]): The Qt parent object.
        """
        super().__init__(parent)
        self.devices_to_scan = devices_to_scan
        self.known_timestamps = known_timestamps

    def run(self) -> None:
        """Executes the background scanning logic.

        For each device, it identifies existing folders and calculates which
        cached runs are missing. It then uses a thread pool to perform parallel
        scans of individual run folders.
        """
        num_devices = len(self.devices_to_scan)

        for i, data_device in enumerate(self.devices_to_scan):
            # Fetch directories, excluding internal naming conventions
            runs = FileStorage.DEV_get_logged_data_folders(data_device)
            runs = [x for x in runs if x != "_unnamed"]
            unchecked_runs = [
                x for x in self.known_timestamps if x.endswith(data_device)
            ]

            scan_args = []
            for run in runs:
                dict_key = f"{run}:{data_device}"
                # Only parse XML if the run is new (not in known_timestamps)
                needs_parse = dict_key not in self.known_timestamps
                scan_args.append((data_device, run, needs_parse))

            scan_results: List[Dict[str, Any]] = []
            if scan_args:
                with ThreadPoolExecutor(
                    max_workers=min(8, len(scan_args)),
                    thread_name_prefix=f"scan-{data_device}",
                ) as ex:
                    scan_results = list(
                        ex.map(lambda a: AnalyzeProcess._scan_run(*a), scan_args)
                    )

            is_last = i == num_devices - 1
            self.scan_finished.emit(scan_results, data_device, unchecked_runs, is_last)


class TableView(QtWidgets.QTableWidget):

    def __init__(self, data, *args):
        QtWidgets.QTableWidget.__init__(self, *args)
        self.setData(data)
        self.resizeColumnsToContents()
        self.resizeRowsToContents()

    def setData(self, data):
        self.data = data
        self.clear()
        horHeaders = []
        for n, key in enumerate(self.data.keys()):
            horHeaders.append(key)
            for m, item in enumerate(self.data[key]):
                error_cell = False
                if str(item).startswith("*") and str(item).endswith("*"):
                    item = str(item)[1:-1]
                    error_cell = True
                if item == str(item):
                    newitem = QtWidgets.QTableWidgetItem(item)
                else:
                    newitem = QtWidgets.QTableWidgetItem(f"{item:2.2f}")
                newitem.setFlags(QtCore.Qt.ItemIsEnabled)
                if error_cell:
                    newitem.setForeground(QtGui.QBrush(QtGui.QColor(255, 127, 127)))
                self.setItem(m, n, newitem)
        self.setHorizontalHeaderLabels(horHeaders)
        header = self.horizontalHeader()
        header.setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeToContents
        )  # refactored for Python 3.11: was setResizeMode()
        header.setStretchLastSection(False)
        # for i in range(len(horHeaders)):
        #     header.setResizeMode(i, QtWidgets.QHeaderView.ResizeToContents
        #               if i < 3 else QtWidgets.QHeaderView.Stretch)
