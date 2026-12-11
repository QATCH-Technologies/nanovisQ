import ctypes
import os
import json

from enum import Enum
from time import localtime, strftime

from QATCH.common.architecture import Architecture, OSType

###############################################################################
# Enum for the types of sources. Indices MUST match app_sources constant
###############################################################################


class OperationType(Enum):
    calibration = 0
    measurement = 1


###############################################################################
# Specifies the minimal Python version required
###############################################################################
class MinimalPython:
    major = 3
    minor = 11
    release = 0


###############################################################################
# Enum for the types of UpdateEngines supported by the UpdaterTask class
###############################################################################
class UpdateEngines(Enum):
    DropboxAPI = 0
    GitHub = 1
    Nightly = 2


###############################################################################
# Common constants and parameters for the application.
###############################################################################
class Constants:

    ##########################
    # APPLICATION parameters #
    ##########################
    app_title = "QATCH nanovisQ Real-Time GUI"
    app_version = "v2.7b14"
    app_date = "2026-12-11"
    app_sources = ["Calibration Qatch Q-1 Device", "Measurement Qatch Q-1 Device"]
    app_publisher = "QATCH"
    app_name = "nanovisQ"
    app_encoding = "utf-8"

    ########################
    # RECOMMENDED firmware #
    ########################
    best_fw_version = app_version  # may specify an exact version if needed
    do_legacy_updates = (
        False  # only use on FW v2.5b23 or older; will break newer devices!
    )

    #################
    # FEATURE FLAGS #
    #################
    show_visQ_in_R_builds = False  # set to False to hide VisQ.AI mode in Release builds

    # Never show VisQ.AI in nanovisQ application (it's a standalone app now)
    # if "r" not in app_version:
    #     show_visQ_in_R_builds = True  # always show in non-Release builds

    ###########################
    # FREQ HOPPING parameters #
    ###########################
    # Number of baseline frequencies to collect before collecting upper and lower freqs.
    base_overtone_freq = 20
    # Throw away this many samples before allowing calculated data to be displayed.
    initial_settle_samples = 100
    downsample_after = 90  # Downsample captures after this many seconds
    # Downsample at least this many sample captures (with averaging)
    downsample_file_count = 20
    # Only plot every X samples to the real-time view (no averaging)
    downsample_plot_count = 3
    # Post-90s plot update interval in ms (~2 Hz)
    downsample_plot_ms = 500

    ###########################
    # DISSIPATION conversions #
    ###########################
    dissipation_factor_1st_mode = 2.4942e-4
    dissipation_factor_3rd_mode = 1.4400e-4
    dissipation_factor_5th_mode = 1.1154e-4

    ###########################
    # DryDetection parameters #
    ###########################
    """
    The number of samples to evaluate for stability and flatness.
    - Higher: Increases reliability and noise filtering, but delays detection.
    - Lower: Faster detection, but higher risk of false positives from noise.
    """
    DRYING_WINDOW_SIZE = 120
    """
    The maximum allowed standard deviation (noise floor) for the normalized
    dissipation signal. Range is [0, 1] due to normalization.
    - Higher: More "lenient"; triggers even if the signal is jittery.
    - Lower: More "strict"; requires the signal to be extremely quiet.
    """
    DRYING_SNR_STABLE_DISSIPATION = 3e-8
    """
    The maximum allowed standard deviation (noise floor) for the normalized
    frequency signal. Range is [0, 1] due to normalization.
    - Higher: Ignores small vibrations or electronic noise in frequency.
    - Lower: Requires frequency to be perfectly stable.
    """
    DRYING_SNR_STABLE_FREQUENCY = 9e-1
    """
    The maximum allowed absolute slope (drift) of the normalized windows.
    This ensures the signal has reached a true plateau.
    - Higher: Triggers "dry" earlier, even if the signal is still slightly trending.
    - Lower: Requires a near-perfectly flat line; ensures drying is 100% complete.
    """
    DRYING_FLAT_SLOPE_EPS_FREQUENCY = 2.9e-2
    DRYING_FLAT_SLOPE_EPS_DISSIPATION = 6e-10

    ###########################
    # FW FILTERING parameters #
    ###########################
    # NOTE: avg_in & avg_out  #
    # indicate 'no averaging' #
    # if/when value is '<= 5' #
    # *** Min value is 5! *** #
    ###########################
    # raw input averaging (value too low will cause false peaks)
    avg_in = 35
    avg_out = 5  # raw averaging of peak, left, right and magnitude outputs
    # frequency sweep step size (smaller = more accurate, but slower)   step 3: 4 Hz noise, 4 ms speed
    step_size = 3
    # allowed frequency drift LEFT from initial peak detection (in Hz)
    max_drift_l_hz = 10000
    # allowed frequency drift RIGHT from initial peak detection (in Hz)
    max_drift_r_hz = 10000
    # how far left-and-right of peak to track (in dB) before switching
    track_width_db = -1.25

    ###########################
    # MAX dissipation by mode #
    ###########################
    max_dissipation_1st_mode = 1000e-6
    max_dissipation_3rd_mode = 0650e-6
    max_dissipation_5th_mode = 1000e-6

    ###################
    # TEMP parameters #
    ###################
    temp_offset_both = +0.00  # deg C
    temp_offset_heat = -0.00  # deg C
    temp_offset_cool = +0.00  # deg C

    #######################
    # Tune PID parameters #
    #######################
    # NOTE: 0 means 'not used' for all PID params
    # cool mode PID:
    tune_pid_cp = 30
    tune_pid_ci = 0.12
    tune_pid_cd = 0
    # heat mode PID:
    tune_pid_hp = 30
    tune_pid_hi = 0.06
    tune_pid_hd = 0

    ###################
    # FLUX parameters #
    ###################
    stepper_timeout_sec = 15

    ###################
    # PLOT parameters #
    ###################
    plot_update_ms = 100  # 16
    plot_colors = [
        "#ff0000",
        "#0072bd",
        "#4d90ee",
        "#edb120",
        "#7e2f8e",
        "#77ac30",
        "#4dbeee",
        "#a2142f",
    ]
    _CSS_YELLOW = "background: #ffff00; padding: 1px; border: 1px solid #cccccc"
    _CSS_RED = "background: #ff0000; padding: 1px; border: 1px solid #cccccc"
    _CSS_GREEN = "background: #00ff80; padding: 1px; border: 1px solid #cccccc"
    _NUM_DISPLAY_POINTS = 12_000
    plot_max_lines = len(plot_colors)
    plot_min_range_freq = 1000  # Hz
    plot_min_range_diss = 10e-6  # Hz

    # Apply extra padding to _plt2 in mainWindow.py:_update_plot()
    # to match the existing data padding already applied to _plt3
    default_plot_padding = 0.05

    # SHOW PHASE [None/True/False]
    # None = let FW decide (see #define REPORT_PHASE)
    # True = force phase to be shown
    # False = force phase to be hidden
    plot_show_phase = False

    ######################
    #  SAMPLE parameters #
    ######################
    argument_default_samples = 51  # 1001 63#
    # Savitzky-Golay order of the polynomial fit (common for all)
    SG_order = 3
    # Savitzky-Golay size of the data window (common for all)
    SG_window_size = 25
    # Spline smoothing factor (common for all)
    Spline_factor = 0.01

    ##########################
    # SERIAL PORT parameters #
    ##########################
    serial_default_speed = 2000000
    serial_default_overtone = None
    serial_default_QCS = "@5MHz"
    serial_writetimeout_ms = 3
    serial_timeout_ms = 10  # 0.01
    serial_simulate_device = False

    ########################
    # MAX SPEED parameters #
    ########################
    max_speed_single = 3000  # 3000 = 3 ms; 0 means full speed ahead, fast as you can
    max_speed_multi4 = 3000  # 30 ms for multi (4x) systems

    ##################
    # LOG parameters #
    ##################
    log_export_path = "logged_data"
    log_prefer_path = "logged_data"
    log_filename = "{}.log".format(app_title)
    log_max_bytes = 5120
    log_default_console_log = True

    ######################################
    # FILE parameters for exporting data #
    ######################################
    # sets the slash depending on the OS types
    if Architecture.get_os() is (OSType.macosx or OSType.linux):
        slash = "/"
    else:
        slash = "\\"

    txt_device_info_filename = "Device_Info"
    txt_active_device_filename = "Last_Used"
    tbd_active_device_name_path = "[ACTIVE]"

    csv_delimiter = ","  # for splitting data of the serial port and CSV file storage
    csv_default_prefix = "%y%m%d_%H%M%S"
    csv_extension = "csv"
    txt_extension = "txt"
    csv_export_path = "logged_data"
    csv_filename = strftime(csv_default_prefix, localtime())
    csv_sweeps_export_path = "{}{}{}{}{}".format(
        csv_export_path, slash, tbd_active_device_name_path, slash, csv_filename
    )
    csv_sweeps_filename = "sweep"

    export_notes_to_txt_file = True
    import_notes_from_txt_file = True

    # Calibration: scan (WRITE for @5MHz and @10MHz QCS) path: 'common\'
    csv_calibration_filename = "Calibration_5MHz"
    csv_calibration_filename10 = "Calibration_10MHz"

    # Source of global install preferences file
    global_install_prefs = os.path.join(
        os.path.dirname(Architecture.install_path()), "install-preferences.json"
    )

    local_app_data_path = os.path.expandvars(
        r"%LOCALAPPDATA%{0}{1}{0}{2}".format(slash, app_publisher, app_name)
    )

    # Pull local app data path from global install preferences (if exists)
    try:
        if "_prefs" in locals() and _prefs.get("temp_data", None):
            pass  # already loaded
        elif os.path.exists(global_install_prefs):
            with open(global_install_prefs) as f:
                _prefs = json.load(f)
        local_app_data_path = os.path.expandvars(_prefs["temp_data"])
    except:
        # On error: silently use the default path already defined
        pass

    csv_calibration_export_path = os.path.join(local_app_data_path, "config")
    user_profiles_path = os.path.join(local_app_data_path, "profiles", "users")
    run_profiles_path = os.path.join(
        local_app_data_path, "profiles", "runs"
    )  # future use
    query_info_recall_path = os.path.join(local_app_data_path, "recall.xml")
    user_constants_path = os.path.join(
        local_app_data_path, "settings", "userConstants.py"
    )
    auto_sign_key_path = os.path.join(
        local_app_data_path, "tokens", "auto_sign_key.pem"
    )
    license_cache_path = os.path.join(local_app_data_path, "license_cache")
    invalidChars = "\\/:*?\"'<>|"

    select_tag_prompt = "-- Select Tag --"
    subfolder_field = f"/ (Subfolder)"
    valid_tags = ["Username", "Initials", "Device", "Runname", "Date", "Time", "Port"]
    path_delimiters = ["_", "-", " "]
    date_formats = ["YYYY-MM-DD", "DD-MM-YYYY", "MM-DD-YYYY"]
    time_formats = ["HH:mm:ss", "hh:mm:ss A", "HH:mm", "hh:mm A"]
    date_conversion = {
        "YYYY-MM-DD": "%Y-%m-%d",
        "DD-MM-YYYY": "%d-%m-%Y",
        "MM-DD-YYYY": "%m-%d-%Y",
    }

    time_conversion = {
        "HH:mm:ss": "%H:%M:%S",
        "hh:mm:ss A": "%I:%M:%S %p",
        "HH:mm": "%H:%M",
        "hh:mm A": "%I:%M %p",
    }

    working_logged_data_path = os.path.join(os.getcwd(), log_export_path)

    # Pull logged data path from global install preferences (if exists)
    try:
        if "_prefs" in locals() and _prefs.get("temp_data", None):
            pass  # already loaded
        elif os.path.exists(global_install_prefs):
            with open(global_install_prefs) as f:
                _prefs = json.load(f)
        working_logged_data_path = os.path.expandvars(_prefs["logged_data"])
    except:
        # On error: silently use the default path already defined
        pass

    default_preferences = {
        "load_data_path": working_logged_data_path,
        "write_data_path": working_logged_data_path,
        "folder_format": f"{valid_tags[6]}_{valid_tags[2]}",
        "filename_format": f"{valid_tags[3]}_{valid_tags[6]}",
        "folder_format_delimiter": path_delimiters[0],
        "filename_format_delimiter": path_delimiters[0],
        "date_format": date_formats[0],
        "time_format": time_formats[0],
    }

    ##################
    # Calibration: baseline correction (READ for @5MHz and @10MHz QCS) path: 'common\'
    csv_calibration_path = "{}{}{}{}{}.{}".format(
        csv_calibration_export_path,
        slash,
        tbd_active_device_name_path,
        slash,
        csv_calibration_filename,
        txt_extension,
    )
    csv_calibration_path10 = "{}{}{}{}{}.{}".format(
        csv_calibration_export_path,
        slash,
        tbd_active_device_name_path,
        slash,
        csv_calibration_filename10,
        txt_extension,
    )

    # Frequencies: Fundamental and overtones (READ and WRITE for @5MHz and @10MHz QCS)
    csv_peakfrequencies_filename = "PeakFrequencies"
    cvs_peakfrequencies_path = "{}{}{}{}{}.{}".format(
        csv_calibration_export_path,
        slash,
        tbd_active_device_name_path,
        slash,
        csv_peakfrequencies_filename,
        txt_extension,
    )
    #########################

    # Temp file to store paths of all log files created during a run
    new_files_path = csv_export_path + slash + "new_files.txt"

    # Log file for storing the output of the TEC temperature controller
    tec_log_path = (
        csv_export_path + slash + tbd_active_device_name_path + slash + "output_tec.csv"
    )

    ##########################
    # CALIBRATION parameters #
    ##########################
    calibration_default_samples = 100001
    calibration_frequency_start = 2500000  # 1000000
    calibration_frequency_stop = 17500000  # 51000000
    calibration_fStep = (calibration_frequency_stop - calibration_frequency_start) / (
        calibration_default_samples - 1
    )
    calibration_readFREQ = list(
        range(
            calibration_frequency_start,
            calibration_frequency_stop + 1,
            int(calibration_fStep),
        )
    )
    # Peak Detection - distance in samples between neighbouring peaks
    dist5 = int(3000000 / calibration_fStep)  # for @5MHz
    dist10 = 10000  # for @10MHz

    ##########################
    # RING BUFFER parameters #
    ##########################

    # Increased from 6,000->12,000 on 2026-05-22 to support more efficient RingBuffer implementation
    # Initially fills at rate limit of <20hz.  Post 90s rate limit is dropped to <10hz.  Rolling
    # behavior should occur ~18mins into a run.
    ring_buffer_samples = 12000  # @ 50 ms/sample = 10 mins history

    ########################
    # AVERAGING parameters #
    ########################
    environment = 2
    SG_order_environment = 1
    SG_window_environment = 3

    ###################
    # ADC conversions #
    ###################
    vmax = 3.3
    bitmax = 8191  # 1023 # 10-bit ADC
    ADCtoVolt = vmax / bitmax
    VCP = 0.9

    ######################
    # MODEL # parameters #
    ######################
    list_predict_models = [
        "Tweed",
        "QModel Indus",
        "QModel Volta",
        "QModel Onyx",
    ]
    QModel7_predict = True
    QModel6_predict = True
    QModel4_predict = True
    ModelData_predict = True
    TensorFlow_predict = True
    # NOTE: If multiple models are enabled, they will be run
    # in the same priority order as they are listed above.
    # In general, the first model to return a valid result will
    # prevent the execution of lower priority order model(s).
    preload_tensorflow = False  # otherwise, it will be loaded if/when needed
    USE_MULTIPROCESS_FILL_FORECASTER = True  # disabled and hidden
    FILL_TYPE_LABEL_MAP = {
        0: "Run: %v/%m (No Fill)",
        1: "Run: %v/%m (Filling)",
        2: "Run: %v/%m (Full Fill)",
    }
    _FILL_STATE_MAP: dict[int, tuple[int, str]] = {
        -1: (1, "Sample detected"),
        0: (2, "Filling started"),
        1: (3, "Filling"),
        2: (4, "Almost full"),
        3: (5, "Complete, stop"),
    }
    # Fill-status display messages that mean "the user should stop now",
    # either because the run can be stopped early or because the fill is
    # complete. Watched by MainWindow's Auto-stop feature.
    _AUTO_STOP_MESSAGES: frozenset[str] = frozenset(
        {"Data Ready, You Can Stop", "Data Ready, Stop"}
    )

    ######################
    # ANALYZE parameters #
    ######################
    export_file_format = "_analyze_out.csv"
    result_file_format = "_analyze_result.csv"
    channel_thickness = 2.25e-6
    smooth_factor_ratio = 0.75
    super_smooth_factor_ratio = 25.0
    baseline_smooth = 9  # must be an odd integer, greater than 1
    consider_points_above_pct = 0.60
    default_diff_factor = 2.0
    # temp_adjusted_CA_factor = 0
    drop_effect_multiplier_low = 1.025
    drop_effect_multiplier_high = 1.299
    drop_effect_cutoff_freq = 32
    shear_interp_threshold = 0.15  # n < 0.85 or n > 1.15

    ######################
    # BATCH # parameters #
    ######################
    CA_offset = 0
    freq_delta_15MHz = 400
    freq_factor_15MHz = 0.0147
    diss_factor1_15MHz = 0.1934e6
    diss_factor2_15MHz = 0
    # super large number (always use dissipation method)
    freq_delta_5MHz = calibration_frequency_stop
    freq_factor_5MHz = 0.0147  # never used
    diss_factor1_5MHz = 0.2222e6
    diss_factor2_5MHz = 1.67
    # NOTE: pts= start, eof, mid1, blip1, mid2, blip2, mid3, blip3
    distances = "[1.15, 1.61, 2.17, 2.67, 3.23, 5.00, 10.90, 16.2]"

    ######################
    # UPDATER parameters #
    ######################
    UpdateEngine = UpdateEngines.GitHub
    UpdateGitRepo = "https://github.com/QATCH-Technologies/nanovisQ"
    UpdateGitBranch = "main"

    ######################
    # NIGHTLY adjustment #
    ######################
    if os.path.exists(os.path.join("QATCH", "nightly", "latest_build.json")):
        with open(os.path.join("QATCH", "nightly", "latest_build.json"), "r") as f:
            import json

            data = json.load(f)
            if "name" in data:
                dev_branch = False
                if "dev_branch" in data and data["dev_branch"]:
                    dev_branch = True
                if dev_branch:
                    app_version = f"{app_version}_dev"
                    # leave `app_date` unchanged
                else:
                    app_version = f"{app_version}_nightly"
                    app_date = data["name"].split()[-1][1:-1]

    @staticmethod
    def windll_is_caps_lock_on() -> bool:
        """
        Checks the state of the Caps Lock key and returns True if Caps Lock
        is on or False if Caps Lock is off.

        Windows only: queries `user32.GetKeyState` directly, since Qt has no
        cross-platform API for lock-key state. Always returns False on other
        platforms (the caps-lock hint just never lights up there, rather than
        crashing - `ctypes.windll` doesn't exist outside Windows).

        Returns:
            bool: The state of the Caps Lock; True if Caps Lock is on, False
                if Caps Lock is off (or if not running on Windows).
        """
        if Architecture.get_os() is not OSType.windows:
            return False
        VK_CAPITAL = 0x14
        # GetKeyState returns a short, where the low-order bit is 1 if the key is toggled.
        return bool(ctypes.windll.user32.GetKeyState(VK_CAPITAL) & 0x0001)

    @staticmethod
    def get_batch_param(batch, param=""):
        # Returns the found parameter for the (batch,param) pair as a string.
        # Unless, if you only supply a 'batch', it returns True/False if found.
        # Caller MUST cast the returned string to the desired data type!
        import numpy as np

        from QATCH.common.logger import Logger as Log

        params = [""]
        batches = [""]
        try:
            # pull in lookup table from resources
            # prefer working resource path, if exists
            working_resource_path = os.path.join(os.getcwd(), "QATCH/resources/")
            # bundled_resource_path = os.path.join(Architecture.get_path(), "QATCH/resources/") # otherwise, use bundled resource path
            # if os.path.exists(working_resource_path) else bundled_resource_path
            resource_path = working_resource_path
            batch_params_file = os.path.join(resource_path, "lookup_batch_params.csv")
            detected_delimeter = "\t"
            with open(batch_params_file, "r") as f:
                first_line = f.readline()
                tab_count = first_line.count("\t")
                comma_count = first_line.count(",")
                if comma_count > tab_count:
                    detected_delimeter = ","
            table = np.genfromtxt(
                batch_params_file,
                dtype="str",
                delimiter=detected_delimeter,
                skip_header=0,
            )
            params = table[0][1:]  # first row values, without A1 cell (empty)
            # first col values, without A1 cell (empty)
            batches = table[:, 0][1:]
            data = table[1:, 1:]  # data, without header row/col (for indexing)
        except Exception as e:
            Log.e(f"get_batch_param(): ERROR {e}")

        # transform all lookup entries to UPPERCASE
        param_upper = param.upper()
        batch_upper = batch.upper()
        params_orig_case = params
        params = np.char.upper(params)
        batches = np.char.upper(batches)

        # figure out where to do the lookup
        param_in_py_file = False
        param_in_csv_file = False
        batch_in_csv_file = False

        # is the param defined in Constants.py?
        if hasattr(Constants, param):
            param_in_py_file = True
        # is the param defined in lookup_batch_params.csv?
        if param_upper in params and param != "":
            param_in_csv_file = True
        # is the batch defined in lookup_batch_params.csv?
        if batch_upper in batches and batch != "":
            batch_in_csv_file = True
        # if only given 'batch', return True/False if it's found in CSV
        if param == "":
            return batch_in_csv_file
        # if given 'param' ALL, return entire list of params for 'batch'
        if param == "ALL":
            if batch_in_csv_file:
                idx_of_batch = np.where(batches == batch_upper)[
                    0
                ]  # batches.index(batch)
                all_params = data[idx_of_batch[0]]
                return dict(zip(params_orig_case, all_params))
            else:
                defaults = {}
                for p in params_orig_case:
                    defaults[p] = getattr(Constants, p, 0)
                return defaults

        # print(f"param_in_py_file: {param_in_py_file}")
        # print(f"param_in_csv_file: {param_in_csv_file}")
        # print(f"batch_in_csv_file: {batch_in_csv_file}")

        # param does not exist, anywhere
        if param_in_py_file == False and (
            param_in_csv_file == False or batch_in_csv_file == False
        ):
            default_val = 0  # getattr(Constants, param)
            Log.e(
                f"get_batch_param(): PARAM '{param}' is not found (using {default_val}). Please specify a default value in Constants.py."
            )
            return str(default_val)

        # param only exists in Constants.py
        if param_in_py_file == True and (
            param_in_csv_file == False or batch_in_csv_file == False
        ):
            default_val = getattr(Constants, param)
            Log.w(
                f"get_batch_param(): PARAM '{param}' is not found for BATCH '{batch}' (using {default_val}). Please add the batch/param to lookup_batch_params.csv."
            )
            return str(default_val)

        # batch and param exists in lookup_BATCH, so return the lookup pair
        idx_of_param = np.where(params == param_upper)[0]  # params.index(param)
        idx_of_batch = np.where(batches == batch_upper)[0]  # batches.index(batch)
        found_param = data[idx_of_batch[0], idx_of_param[0]]

        # check for dups and report the warning if so
        if len(idx_of_param) != 1:
            Log.w(
                f"get_batch_param(): More than one PARAM col {param} found in lookup_batch_params.csv! Using first column."
            )
        if len(idx_of_batch) != 1:
            Log.w(
                f"get_batch_param(): More than one BATCH col {batch} found in lookup_batch_params.csv! Using first row."
            )
        Log.d(
            f"Found param '{found_param}' from ('{batch}', '{param}') pair in lookup table at idx ({idx_of_batch}, {idx_of_param})."
        )

        # return the found param as a string
        # caller must cast to desired type
        return str(found_param)


# Moved to mainWindow.py:
# ###############################################################################
# #  Provides a date-time aware axis
# ###############################################################################
# class DateAxis(AxisItem):
#     def __init__(self, *args, **kwargs):
#         super(DateAxis, self).__init__(*args, **kwargs)
#
#     def tickStrings(self, values, scale, spacing):
#         try:
#             # If less than 1 hour: display as "MM:SS" format.
#             # If equal or over 1 hour: display as "HH:MM:SS".
#             z= [datetime.datetime.utcfromtimestamp(float(value)).strftime("%M:%S")
#             if datetime.datetime.utcfromtimestamp(float(value)).strftime("%H") == "00"
#             else datetime.datetime.utcfromtimestamp(float(value)).strftime("%H:%M:%S")
#             for value in values]
#         except:
#             z= ''
#         return z
