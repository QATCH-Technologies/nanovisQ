# QATCH Q-1 Firmware Serial Communication Protocol

<!-- TOC -->

## Table of Contents

- [Command Reference](#command-reference)
- [Protocol Overview](#protocol-overview)
- [Command Classification](#command-classification)
- [Device Roles and Availability](#device-roles-and-availability)
- [Official Commands](#official-commands)
  - [VERSION](#version--firmware-version)
  - [INFO](#info--device-information)
  - [Measurement Configuration and Acquisition](#measurement-configuration-and-acquisition)
  - [AVG](#avg--averaging-and-tracking-settings)
  - [SPEED](#speed--sweep-timing)
  - [Frequency Sweep Parameters](#frequency-sweep-configuration)
  - [STREAM and STOP](#stream--start-data-stream)
  - [MSGBOX](#msgbox--clear-message-box)
  - [LID](#lid--lid-control-used-by-software)
  - [TEMP](#temp--temperature-control-and-calibration)
  - [MULTI INIT](#multi-init--multiplex-initialization-display)
  - [EEPROM](#eeprom--nvmem-access)
  - [IDENTIFY](#identify--identify-device)
  - [PROGRAM](#program--enter-firmware-update-mode)
  - [STEP, TEC, and PROBE](#step-tec-and-probe--flux-controller-io)
- [Unofficial Administration and Configuration Commands](#unofficial-administration-and-configuration-commands)
  - [SYNC](#sync--time-synchronization)
  - [SLEEP](#sleep--display-sleep)
  - [ERROR](#error--force-or-clear-error-state)
  - [LID service commands](#lid-service-and-calibration-forms)
  - [TEMP service commands](#temp-service-only-forms)
  - [EEPROM read and raw writes](#eeprom-read-and-raw-write)
- [Measurement Stream Data](#measurement-stream-data)
- [Error Handling and Safety Notes](#error-handling-and-safety-notes)
- [Source References](#source-references)

<!-- /TOC -->

---

# Command Reference

This manual documents the direct USB-serial line commands parsed by the QATCH
Q-1 firmware in `QATCH_Q-1_FW_py_dev`. It is based on the checked-in firmware
and QATCH software sources, not on a protocol inferred from device behavior.

| Command family | Classification in QATCH | Purpose |
|---|---|---|
| `VERSION`, `INFO` | Official | Identify firmware and device |
| `AVG`, `SPEED`, numeric sweep line | Official | Configure measurement sweeps |
| `STREAM`, `STOP` | Official | Start and stop acquisition |
| `MSGBOX` | Official clear and display forms | Clear the message box or report calibration result |
| `LID` | Official `CLOSE`/`STATE`; remaining forms are admin/service | Lid state and lid service |
| `TEMP` | Official temperature-control, offsets, tuning, and calibration forms where called by QATCH; see variant labels | Temperature control and sensor checks |
| `MULTI INIT` | Official | Multiplex initialization display state |
| `EEPROM` | Official for QATCH's PID/calibration writes; raw reads/other writes are admin-only | Read/write EEPROM |
| `IDENTIFY` | Official | Toggle device identification |
| `PROGRAM` | Official | Enter firmware-update mode |
| `STEP`, `TEC`, `PROBE` | Official only for the Flux-controller UI / PID `0x80` | Controller stepper and relay I/O |
| `SYNC`, `SLEEP`, `ERROR` | Unofficial/admin | Time sync, display sleep, diagnostic error injection |

Classification is made at the command-variant level when QATCH sends only some
forms of a firmware command family. “Official” means a matching serial write
exists in the checked-in QATCH application, including calibration and
controller UI workflows. “Unofficial/admin” means no such QATCH write was found
and the firmware form is a service, diagnostic, or configuration interface.
This label is not an authorization or safety guarantee.

# Protocol Overview

## Transport and framing

| Property | Value |
|---|---|
| Direct interface | USB serial (`Serial`) |
| Firmware baud rate | 2,000,000 baud (`BAUD` in this firmware build) |
| QATCH baud rate | 2,000,000 baud |
| QATCH serial framing | 8 data bits, no parity, 1 stop bit |
| Command framing | ASCII command text terminated by LF (`\n`) |
| Firmware line read | `Serial.readStringUntil('\n')` |
| Response framing | Command-specific text and/or binary; there is no universal `ok` response |

Send one command per line, except where an uploader or a UI operation deliberately
queues multiple lines (for example `TEC`, `PROBE`, then `STEP`). Prefer LF
termination; QATCH writes commands with `\n`.

At the start of command dispatch, the firmware evaluates
`message_str.toUpperCase()` while checking `VERSION`. The Teensy `String`
method mutates the string, so subsequent command checks see uppercase input.
Thus lower- or mixed-case command text is accepted by these handlers. The
separate `buf` copy used by numeric parsers is made before this mutation, so
numeric arguments are parsed from the original text. The display-message
variant of `MSGBOX` uses the uppercased string; its title/message are therefore
converted to uppercase by the current dispatcher.

Argument separators are command-specific. Commands that tokenize their
arguments generally accept spaces, commas, and semicolons; other handlers
expect fixed spaces, comma-separated values, or suffix keywords.

The firmware may produce diagnostic or multi-line replies, and some
measurement-control commands intentionally produce no command acknowledgment.
Do not assume every successful command returns `ok`.

## Build covered

The inspected firmware source identifies itself as **QATCH Q-1 v2.7b18,
2026-12-22**. Availability can vary with compile-time options, Teensy model,
hardware revision, and the device Position ID (PID). The current source sets
`USE_L298NHB`, `USE_MAX31855`, `USE_ILI9341`, and the rotary stepper type on;
`USE_MCP9808` is off. Conditional features are called out in their entries.

# Command Classification

This document includes both commands used by the QATCH software and direct
firmware commands that are not found in current QATCH serial writes.

* **Official software command**: the command form is emitted in a QATCH source
  call site. Some commands are only used during calibration, EEPROM
  configuration, firmware update, or Flux-controller UI actions.
* **Unofficial/admin variant**: the firmware accepts the form, but no current
  QATCH serial call site for that form was found. These forms are intended for
  controlled service, diagnostics, or configuration.
* If QATCH uses a command family but not every possible argument form, the
  software-used variant and the additional admin-only variants are identified
  separately.

# Device Roles and Availability

The firmware stores a Position ID (PID) in nonvolatile memory. It uses this PID
to allow or reject command families.

| PID / role | Firmware meaning relevant to commands |
|---|---|
| `0x00`, `0x01`, `0x0A`, `0xFF` | Primary/default IDs (exact use depends on installed system) |
| `0x02`–`0x04`, `0x0B`–`0x0D` | Secondary device IDs; selected commands ignore secondary temperature errors |
| `0x80` | Flux controller; enables `STEP`, `TEC`, and `PROBE`; rejects primary-device `TEMP` and lid commands |

The 4x1 QATCH system uses device IDs 1–4: PID 1 is the primary; 2–4 are
secondary. The `STEP`, `TEC`, and `PROBE` commands are for the distinct Flux
controller role (PID `0x80`), not for a normal 4x1 sensor port.

The `LID` command family additionally requires hardware revision 3 and a
non-secondary, non-controller device. `SYNC` is compiled only for Teensy 4.1.
`TEMP` subcommands depend on the enabled temperature hardware and compile-time
options. A syntactically recognized command may still be unsupported for the
connected PID or hardware.

# Official Commands

## VERSION — Firmware Version

**Used by QATCH:** firmware updater.

### Syntax

```text
VERSION
```

Case-insensitive exact match.

### Reply

Three lines:

```text
QATCH Q-1
<firmware-version>
<release-date>
```

The strings are `DEVICE_BUILD`, `CODE_VERSION`, and `RELEASE_DATE` from the
firmware build.

## INFO — Device Information

**Used by QATCH:** device discovery and firmware updater.

### Syntax

```text
INFO
```

Case-insensitive exact match.

### Reply

Multi-line report. Depending on the build, it includes:

* `HW`: board type
* `IP`, `MASK`, `GATEWAY`, `DHCP`, `DNS`: Teensy 4.1 network information
* `UID`, `MAC`, `USB`: device identifiers
* `PID`: Position ID, printed in hexadecimal
* `REV`: hardware revision
* `ERR`: `NONE` or a temperature/TFT error description

Secondary devices suppress temperature-error reporting for this response.

## Measurement Configuration and Acquisition

**Used by QATCH:** measurement and calibration serial processes.

For each device, QATCH sends a configuration block containing `AVG`, `SPEED`,
and a numeric frequency-sweep line. In a 4x1 measurement, the software sends
each device's configuration on its own serial connection, then starts four
reader threads. Each thread sends `STREAM` and a `SPEED` command; it retries
the start command if no data arrives. On shutdown it sends `STOP` to each
connection.

`MULTI INIT` is not part of this measurement startup sequence. QATCH uses it
for calibration/display state changes and after certain PID configuration
operations.

## AVG — Averaging and Tracking Settings

**Official QATCH form:** six-parameter setting line used for measurement and
calibration setup. The no-argument query form below is firmware-supported but
not sent by QATCH.

### Syntax

```text
AVG
AVG <avg_in>;<avg_out>;<step_size>;<max_drift_left_hz>;<max_drift_right_hz>;<power_point>
```

The parser accepts space, comma, or semicolon delimiters. Parameters are read
in order:

| Position | Parameter | Firmware interpretation |
|---:|---|---|
| 1 | `avg_in` | Integer input/measurement averaging count |
| 2 | `avg_out` | Integer output/peak averaging count |
| 3 | `step_size` | Integer frequency sweep step |
| 4 | `max_drift_left_hz` | Integer left tracking drift limit |
| 5 | `max_drift_right_hz` | Integer right tracking drift limit |
| 6 | `power_point` | Floating-point power/track threshold |

Sending `AVG` with no parameters reports the current values as `AVG_IN`,
`AVG_OUT`, `STEP_SIZE`, `MAX_DRIFT_HZ_L`, `MAX_DRIFT_HZ_R`, and `POWER_POINT`.
With parameters, the firmware updates the values provided and recalculates
averaging/smoothing parameters. No explicit numeric range validation is
performed in this handler. QATCH sends all six settings; shorter partial
setting lines are accepted by the parser but are not emitted by QATCH.

**Current QATCH values** (application defaults, not firmware protocol limits):
`avg_in=35`, `avg_out=5`, `step_size=3`, left/right drift limits `10000`,
`track_width_db=-1.25` converted to a linear power threshold.

## SPEED — Sweep Timing

**Used by QATCH:** measurement and calibration configuration and run-time
timing adjustments.

### Syntax

```text
SPEED <microseconds>
```

The firmware reads the integer after `SPEED ` into `swSpeed_us`. During
measurement, it uses this value as the minimum interval between emitted data
updates, in microseconds. The handler sends no reply.

For multiplex runs QATCH uses its `max_speed_multi4` setting (currently 3000);
the exact value is application configuration, not a firmware-enforced range.
Malformed or out-of-range values are not explicitly rejected by this handler.

## Frequency Sweep Configuration

**Used by QATCH:** calibration and measurement. This command has no alphabetic
verb; the first line of numeric sweep settings is parsed after the other
recognized command families.

### Standard sweep

```text
<frequency_start>;<frequency_stop>;<frequency_step>
```

The first three delimited values configure the sweep start, stop, and step.
Values are parsed as integer frequency values in hertz. Delimiters accepted
by the parser are spaces, commas, and semicolons. The firmware passes these
values to the AD9851 frequency synthesizer; its tuning-word calculation uses
the reference-clock frequency in hertz.

### Frequency hopping

```text
<start_Hz>;<stop_Hz>;<step_Hz>;<up_start_Hz>;<up_stop_Hz>;<up_step_Hz>;<down_start_Hz>;<down_stop_Hz>;<down_step_Hz>;<base_overtones_per_cycle>
```

| Position | Meaning |
|---:|---|
| 1–3 | Base sweep start, stop, step in hertz |
| 4–6 | Upper sweep start, stop, step in hertz |
| 7–9 | Lower sweep start, stop, step in hertz |
| 10 | Number of base overtones per cycle |

The first three values mark a sweep for processing. The optional upper/lower
sweep values enable hopping; values after position 10 are ignored. The
firmware handler does not validate that frequencies, ordering, or step sizes
are sensible. QATCH computes these values from device calibration data and
sends a device-specific line.

## STREAM — Start Data Stream

**Used by QATCH:** measurement and calibration serial processes.

### Syntax

```text
STREAM
```

Case-insensitive exact match. Starts streaming measurement updates and enables
the device's measurement display state. It does not send a textual
acknowledgment; measurement data follows. A later `STOP`, a stream timeout, or
serial DTR state may stop streaming.

## STOP — Stop Streaming / Controller Motion

**Used by QATCH:** measurement, calibration, and firmware-update port handling.

### Syntax

```text
STOP
```

Case-insensitive exact match. Stops measurement streaming; on a PID `0x80`
Flux controller, it also requests an active stepper to stop.

### Reply

```text
STOP
```

QATCH waits for this reply when stopping a measurement stream.

## MSGBOX — Clear Message Box

**Used by QATCH:** clears stale device message boxes during port refresh,
calibration, and measurement startup.

### Syntax

```text
MSGBOX
```

### Reply

```text
0
```

The clear form resets the TFT message-box state.

## MSGBOX — Display Message

**Used by QATCH:** calibration completion on the primary device (`j == 0`).
QATCH sends `PASS` when peak checks succeed, `ERROR` when the temperature
sensor check fails, or `FAIL` when peak detection fails. This reports the
calibration outcome; the pass message asks the operator to start and apply a
drop.

### Syntax

```text
MSGBOX [ERROR|FAIL|PASS|INFO]:<title>;<message>
MSGBOX <title>;<message>
```

The display form requires a semicolon separating title and message. The flag
selects the icon:

| Flag | Icon | QATCH use |
|---|---|---|
| `ERROR` | Error | Calibration temperature-sensor fault |
| `FAIL` | Failure | Calibration peak-detection failure |
| `PASS` | Success | Calibration peak checks passed |
| `INFO` | Information | Supported by firmware; no QATCH display-form write found |
| No flag | Error (default) | Supported by firmware; no QATCH display-form write found |

An unrecognized flag also selects the error icon. The firmware copies title
and message into fixed-size display buffers, so long text may be truncated. A
successful update replies `1`; unknown or malformed forms reply `?`. QATCH's
calibration code does not wait on this reply.

## LID — Lid Control Used by Software

**Used by QATCH:** `LID STATE` in manual cartridge mode and `LID CLOSE` in
automatic cartridge mode, during measurement and calibration preparation.

### Syntax

```text
LID STATE
LID CLOSE
```

`LID STATE` reports the current lid position. `LID CLOSE` requests a close
action. Firmware replies with `LID is OPENED`, `LID is CLOSED`, `LID CLOSED`,
or a related state message.

The entire `LID` command family requires hardware revision 3 and a primary
device. A Flux controller (`0x80`) and secondary device are rejected. The
additional service forms are listed under [LID service commands](#lid-service-and-calibration-forms).

## TEMP — Temperature Control and Calibration

**Used by QATCH:** the temperature task sends `TEMP <setpoint>` (including
`TEMP OFF`), and polls status with `TEMP ` (a trailing space and empty
setpoint). It may also write configured temperature offsets and PID tuning.
The calibration process sends `TEMP CHECK <frequency>`.

`TEMP` is explicitly rejected on PID `0x80`. For the 4x1 hardware described
by the user, the supported QATCH
workflow targets primary Port 1, which has the TEC and thermistor; selecting a
secondary device for Temp Control is unsupported. This is a hardware/software
workflow constraint: the firmware handler itself explicitly rejects PID
`0x80`, but does not contain a matching `PID_IS_SECONDARY` rejection in this
`TEMP` branch.

### Setpoint and status

```text
TEMP
TEMP <setpoint>
TEMP OFF
```

`TEMP` with no argument (including QATCH's trailing-space form `TEMP `)
returns the temperature-control status without setting a new target.
`<setpoint>` is parsed as an integer if it contains no decimal point, otherwise
as a float, and is passed to the L298NHB temperature controller.

The firmware library rounds targets to 0.25 °C and clamps them to 0–60 °C.
In QATCH's current temperature task, integer-string targets above 60 are
mapped to `OFF`, and 0 is changed to 0.25 before sending; other direct clients
use the firmware's clamp. `TEMP OFF` shuts down temperature control and starts
the cooldown UI when the L298NHB controller is active.

QATCH status replies include a set of lines such as:

* `L298NHB STATUS: <state>,<mode>` and controller setpoint/power/voltage/timing
* MAX31855 status, external/internal temperatures, and offset values
* `PID TUNING: <cool-P>,<cool-I>,<cool-D>,<heat-P>,<heat-I>,<heat-D>`

The exact set of lines depends on compile-time sensor/controller options.

### Temperature offsets

```text
TEMP _OFFSET <degrees>
TEMP =OFFSET <degrees>
TEMP -OFFSET <degrees>
TEMP +OFFSET <degrees>
TEMP ~OFFSET <degrees>
```

These forms set offsets A, B, C, H, and M, respectively, in degrees Celsius.
Offsets A and M are also copied into NVMEM and saved when NVMEM is valid;
otherwise the firmware reports a save error. The current QATCH task may send
the `=`, `-`, and `+` forms when those application constants are configured;
these are the official QATCH offset forms. `_OFFSET` and `~OFFSET` are
firmware-supported configuration forms not emitted by QATCH and are
admin-only. QATCH also writes temperature calibration bytes through the
EEPROM command.

### Temperature PID tuning — software-configured

```text
TEMP TUNE <cool_P>[,<cool_I>[,<cool_D>[,<heat_P>[,<heat_I>[,<heat_D>]]]]]
```

The handler accepts comma-separated floating-point values, up to six. It
repeats the supplied list cyclically to fill all six tuning parameters. Supply
at least one value; an empty list is not safely handled. This form is compiled
when `USE_L298NHB` is enabled. QATCH sends six values when its six tuning
constants are present; the shorter one-to-five-value forms are firmware
variants not emitted by QATCH.

### Sensor check — software calibration and admin variant

```text
TEMP CHECK
TEMP CHECK <frequency>
```

Compiled when `USE_MAX31855` is enabled. Without an argument the check starts
at 15,000,000; an explicit value is parsed with base autodetection (decimal or
`0x` hexadecimal). It reports three sweep pass details followed by peak
frequency/magnitude, start/check temperatures, and `CHECK RESULT: PASS` or
`FAIL`. The command emits four `CHECK PASS#...` sweep details followed by
peak frequency/magnitude, start/check temperatures, and the final result.
QATCH calibration sends the explicit-frequency form. Supplying a frequency
enables the faster check path, which skips running the first two sweep scales.
The no-argument form uses the 15 MHz default and is not sent by QATCH.
Secondary devices are forced to report a passing temperature comparison by
this handler.

## MULTI INIT — Multiplex Initialization Display

**Used by QATCH:** calibration begins/ends multiplex initialization mode;
device configuration also sends `MULTI INIT 0` after a PID change to refresh
the display.

### Syntax

```text
MULTI INIT START
MULTI INIT BEGIN
MULTI INIT 1
MULTI INIT STOP
MULTI INIT END
MULTI INIT 0
```

`START`, `BEGIN`, and `1` call the TFT initialize display state and reply `1`.
`STOP`, `END`, and `0` call the idle display state and reply `0`. Unknown
`MULTI` forms reply `?`. QATCH uses `MULTI INIT 1` and `MULTI INIT 0`;
`START`/`BEGIN`/`STOP`/`END` are accepted firmware synonyms not emitted by
QATCH.

## EEPROM — NVMEM Access

**Used by QATCH:** writes device PID at logical address 0 and calibration values
at logical addresses 1 and 3.

### Syntax used by QATCH

```text
EEPROM <address> <value>
```

The firmware parses the address and value using C base autodetection
(decimal/hexadecimal); the value is stored as a byte. A successful read or
write reports:

```text
EEPROM: <address-hex>=<value-hex>
```

QATCH's PID programming UI offers `0x00`, `0x01`–`0x04`, `0x0A`–`0x0D`,
`0x80`, and `0xFF`. Firmware classifies primary IDs as `0x00`, `0x01`,
`0x0A`, `0x80`, and `0xFF`; secondary IDs are `0x02`–`0x04` and `0x0B`–`0x0D`.
The UI writes the selected PID at logical address 0, and may send
`MULTI INIT 0` after it changes.

### Logical address map

The current packed `NvMem_RAM` structure is 13 bytes. `NVMEM_INVERT` is enabled:
the structure is serialized in reverse byte order at the end of EEPROM. The
command's logical address 0 maps to the PID field, not the structure's version
byte. For this build, logical address `n` maps to physical EEPROM address
`EEPROM.length() - n - 2`; logical address `-1` maps to the version byte at
the final EEPROM address.

| Logical address | NVMEM field | Meaning / supported values | Default |
|---:|---|---|---|
| `-1` | `version` | NVMEM structure version; current `NVMEM_VERSION` is `4`. Writing `0xFF` invalidates it and triggers restore-to-defaults handling. | `0x04` |
| `0` | `pid` | Port/device ID; see the PID values above. | `0xFF` |
| `1` | `OffsetA` | Always-applied thermocouple offset, signed byte encoding in 0.05 °C increments (approximately -6.35 to +6.35 °C). | `0x00` (0 °C) |
| `2` | `HW_Revision` | `0` Rev 0 (no LCD, MAX config A, 125 MHz); `1` Rev 1 (LCD, MAX config B, 125 MHz); `2` Rev 2 (30 MHz crystal with 6× multiplier); `3` Rev 3 (Rev 2 plus POGO servo/button); `0xFF` requests hardware auto-detection. | `0xFF` |
| `3` | `OffsetM` | Measurement thermocouple offset, same encoding as `OffsetA`. | `0x00` (0 °C) |
| `4` | `Ethernet_EN` | Ethernet PHY enable flag: `0` disabled, nonzero enabled when supported by the build/hardware. | `0` |
| `5` | `POGO_PosOpened1` | Servo 1 open position, `0`–`180` degrees; `0xFF` is the uninitialized sentinel. | `100` |
| `6` | `POGO_PosClosed1` | Servo 1 closed position, `0`–`180` degrees; `0xFF` is the uninitialized sentinel. | `120` |
| `7` | `POGO_PosOpened2` | Servo 2 open position, `0`–`180` degrees; `0xFF` is the uninitialized sentinel. | `0` |
| `8` | `POGO_PosClosed2` | Servo 2 closed position, `0`–`180` degrees; `0xFF` is the uninitialized sentinel. | `0` |
| `9` | `POGO_MoveDelay` | Servo step delay in milliseconds, `0`–`254`; `0xFF` is reserved. | `45` |
| `10` | `POGO_PosCurrent1` | Servo 1 current angle, `0`–`180` degrees; `0xFF` is the uninitialized sentinel. | `15` |
| `11` | `POGO_PosCurrent2` | Servo 2 current angle, `0`–`180` degrees; `0xFF` is the uninitialized sentinel. | `15` |

Servo 1 is used on Solo and Quad devices; Servo 2 is used on Flux devices.
The offset values are raw encoded bytes, not ASCII temperatures. `0xFF` is
also decoded as zero by the offset conversion helper; treat it as the
uninitialized sentinel where the NVMEM structure uses it.

The parser accepts base-autodetected integer address/value text and stores the
value as a byte. A successful read or write reports `EEPROM: <address-hex>=<value-hex>`.
QATCH writes logical addresses 0, 1, and 3; other field accesses are direct
configuration/service operations. The in-structure logical addresses are
`-1` through `11`. This is not a bounds-checked memory API: addresses outside
that range can access unrelated EEPROM bytes. Use only the listed addresses,
and take care with persistent writes.

## IDENTIFY — Identify Device

**Used by QATCH:** device identify toggle.

### Syntax

```text
IDENTIFY
```

Case-insensitive exact match. Each command toggles the identify state; the
firmware automatically ends an active identify state after 60 seconds.

### Reply

```text
1
```

when enabled, or:

```text
0
```

when disabled.

## PROGRAM — Enter Firmware Update Mode

**Used by QATCH:** firmware updater.

### Syntax

```text
PROGRAM
```

Case-insensitive exact match. The firmware exits the normal command loop and
enters its FlasherX v2.4 firmware-update path. The entry banner identifies
FlasherX, warns about firmware flashing, and reports the target and flash
buffer. The local source describes serial transfer of Intel HEX data. This
command reference documents the entry point only; it does not specify the
subsequent bootloader transfer dialog or line sequence.

**Caution:** firmware flashing can render a device unusable if the wrong or
corrupt image is sent. Use the QATCH updater or a firmware-compatible
FlasherX procedure; do not treat `PROGRAM` as a normal run command.

## STEP, TEC, and PROBE — Flux Controller I/O

**Used by QATCH:** the Flux-controller UI sends a sequence of `TEC`, `PROBE`,
and `STEP` commands to the controller. These commands are only accepted when the device PID is `0x80`. They do not
address a normal 4x1 sensor device.

### STEP

```text
STEP <value>
STEP +<distance>
STEP -<distance>
```

Requires the stepper build (enabled in the current firmware) and PID `0x80`.
`STEP 0` homes the stepper. Values 1–6 select six predefined positions.
Explicitly positive values such as `STEP +20` are relative positive movement;
other signed distances outside the 1–6 preset cases are added to the current
position. The firmware reports the destination and later reports stepper
completion as `Stepper: DONE!`. If the home switch or serial input interrupts
homing, the reply indicates that result.

The actual preset coordinates depend on the controller's compiled step-size
and hardware configuration. Do not infer a physical distance from a numeric
argument without that configuration.

QATCH's Flux-controller UI sends only the home/preset values 0–6. Relative
distance forms are accepted by the firmware but are not emitted by QATCH.
The parser uses `toInt()`; malformed numeric text can become zero and invoke
homing rather than being rejected.

### TEC

```text
TEC
TEC NONE
TEC ALL
TEC L
TEC C
TEC R
TEC L, C
TEC C, R
TEC L, C, R
```

`TEC` with no selection reads current left/center/right output states without
changing them. `NONE` switches all three off; `ALL` switches all three on.
Otherwise the named output letters select the outputs to turn on, and each
unspecified output is set off. The firmware returns:

```text
TEC: <L>, <C>, <R>
```

Each state is 0 or 1. When selecting multiple outputs, separate the letters
with comma-space (for example `TEC L, C`); the parser searches for a space
before each output letter. QATCH's Flux-controller UI sends selected L/C/R
combinations to move the multiplexer; read-only `TEC`, `NONE`, and `ALL` are
firmware-supported variants not emitted by that UI. This is a hardware
relay-output command, not the normal Q-1 temperature setpoint PID command.

### PROBE

```text
PROBE
PROBE NONE
PROBE ALL
PROBE 1
PROBE 1, 2
PROBE 1, 2, 3
...
PROBE 1, 2, 3, 4, 5, 6
```

`PROBE` with no selection reads six outputs without changing them. `NONE`
switches all off; `ALL` switches all on. Otherwise the listed probe numbers
are switched on and unlisted outputs are switched off. QATCH's Flux-controller
UI sends a single selected number from 1 to 6. For multiple outputs, use a
space after commas (for example `PROBE 1, 2`); the parser searches for a
space-number token. The read-only, `NONE`, and
`ALL` forms are firmware-supported variants not emitted by the UI. The
firmware returns:

```text
PROBE: <1>, <2>, <3>, <4>, <5>, <6>
```

Each state is 0 or 1. These controller commands can energize physical outputs;
use only with the intended Flux-controller hardware and wiring.

# Unofficial Administration and Configuration Commands

The following command forms are accepted by the firmware, but no matching
serial write was found in the checked-in QATCH software. They are documented
for controlled service/configuration use, not as supported application
workflows.

## SYNC — Time Synchronization

**Availability:** Teensy 4.1 build only. QATCH has no serial call site for
these forms.

### Syntax

```text
SYNC
SYNC NOW
SYNC STATUS
```

`SYNC` and `SYNC NOW` request an immediate time synchronization by resetting
the last-receive synchronization timestamp. `SYNC STATUS` reports current
network-time state, role, packet counts, last transmit/receive times, elapsed
time, next synchronization, system time, and drift. Additional correction
fields may appear under the relevant compile-time temperature-correction
option. The immediate forms do not provide a dedicated acknowledgment.

## SLEEP — Display Sleep

### Syntax

```text
SLEEP
```

Starts the sleep timer and immediately draws the TFT screensaver. No explicit
reply is sent.

## ERROR — Force or Clear Error State

### Syntax

```text
ERROR FORCE
ERROR FORCE 1
ERROR FORCE 2
ERROR FORCE 3
ERROR CLEAR
ERROR CLEAR 1
ERROR CLEAR 2
ERROR CLEAR 3
```

The command suffix selects which internal flags are changed:

| Suffix | Effect |
|---|---|
| `1` | Force-error flag |
| `2` | Hardware-error flag |
| `3` or omitted | Both flags |

`FORCE` sets the selected flags and replies `1`; `CLEAR` clears them and
replies `0`. In the implementation, any trailing suffix other than `1` or `2`
also selects both flags. An unrecognized action replies `?`. This is a
diagnostic state injection command; it does not repair hardware faults.

## LID Service and Calibration Forms

**Availability:** hardware revision 3, primary device only. `STATE` and
`CLOSE` are the software-used forms; the other forms below are not sent by
QATCH.

### Lid actions

```text
LID OPEN
LID CLOSE
LID STATE
```

`OPEN`/`CLOSE` queue servo movement unless the lid is already at the requested
state. Replies report the resulting/already-current state. `STATE` replies
`LID is OPENED` or `LID is CLOSED`.

### Hold/release servo

```text
LID HOLD ON
LID HOLD OFF
LID HOLD <angle>
```

`ON` attaches the servo(s), restores the last saved positions, and replies `1`.
`OFF` detaches them and replies `0`. `<angle>` is an integer from 0 to 180; it
writes that angle to both servo outputs, replies `LID HOLD @ <angle>`, and
saves the current servo positions when NVMEM is valid. Numeric angles outside
that range reply `?`. The parser uses `toInt()`, so non-numeric text can parse
as zero and move the servos to 0 rather than being rejected.

### Calibration

```text
LID CAL
LID CAL DEFAULT
LID CAL RESET
LID CAL <opened_1>,<closed_1>,<opened_2>,<closed_2>,<delay_ms>
LID CAL <opened_1>,<closed_1>,<delay_ms>
```

`LID CAL` reads the five stored values. `DEFAULT` and `RESET` restore compiled
defaults. The five-value form sets servo 1 open/closed angles, servo 2
open/closed angles, and per-step move delay. The three-value form copies the
first servo's open/closed values to the second servo and uses the final value
as the delay.

Firmware source documents angle ranges 0–180 degrees and delay range 0–254 ms.
Use exactly three or five values: other arities are not safely handled by the
current parser. Valid data is written to NVMEM and saved when possible.

### Switch/cache diagnostics

```text
LID SWITCH
LID CACHE
```

`SWITCH` reports the lid switch as `LID SWITCH: [NOT ]PRESSED (<raw>)`.
`CACHE` reports the primary servo-1 minimum, current, and maximum values as
`MIN/NOW/MAX: <min>/<current>/<max>`.

## TEMP Service-Only Forms

The `TEMP` family is used by QATCH for setpoint, status, offsets, tuning, and
calibration. The following accepted forms have no corresponding QATCH send
call in the inspected source:

```text
TEMP ON
TEMP HEAT
TEMP COOL
```

`ON` wakes the L298NHB when enabled and turns on the temperature circuit.
`HEAT` and `COOL` select the controller's heating or cooling direction.
These are not substitutes for the QATCH `TEMP <setpoint>` control workflow.

## EEPROM Read and Raw Write

**Caution:** this command exposes raw EEPROM/NVMEM addressing. The handler
maps a logical address into EEPROM and writes a byte; it does not present a
safe general-purpose bounds-checked memory API.

### Syntax

```text
EEPROM <address>
EEPROM <address> <value>
```

Without a value, reads and reports the addressed byte. With a value, writes
the byte, conditionally reinitializes NVMEM for addresses in the NVMEM region,
and reports the result in hexadecimal. Address and value parsing use base
autodetection. QATCH's calls write logical addresses 0, 1, and 3; direct reads
and writes to the other NVMEM fields are admin/configuration operations.
Address bounds are not checked; see the logical address map above.

The firmware source contains a maintenance note that
`EEPROM -1 0xFF` clears the NVMEM version byte to trigger restoration of
defaults. This is a reset operation, not a normal configuration example.

# Measurement Stream Data

The current measurement path emits ASCII semicolon-separated records. The
firmware source formats the current record as:

```text
QI;<sequence>;<time_100us>;<peak_magnitude>;<peak_frequency_scaled>;<tec_state_power>;<ambient_C>;<temperature_C>
```

Field order is:

| Field | Meaning |
|---|---|
| `QI` | Record format tag |
| `sequence` | Sample sequence counter |
| `time_100us` | Elapsed stream time in 100-microsecond ticks |
| `peak_magnitude` | Averaged peak magnitude |
| `peak_frequency_scaled` | Averaged peak frequency divided by 100 in firmware |
| `tec_state_power` | Temperature-controller state multiplied by controller power |
| `ambient_C` | Ambient temperature value |
| `temperature_C` | External temperature, rounded to the firmware resolution |

Fields are terminated by LF. QATCH's current serial reader accepts the
eight-field form and also recognizes a six-field legacy record. Calibration
spectra use a separate encoded response format; that binary sweep payload is
not the ASCII measurement record described above.

# Error Handling and Safety Notes

* There is no global success/error token. Use each command's documented reply;
  configuration commands such as `SPEED` can be silent.
* `HW_CONFIG_ERROR` replies identify PID/feature mismatches. For example,
  `TEMP` is rejected on PID `0x80`; `STEP`, `TEC`, and `PROBE` are rejected
  unless PID `0x80` is configured.
* Several parsers use permissive integer/float conversion and do not validate
  malformed values. Send only documented argument counts and formats.
* `EEPROM` writes are persistent and can invalidate device configuration.
  Avoid arbitrary addresses; use the QATCH configuration workflow.
* `STEP`, `TEC`, and `PROBE` control physical outputs. They are not intended
  for ordinary sensor-port serial sessions.
* `PROGRAM` changes the device to a firmware-flashing path. Use only a
  matching firmware image and compatible FlasherX procedure.
* This manual describes source-supported syntax and guards; it does not
  replace device-specific service procedures.

# Source References

Firmware command parser and transport:

* [`main.cpp`](../src/main.cpp#L1216) — serial command loop and newline
  parsing. Command handlers: [`VERSION`/`INFO`](../src/main.cpp#L1556),
  [`MULTI`](../src/main.cpp#L1624), [`MSGBOX`](../src/main.cpp#L1654),
  [`SYNC`](../src/main.cpp#L1697), [`TEMP`](../src/main.cpp#L1741),
  [`LID`](../src/main.cpp#L2151), [`EEPROM`](../src/main.cpp#L2333),
  [`PROGRAM`](../src/main.cpp#L2371), [`SPEED`/`AVG`](../src/main.cpp#L2391),
  [`STREAM`/`STOP`](../src/main.cpp#L2440),
  [`SLEEP`/`IDENTIFY`](../src/main.cpp#L2485),
  [`ERROR`](../src/main.cpp#L2514), [`STEP`](../src/main.cpp#L2559),
  [`TEC`](../src/main.cpp#L2602), [`PROBE`](../src/main.cpp#L2672),
  [sweep input parsing](../src/main.cpp#L2785), and
  [measurement record output](../src/main.cpp#L3318).
* [`L298NHB.cpp`](../lib/L298NHB/L298NHB.cpp#L79) — PID tuning;
  [`L298NHB.cpp`](../lib/L298NHB/L298NHB.cpp#L173) — setpoint clamping and
  resolution.
* [`NvMem.h`](../lib/NvMem/NvMem.h#L57) — NVMEM field order, structure version,
  hardware revisions, defaults, and field constraints;
  [`NvMem.cpp`](../lib/NvMem/NvMem.cpp#L44) — default values and serialization.
* [`main.cpp`](../src/main.cpp#L813) — signed temperature-offset byte
  conversion; [`main.cpp`](../src/main.cpp#L2333) — EEPROM logical-address
  translation and read/write handling.
* [`AD9851.cpp`](../lib/AD9851/AD9851.cpp#L93) — frequency-to-tuning-word
  conversion.
* [`FlasherX.cpp`](../lib/FlasherX/FlasherX.cpp#L1) — FlasherX version and
  Intel HEX update path.

QATCH call sites used to assign official classifications:

* [`Serial.py`](../../QATCH/processors/Serial.py#L396) — lid, measurement
  configuration, streaming, and stopping.
* [`Calibration.py`](../../QATCH/processors/Calibration.py#L466) — lid,
  multiplex init, and calibration serial operations;
  [`Calibration.py`](../../QATCH/processors/Calibration.py#L1157) — primary-device
  calibration result messages.
* [`mainWindow.py`](../../QATCH/ui/mainWindow.py#L3958) — `IDENTIFY`;
  [`mainWindow.py`](../../QATCH/ui/mainWindow.py#L4302) — PID and EEPROM
  configuration; [`mainWindow.py`](../../QATCH/ui/mainWindow.py#L9073) —
  temperature command.
* [`mainWindow_ui.py`](../../QATCH/ui/mainWindow_ui.py#L3539) — Flux
  controller `TEC`, `PROBE`, and `STEP` sequence.
* [`fwUpdater.py`](../../QATCH/common/fwUpdater.py#L486) — `STOP`,
  `VERSION`, `INFO`, and `PROGRAM` updater interactions.
* [`constants.py`](../../QATCH/core/constants.py#L134) — QATCH measurement
  defaults, PID tuning values, serial baud, and multiplex sweep timing.

