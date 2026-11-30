"""One variant, one process, one capture.

HighResShot silently stops honouring requests after a few captures in one editor session
(verified twice: the shot counter stays at the same file index while the harness happily
advances). Rather than fight it, every variant gets its own editor process and takes exactly
one screenshot. The camera is pinned explicitly, the editor's visualisation is switched off
first, and the variant is described by a small file the driver writes:

    E:\\ConveyanceSpline\\_ntmo_ab\\variant.txt
        <tag>
        <cvar> <value>
        ...

The tag names the output file, which is how the driver pairs pixels with settings.
"""

import os

import unreal

ROOT = r"E:\ConveyanceSpline"
ABDIR = os.path.join(ROOT, "_ntmo_ab")
SHOT_DIRS = [
    os.path.join(ROOT, "UE_ConveyanceSpline", "Saved", "Screenshots", "WindowsEditor"),
    os.path.join(ROOT, "UE_ConveyanceSpline", "Saved", "Screenshots", "Windows"),
]
RES = "1920x1080"
MAP = "/Game/Underground/Maps/Main_Level"

MAIN_CAM_LOC = (352.071661, -166.714743, 163.451267)
MAIN_CAM_ROT = (0.816319, 13.405193, 0.0)

HIDE_OVERLAYS = [
    "ShowFlag.Billboards", "0",
    "ShowFlag.CompositeEditorPrimitives", "0",
    "ShowFlag.LightRadius", "0",
    "ShowFlag.LightInfluence", "0",
]

PIN_CAMERA = True
OPEN_WAIT = 7.0
# 20 s was not enough for the editor's auto-exposure to settle before the shot, and the leftover
# drift is what produced the spread of mean-linear-Y values this session (0.0181 / 0.0208 / 0.0217
# / 0.0225 / 0.0281 / 0.0321 / 0.0329 / 0.0350 / 0.0419 / 0.0505 on the same scene, same camera).
# That spread is larger than several of the effects being measured, and it is what invalidated
# 1.1.63/1.1.64: two captures 0.564 stops apart were read as a plugin error when they were a
# convergence difference. 45 s, and the same-configuration duplicate in every batch, so the
# residual spread is measured instead of assumed.
SETTLE = 45.0
SHOT_WAIT = 4.0
# A HighResShot request that arrives while the new shader map is still compiling is
# dropped silently: three of four fresh processes in one batch each issued one and none of
# them wrote a file, while the fourth (first one with warm shader cache) did. Re-issuing is
# cheaper than re-running the payload, so the shot stage now retries.
SHOT_RETRIES = 3
SHOT_RETRY_WAIT = 5.0

_s = {"t": 0.0, "handle": None, "stage": 0, "stage_t": 0.0, "base": 0}


def _say(msg):
    print("[NTMOONE] " + msg)


def _exec(cmd):
    try:
        unreal.SystemLibrary.execute_console_command(None, cmd)
    except Exception as exc:
        _say("exec '{}' failed: {}".format(cmd, exc))


def _cv(name, value):
    _exec("{} {}".format(name, value))


def _read_variant():
    tag, cvars = "shot", []
    try:
        with open(os.path.join(ABDIR, "variant.txt"), "r", encoding="utf-8") as fh:
            lines = [ln.strip() for ln in fh if ln.strip()]
        if lines:
            tag = lines[0]
            cvars = lines[1:]
            global MAP
            for c in list(cvars):
                if c.upper().startswith("MAP "):
                    MAP = c[4:].strip()
                    cvars.remove(c)
    except Exception as exc:
        _say("variant file unreadable: {}".format(exc))
    return tag, cvars


TAG, CVARS = _read_variant()


def _shot_count():
    n = 0
    for d in SHOT_DIRS:
        try:
            n += len([f for f in os.listdir(d) if f.startswith("HighresScreenshot")])
        except Exception:
            pass
    return n


def _stage_open():
    try:
        unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).load_level(MAP)
        _say("loaded " + MAP)
    except Exception as exc:
        _say("load_level failed: {}".format(exc))
    _cv("r.VSync", 0)
    for i in range(0, len(HIDE_OVERLAYS), 2):
        _cv(HIDE_OVERLAYS[i], HIDE_OVERLAYS[i + 1])


def _repin(tag):
    """Apply the recorded pose and log what the viewport actually reports afterwards."""
    cam_file = os.path.join(ABDIR, "cam_" + MAP.replace("/", "_") + ".txt")
    if not os.path.exists(cam_file):
        return
    try:
        with open(cam_file, "r", encoding="utf-8") as fh:
            v = [float(x) for x in fh.read().split()]
    except Exception as exc:
        _say("{} pin file unreadable: {}".format(tag, exc))
        return
    try:
        sub = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
        for _try in range(3):
            sub.set_level_viewport_camera_info(
                unreal.Vector(v[0], v[1], v[2]),
                unreal.Rotator(pitch=v[3], yaw=v[4], roll=v[5]), "")
            loc, rot = sub.get_level_viewport_camera_info("")
            got = [loc.x, loc.y, loc.z, rot.pitch, rot.yaw, rot.roll]
            worst = max(abs(g - w) for g, w in zip(got, v))
            if worst < 0.05:
                _say("{} camera verified {:.3f} {}".format(
                    tag, worst, " ".join("{:.2f}".format(g) for g in got)))
                return True
            _say("{} camera drifted by {:.2f}, re-pinning".format(tag, worst))
        _say("{} camera WOULD NOT HOLD -- capture may be misframed".format(tag))
        return False
    except Exception as exc:
        _say("{} repin failed: {}".format(tag, exc))
        return False


def _stage_camera():
    # The camera the editor restores per map IS the pose the picture is judged on, so it is
    # left alone. Hard-coding one map's coordinates and applying them to another map was the
    # bug: every Lvl_ThirdPerson capture was framed from a Main_Level viewpoint.
    if PIN_CAMERA:
        # Per-map camera: recorded from the editor the first time a map is captured, then
        # re-applied on every later run. Hard-coding one map's pose is what framed
        # Lvl_ThirdPerson from a Main_Level viewpoint; letting the editor restore it is what
        # silently invalidated three A/B pairs after the viewport was moved by hand.
        cam_file = os.path.join(ABDIR, "cam_" + MAP.replace("/", "_") + ".txt")
        try:
            sub = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
            if os.path.exists(cam_file):
                with open(cam_file, "r", encoding="utf-8") as fh:
                    v = [float(x) for x in fh.read().split()]
                sub.set_level_viewport_camera_info(
                    unreal.Vector(v[0], v[1], v[2]),
                    unreal.Rotator(pitch=v[3], yaw=v[4], roll=v[5]), "")
                _say("camera pinned to recorded pose {}".format(v))
            else:
                loc, rot = sub.get_level_viewport_camera_info("")
                with open(cam_file, "w", encoding="utf-8") as fh:
                    fh.write("{} {} {} {} {} {}".format(
                        loc.x, loc.y, loc.z, rot.pitch, rot.yaw, rot.roll))
                _say("camera pose RECORDED for this map: {}".format(cam_file))
        except Exception as exc:
            _say("camera pin failed: {}".format(exc))
    else:
        try:
            sub = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
            loc, rot = sub.get_level_viewport_camera_info("")
            _say("using restored camera loc={} rot={}".format(loc, rot))
        except Exception as exc:
            _say("camera read failed: {}".format(exc))
    for i in range(0, len(HIDE_OVERLAYS), 2):
        _cv(HIDE_OVERLAYS[i], HIDE_OVERLAYS[i + 1])
        # Game view -- what the G key does: no gizmo, no axis indicator, no billboards, no
        # selection, no editor primitives. Show flags alone were not enough, the captures still
        # had the RGB axis widget in the bottom-left corner.
        try:
            sub.editor_set_game_view(True, "")
            _say("game view ON")
        except Exception as exc:
            _say("game view failed: {}".format(exc))
    for c in CVARS:
        _cv_parts = c.split(None, 1)
        if len(_cv_parts) == 2:
            _cv(_cv_parts[0], _cv_parts[1])
            _say("set {}".format(c))


def _stage_shot():
    # Re-pin immediately before the shot and read the pose back. The viewport is someone's
    # editor: a hand on the mouse during a batch silently reframed two shrine captures, and a
    # moved camera is indistinguishable from a tone-curve difference once it is a PNG. The
    # readback goes into the log so a capture can be proven to be on the pinned pose instead
    # of assumed to be.
    _repin("pre-shot")
    before = _shot_count()
    _s["base"] = before
    _s["tries"] = 0
    _cv("HighResShot", RES)
    _say("SHOT {} issued at index {}".format(TAG, before))


def _stage_retry():
    if _shot_count() > _s.get("base", 0):
        _say("shot landed after {} retr(y/ies)".format(_s.get("tries", 0)))
        return
    if _s.get("tries", 0) >= SHOT_RETRIES:
        _say("shot never landed after {} retries".format(SHOT_RETRIES))
        return
    _s["tries"] = _s.get("tries", 0) + 1
    _cv("HighResShot", RES)
    _say("re-issued HighResShot (try {})".format(_s["tries"]))


def _stage_done():
    _say("DONE " + TAG)


_STAGES = [(0.5, _stage_open), (OPEN_WAIT, _stage_camera), (SETTLE, _stage_shot)]
for _i in range(SHOT_RETRIES + 1):
    _STAGES.append((SHOT_WAIT if _i == 0 else SHOT_RETRY_WAIT, _stage_retry))
_STAGES.append((SHOT_RETRY_WAIT, _stage_done))


def _tick(delta_seconds):
    dt = delta_seconds if delta_seconds and delta_seconds > 0 else 1.0 / 60.0
    dt = min(dt, 0.25)
    _s["t"] += dt
    _s["stage_t"] += dt

    idx = _s["stage"]
    if idx >= len(_STAGES):
        return
    need, action = _STAGES[idx]
    if _s["stage_t"] < need:
        return
    _s["stage"] = idx + 1
    _s["stage_t"] = 0.0
    try:
        action()
    except Exception as exc:
        _say("stage {} failed: {}".format(idx, exc))
    if _s["stage"] >= len(_STAGES):
        try:
            unreal.unregister_slate_post_tick_callback(_s["handle"])
        except Exception:
            pass


def _start():
    _say("variant {}".format(TAG))
    _s["handle"] = unreal.register_slate_post_tick_callback(_tick)


_start()
