import sys
import json
import time
from pathlib import Path
import cv2
import joblib
import numpy as np
from libcamera import Transform
from picamera2 import Picamera2

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))
from features import extract_image_features

FLIP_180 = True
TARGET_SEQUENCE = ["stage1", "stage2", "stage3"]
CONFIDENCE_WARN = 0.55
STATE_FILE = ROOT_DIR / "models" / "sequence_state.json"

try:
    from sense_hat import SenseHat
    sense = SenseHat()
except Exception:
    sense = None

bundle = joblib.load(ROOT_DIR / "models" / "model_bundle.joblib")
model = bundle["model"]
bg_lab = bundle["bg_lab"]
known_states = set(bundle["states"])

def load_seq_state():
    if STATE_FILE.exists():
        try:
            data = json.loads(STATE_FILE.read_text())
            return int(data.get("step_idx", 0)), data.get("last_valid_stage", None)
        except Exception:
            pass
    return 0, None

def save_seq_state(step_idx, last_valid_stage):
    STATE_FILE.write_text(json.dumps({"step_idx": step_idx, "last_valid_stage": last_valid_stage}))

def init_camera():
    picam2 = Picamera2()
    cfg_kwargs = {"main": {"size": (640, 480), "format": "RGB888"}}
    if FLIP_180:
        cfg_kwargs["transform"] = Transform(hflip=1, vflip=1)
    picam2.configure(picam2.create_still_configuration(**cfg_kwargs))
    picam2.start()
    time.sleep(1.2)
    try:
        picam2.autofocus_cycle()
    except Exception:
        pass

    meta = picam2.capture_metadata()
    controls = {}
    if "ExposureTime" in meta and "AnalogueGain" in meta:
        controls.update({"AeEnable": False, "ExposureTime": meta["ExposureTime"], "AnalogueGain": meta["AnalogueGain"]})
    if "ColourGains" in meta:
        controls.update({"AwbEnable": False, "ColourGains": meta["ColourGains"]})
    if "LensPosition" in meta:
        controls.update({"AfMode": 0, "LensPosition": meta["LensPosition"]})
    if controls:
        picam2.set_controls(controls)
        time.sleep(0.2)
    return picam2

def calibrate_live_background(picam2):
    acc = None
    for _ in range(3):
        rgb = picam2.capture_array()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        blur = cv2.GaussianBlur(bgr, (5, 5), 0)
        lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
        acc = lab if acc is None else acc + lab
        time.sleep(0.1)
    return acc / 3.0

def update_sequence(pred, step_idx, last_valid_stage):
    total_steps = len(TARGET_SEQUENCE)
    if pred == "empty":
        return 0, None, "RESET (empty scene detected)", (0, 0, 50)
    if pred == "invalid":
        return step_idx, last_valid_stage, f"REJECTED (invalid build — progress kept at {step_idx}/{total_steps})", (255, 0, 0)
    if pred == last_valid_stage:
        return step_idx, last_valid_stage, f"UNCHANGED (repeated '{pred}' — progress kept at {step_idx}/{total_steps})", (180, 180, 0)

    if step_idx < total_steps and pred == TARGET_SEQUENCE[step_idx]:
        step_idx += 1
        last_valid_stage = pred
        if step_idx == total_steps:
            return step_idx, last_valid_stage, f"SEQUENCE COMPLETE! ({step_idx}/{total_steps})", (0, 255, 0)
        return step_idx, last_valid_stage, f"ADVANCE ('{pred}' accepted -> step {step_idx}/{total_steps})", (0, 140, 255)

    expected = TARGET_SEQUENCE[step_idx] if step_idx < total_steps else "empty (to reset)"
    return step_idx, last_valid_stage, f"WRONG ORDER (expected '{expected}', got '{pred}' — progress kept at {step_idx}/{total_steps})", (255, 80, 0)

def capture_and_classify(picam2, active_bg_lab, step_idx, last_valid_stage):
    t0 = time.perf_counter()
    frame_rgb = picam2.capture_array()
    t1 = time.perf_counter()

    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    feats, mask = extract_image_features(frame_bgr, active_bg_lab, return_mask=True)
    feats_2d = feats.reshape(1, -1)
    t2 = time.perf_counter()

    cv2.imwrite(str(ROOT_DIR / "last_capture.jpg"), frame_bgr)
    cv2.imwrite(str(ROOT_DIR / "last_mask.png"), mask)

    pred = model.predict(feats_2d)[0]
    conf_str = ""
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(feats_2d)[0]
        max_p = float(np.max(probs))
        warn = " [LOW CONFIDENCE]" if max_p < CONFIDENCE_WARN else ""
        conf_str = f" (conf={max_p*100:.1f}%{warn})"
    t3 = time.perf_counter()

    cap_ms = (t1 - t0) * 1000.0
    feat_ms = (t2 - t1) * 1000.0
    clf_ms = (t3 - t2) * 1000.0
    tot_ms = (t3 - t0) * 1000.0

    step_idx, last_valid_stage, msg, rgb = update_sequence(pred, step_idx, last_valid_stage)
    save_seq_state(step_idx, last_valid_stage)

    if sense is not None:
        sense.clear(*rgb)

    print(f"Predicted: {pred:8s}{conf_str} | {msg}")
    print(f"Timing:    capture={cap_ms:.1f} ms | features={feat_ms:.1f} ms | classify={clf_ms:.2f} ms | total={tot_ms:.1f} ms\n")
    return step_idx, last_valid_stage

if __name__ == "__main__":
    single_shot = "--once" in sys.argv
    if "--reset" in sys.argv:
        save_seq_state(0, None)
        print("Sequence state reset to 0/3.")
        sys.exit(0)

    picam2 = init_camera()
    print(f"Loaded {bundle['model_name']} (test acc: {bundle['test_accuracy']*100:.1f}%)")
    print(f"Target Sequence: {' -> '.join(TARGET_SEQUENCE)}")

    try:
        if single_shot:
            step_idx, last_valid_stage = load_seq_state()
            capture_and_classify(picam2, bg_lab, step_idx, last_valid_stage)
        else:
            ans = input("Clear stage (EMPTY) and press ENTER to calibrate live background (or type 'skip'): ").strip().lower()
            if ans != "skip":
                bg_lab = calibrate_live_background(picam2)
                print("Live background calibrated from current empty scene.")
            step_idx, last_valid_stage = 0, None
            save_seq_state(0, None)
            print("Press ENTER over SSH to capture & classify a still image (Ctrl+C to exit).\n")
            while True:
                input("Ready -> press ENTER to capture... ")
                step_idx, last_valid_stage = capture_and_classify(picam2, bg_lab, step_idx, last_valid_stage)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        picam2.stop()
        if sense is not None:
            sense.clear()