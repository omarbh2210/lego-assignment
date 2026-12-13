import sys, os, time
import cv2
from libcamera import Transform
from picamera2 import Picamera2

FLIP_180 = True  # Set to False if camera is physically right-side up
DELAY_SEC = 5    # Seconds between each photo

if len(sys.argv) < 3 or sys.argv[1] not in ("train", "test"):
    print("Usage: python3 capture_dataset.py <train|test> <state> [num_shots]")
    sys.exit(1)

split = sys.argv[1]
state = sys.argv[2]
num_shots = int(sys.argv[3]) if len(sys.argv) > 3 else (10 if split == "train" else 5)

out_dir = f"data/{split}"
os.makedirs(out_dir, exist_ok=True)

picam2 = Picamera2()
cfg_kwargs = {"main": {"size": (640, 480), "format": "RGB888"}}
if FLIP_180:
    cfg_kwargs["transform"] = Transform(hflip=1, vflip=1)
picam2.configure(picam2.create_still_configuration(**cfg_kwargs))
picam2.start()
time.sleep(1.5)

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
    time.sleep(0.3)

print(f"\n=== Capturing {num_shots} '{split}' images for '{state}' ({DELAY_SEC}s between shots) ===")
for i in range(1, num_shots + 1):
    for sec in range(DELAY_SEC, 0, -1):
        print(f"  [{i}/{num_shots}] Rebuild '{state}' & clear hands... {sec}s ", end="\r", flush=True)
        time.sleep(1.0)

    frame_rgb = picam2.capture_array()
    filename = f"{out_dir}/{split}_{state}_{i:02d}.jpg"
    cv2.imwrite(filename, cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
    print(f"  [{i}/{num_shots}] Saved {filename}                      ")

picam2.stop()
print(f"Done: {num_shots} images saved for '{split}/{state}'.")