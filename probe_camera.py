import time
import cv2
from libcamera import Transform
from picamera2 import Picamera2

picam2 = Picamera2()
# Remove transform=... if you physically flipped the camera module right-side up
config = picam2.create_still_configuration(
    main={"size": (640, 480), "format": "RGB888"},
    transform=Transform(hflip=1, vflip=1),
)
picam2.configure(config)
picam2.start()
time.sleep(1.5)

try:
    picam2.autofocus_cycle()
except Exception:
    pass

t0 = time.perf_counter()
frame_rgb = picam2.capture_array()
dt_ms = (time.perf_counter() - t0) * 1000.0

cv2.imwrite("test_frame.jpg", cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
picam2.stop()
print(f"Captured shape: {frame_rgb.shape} in {dt_ms:.1f} ms -> saved test_frame.jpg")
