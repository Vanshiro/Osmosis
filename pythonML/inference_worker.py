"""
inference_worker.py

Persistent Python process that loads YOLOv11, SAM2, and MediaPipe
HandLandmarker ONCE at startup, then services inference requests sent
from the C++ side over stdin/stdout for the lifetime of the program.

Protocol (all little-endian):
  Request  (C++ -> Python, via stdin):
      4 bytes : uint32 length of JSON header
      N bytes : JSON header, e.g. {"cmd": "detect", "frame_bytes": 921600}
      M bytes : raw frame bytes (e.g. JPEG-encoded, length given above)

  Response (Python -> C++, via stdout):
      4 bytes : uint32 length of JSON payload
      N bytes : JSON payload with results

  A "cmd": "shutdown" request cleanly ends the loop.
"""

import sys
import json
import struct
import numpy as np
import cv2
from huggingface_hub import hf_hub_download

# --- Model imports (uncomment/adjust once each package is installed) ---
# from ultralytics import YOLO
# from sam2.build_sam import build_sam2
# from sam2.sam2_image_predictor import SAM2ImagePredictor
# import mediapipe as mp

# --- Hugging Face Hub repo holding your trained/downloaded weights ---
# Replace with your actual username/repo-name from the upload step.
HF_REPO_ID = "your-username/osmosis-models"


def get_model_path(filename: str) -> str:
    """Downloads filename from the HF Hub repo if not already cached
    locally, and returns the local filesystem path to it. huggingface_hub
    caches downloads under ~/.cache/huggingface/hub by default, so this
    only actually downloads once per machine - subsequent runs are instant."""
    log(f"Fetching {filename} from Hugging Face Hub ({HF_REPO_ID})...")
    path = hf_hub_download(repo_id=HF_REPO_ID, filename=filename)
    log(f"  -> cached at {path}")
    return path


def log(msg: str) -> None:
    """Debug logging MUST go to stderr - stdout is reserved for the protocol."""
    print(msg, file=sys.stderr, flush=True)


def read_exact(stream, n: int) -> bytes:
    """Read exactly n bytes from a binary stream, or raise if the pipe closed."""
    buf = b""
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("stdin closed - C++ side likely exited")
        buf += chunk
    return buf


def read_request(stream):
    header_len = struct.unpack("<I", read_exact(stream, 4))[0]
    header = json.loads(read_exact(stream, header_len))
    frame_bytes = header.get("frame_bytes", 0)
    frame_data = read_exact(stream, frame_bytes) if frame_bytes else b""
    return header, frame_data


def write_response(stream, payload: dict) -> None:
    data = json.dumps(payload).encode("utf-8")
    stream.write(struct.pack("<I", len(data)))
    stream.write(data)
    stream.flush()


def decode_frame(frame_bytes: bytes, width: int, height: int) -> np.ndarray:
    """Raw BGR bytes, no compression - reshape directly. width/height
    come from the request header (set by the C++ side from cv::Mat)."""
    arr = np.frombuffer(frame_bytes, dtype=np.uint8)
    return arr.reshape((height, width, 3))


class ModelBundle:
    """Loads all three models once. Load time here is the whole reason
    we keep this process alive instead of spawning per-frame."""

    def __init__(self):
        log("Loading YOLOv11...")
        yolo_path = get_model_path("yolo11_trained.pt")
        # self.yolo = YOLO(yolo_path)

        log("Loading SAM2...")
        sam2_checkpoint = get_model_path("sam2_hiera_tiny.pt")
        sam2_config = get_model_path("sam2_hiera_t.yaml")
        # sam2_model = build_sam2(sam2_config, sam2_checkpoint)
        # self.sam2_predictor = SAM2ImagePredictor(sam2_model)

        log("Loading MediaPipe HandLandmarker...")
        hand_model_path = get_model_path("hand_landmarker.task")
        # base_options = mp.tasks.BaseOptions(model_asset_path=hand_model_path)
        # options = mp.tasks.vision.HandLandmarkerOptions(base_options=base_options)
        # self.hand_landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)

        log("All models loaded.")

    def detect_yolo(self, frame: np.ndarray) -> dict:
        # results = self.yolo(frame)
        # boxes = results[0].boxes.xyxy.tolist()
        # return {"boxes": boxes}
        return {"boxes": []}  # placeholder

    def segment_sam2(self, frame: np.ndarray, point_prompt) -> dict:
        # self.sam2_predictor.set_image(frame)
        # masks, scores, _ = self.sam2_predictor.predict(point_coords=point_prompt)
        # return {"num_masks": len(masks)}
        return {"num_masks": 0}  # placeholder

    def detect_hands(self, frame: np.ndarray) -> dict:
        # mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        # result = self.hand_landmarker.detect(mp_image)
        # landmarks = [[ (lm.x, lm.y, lm.z) for lm in hand ] for hand in result.hand_landmarks]
        # return {"hands": landmarks}
        return {"hands": []}  # placeholder


def main() -> None:
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer

    models = ModelBundle()
    write_response(stdout, {"status": "ready"})

    while True:
        try:
            header, frame_data = read_request(stdin)
        except EOFError:
            log("Shutting down (stdin closed).")
            break

        cmd = header.get("cmd")

        if cmd == "shutdown":
            log("Shutdown command received.")
            break

        frame = None
        if frame_data:
            width = header.get("width")
            height = header.get("height")
            if not width or not height:
                write_response(stdout, {"error": "raw frame requires 'width' and 'height' in header"})
                continue
            frame = decode_frame(frame_data, width, height)

        try:
            if cmd == "detect_yolo":
                result = models.detect_yolo(frame)
            elif cmd == "segment_sam2":
                result = models.segment_sam2(frame, header.get("point_prompt"))
            elif cmd == "detect_hands":
                result = models.detect_hands(frame)
            else:
                result = {"error": f"unknown cmd: {cmd}"}
        except Exception as e:
            result = {"error": str(e)}

        write_response(stdout, result)


if __name__ == "__main__":
    main()
