# Building Osmosis

This project uses **CMake** + **vcpkg** to manage the OpenCV dependency, so it
builds the same way on Windows, macOS, and Linux.

## 1. One-time setup: install vcpkg

If you don't already have vcpkg installed:

```bash
git clone https://github.com/microsoft/vcpkg.git
cd vcpkg
# Windows:
.\bootstrap-vcpkg.bat
# macOS/Linux:
./bootstrap-vcpkg.sh
```

Take note of the path where you cloned vcpkg (e.g. `C:\vcpkg` or `~/vcpkg`) -
you'll need it in step 3.

## 2. Clone this repo

```bash
git clone git@github.com:Vanshiro/Osmosis.git
cd Osmosis
```

## 3. Configure with CMake (this triggers vcpkg to fetch OpenCV automatically)

```bash
cmake -B build -S . -DCMAKE_TOOLCHAIN_FILE=<path-to-vcpkg>/scripts/buildsystems/vcpkg.cmake
```

Replace `<path-to-vcpkg>` with wherever you cloned vcpkg in step 1
(e.g. `C:/vcpkg` on Windows - use forward slashes even on Windows).

The first time you run this, vcpkg will download and build OpenCV
automatically based on `vcpkg.json` - this can take a while (OpenCV is a
large library). Subsequent runs are instant since it's cached.

## 4. Build

```bash
cmake --build build
```

The `Osmosis` (or `Osmosis.exe` on Windows) executable will be in the
`build/` directory (or `build/Debug/` / `build/Release/` depending on your
generator).

## 5. Run

```bash
# Windows
.\build\Osmosis.exe
# macOS/Linux
./build/Osmosis
```

## Python setup (required for YOLOv11 / SAM2 / MediaPipe hand detection)

Osmosis launches a persistent Python worker process (`python/inference_worker.py`)
at startup to run the ML models. You need Python set up **before** running
the built executable, or it will fail to launch the worker.

### 1. Install Python

Get Python 3.10+ from https://www.python.org/downloads/ if you don't
already have it. On the installer, check "Add python.exe to PATH".

Verify:
```bash
python --version
```

### 2. Create a virtual environment (recommended)

From the repo root:
```bash
python -m venv venv
# Windows
.\venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

A venv keeps this project's Python packages isolated from anything else
on your system - avoids version conflicts with other projects.

### 3. Install the required packages

```bash
pip install -r python/requirements.txt
```

This installs OpenCV, NumPy, Ultralytics (YOLOv11), PyTorch, and
MediaPipe. Note: SAM2 is not on PyPI under a stable package name as of
writing - check https://github.com/facebookresearch/sam2 for the current
install command (likely `pip install git+https://github.com/facebookresearch/sam2.git`).

### 4. Model weights - downloaded automatically

You don't need to manually download anything - `inference_worker.py`
fetches all trained weights (YOLOv11, SAM2, MediaPipe HandLandmarker)
automatically from Hugging Face Hub the first time it runs, and caches
them locally (`~/.cache/huggingface/hub`) so subsequent runs are instant.
This requires an internet connection on first launch only.

### 5. Run Osmosis as usual

With the venv activated, run the built executable from the same terminal
session - it needs `python` on PATH to find your venv's interpreter, not
just any system Python (which may be missing the packages above).

```bash
.\build\Osmosis.exe
```

If the executable fails immediately with a Python-related error, check
the `[python]` prefixed lines in its console output - those are stderr
messages forwarded directly from the worker process.


## Tip: avoid retyping the toolchain path every time

Set an environment variable once and CMake will pick it up automatically:

```bash
# Windows (PowerShell)
$env:CMAKE_TOOLCHAIN_FILE = "<path-to-vcpkg>/scripts/buildsystems/vcpkg.cmake"
# macOS/Linux
export CMAKE_TOOLCHAIN_FILE=<path-to-vcpkg>/scripts/buildsystems/vcpkg.cmake
```

Then step 3 simplifies to just: `cmake -B build -S .`
