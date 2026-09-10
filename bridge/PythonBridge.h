#pragma once
#include <string>
#include <vector>
#include <thread>
#include <atomic>
#include <windows.h>
#include <nlohmann/json.hpp>

// Manages a single persistent Python subprocess (inference_worker.py),
// communicating over anonymous pipes using a length-prefixed protocol.
//
// stdout is reserved strictly for the protocol; stderr is routed to its
// OWN pipe and drained on a background thread, so Python's logging/print
// output (or a traceback) can never corrupt the protocol framing on stdout.
//
// Usage:
//   PythonBridge bridge("python", "python/inference_worker.py");
//   bridge.start();
//   auto result = bridge.sendFrame("detect_yolo", frame.data, frame.total() * frame.elemSize(), frame.cols, frame.rows);
//   bridge.shutdown();
class PythonBridge {
public:
    PythonBridge(std::string pythonExe, std::string scriptPath);
    ~PythonBridge();

    // Launches the python process. Blocks briefly until the worker
    // reports {"status": "ready"} after finishing model loading.
    bool start();

    // Sends a command + a raw BGR frame (e.g. cv::Mat::data, which is
    // already BGR and contiguous for a typical cv::Mat), blocks until a
    // JSON response is received. cmd examples: "detect_yolo",
    // "segment_sam2", "detect_hands".
    // frameData/frameSize should point at width*height*3 raw BGR bytes.
    nlohmann::json sendFrame(const std::string& cmd,
                              const uint8_t* frameData,
                              size_t frameSize,
                              int width,
                              int height,
                              const nlohmann::json& extraFields = {});

    // Cleanly tells the worker to exit and waits for the process to end.
    void shutdown();

private:
    std::string pythonExe_;
    std::string scriptPath_;

    HANDLE childStdinWrite_ = nullptr;
    HANDLE childStdoutRead_ = nullptr;
    HANDLE childStderrRead_ = nullptr;
    PROCESS_INFORMATION procInfo_{};

    std::thread stderrThread_;
    std::atomic<bool> stderrThreadRunning_{false};
    void stderrDrainLoop();

    void writeExact(const void* data, DWORD size);
    std::vector<uint8_t> readExact(DWORD size);
    nlohmann::json readResponse();
    void writeRequest(const nlohmann::json& header, const uint8_t* frameData, size_t frameSize);
};
