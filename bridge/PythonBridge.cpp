#include "PythonBridge.h"
#include <stdexcept>
#include <iostream>

PythonBridge::PythonBridge(std::string pythonExe, std::string scriptPath)
    : pythonExe_(std::move(pythonExe)), scriptPath_(std::move(scriptPath)) {}

PythonBridge::~PythonBridge() {
    shutdown();
}

bool PythonBridge::start() {
    HANDLE childStdinRead = nullptr;
    HANDLE childStdoutWrite = nullptr;
    HANDLE childStderrWrite = nullptr;

    SECURITY_ATTRIBUTES saAttr{};
    saAttr.nLength = sizeof(SECURITY_ATTRIBUTES);
    saAttr.bInheritHandle = TRUE;
    saAttr.lpSecurityDescriptor = nullptr;

    // Pipe for OUR writes -> CHILD's stdin
    if (!CreatePipe(&childStdinRead, &childStdinWrite_, &saAttr, 0)) return false;
    if (!SetHandleInformation(childStdinWrite_, HANDLE_FLAG_INHERIT, 0)) return false;

    // Pipe for CHILD's stdout -> OUR reads (protocol data ONLY)
    if (!CreatePipe(&childStdoutRead_, &childStdoutWrite, &saAttr, 0)) return false;
    if (!SetHandleInformation(childStdoutRead_, HANDLE_FLAG_INHERIT, 0)) return false;

    // SEPARATE pipe for CHILD's stderr -> drained on a background thread.
    // Keeping this off the stdout pipe means a Python traceback or stray
    // print() can never corrupt the length-prefixed protocol framing.
    if (!CreatePipe(&childStderrRead_, &childStderrWrite, &saAttr, 0)) return false;
    if (!SetHandleInformation(childStderrRead_, HANDLE_FLAG_INHERIT, 0)) return false;

    STARTUPINFOA startInfo{};
    startInfo.cb = sizeof(STARTUPINFOA);
    startInfo.hStdError = childStderrWrite;
    startInfo.hStdOutput = childStdoutWrite;
    startInfo.hStdInput = childStdinRead;
    startInfo.dwFlags |= STARTF_USESTDHANDLES;

    std::string cmdLine = pythonExe_ + " \"" + scriptPath_ + "\"";
    std::vector<char> cmdLineBuf(cmdLine.begin(), cmdLine.end());
    cmdLineBuf.push_back('\0');

    BOOL ok = CreateProcessA(
        nullptr,
        cmdLineBuf.data(),
        nullptr, nullptr,
        TRUE,  // inherit handles
        0,
        nullptr, nullptr,
        &startInfo,
        &procInfo_
    );

    CloseHandle(childStdinRead);
    CloseHandle(childStdoutWrite);
    CloseHandle(childStderrWrite);

    if (!ok) return false;

    // Drain stderr continuously on a background thread. Without this,
    // if Python writes enough to stderr to fill the OS pipe buffer, the
    // Python process blocks on its next print/traceback - a classic
    // subprocess deadlock. Draining it (even by just logging it) keeps
    // that pipe from ever backing up.
    stderrThreadRunning_ = true;
    stderrThread_ = std::thread(&PythonBridge::stderrDrainLoop, this);

    // Block until worker reports ready (finished loading all 3 models)
    try {
        auto readyMsg = readResponse();
        if (!readyMsg.contains("status") || readyMsg["status"] != "ready") {
            return false;
        }
    } catch (...) {
        return false;
    }

    return true;
}

void PythonBridge::stderrDrainLoop() {
    char buf[4096];
    while (stderrThreadRunning_) {
        DWORD bytesRead = 0;
        BOOL ok = ReadFile(childStderrRead_, buf, sizeof(buf) - 1, &bytesRead, nullptr);
        if (!ok || bytesRead == 0) {
            break;  // pipe closed - process exited or shutdown() closed it
        }
        buf[bytesRead] = '\0';
        // Prefix so it's obvious in your own console output which lines
        // came from the python worker vs your C++ program's own logging.
        std::cerr << "[python] " << buf;
    }
}

void PythonBridge::writeExact(const void* data, DWORD size) {
    DWORD written = 0;
    const char* ptr = static_cast<const char*>(data);
    while (written < size) {
        DWORD chunkWritten = 0;
        if (!WriteFile(childStdinWrite_, ptr + written, size - written, &chunkWritten, nullptr)) {
            throw std::runtime_error("Failed to write to python process stdin");
        }
        written += chunkWritten;
    }
}

std::vector<uint8_t> PythonBridge::readExact(DWORD size) {
    std::vector<uint8_t> buf(size);
    DWORD readTotal = 0;
    while (readTotal < size) {
        DWORD chunkRead = 0;
        if (!ReadFile(childStdoutRead_, buf.data() + readTotal, size - readTotal, &chunkRead, nullptr) || chunkRead == 0) {
            throw std::runtime_error("Python process pipe closed unexpectedly");
        }
        readTotal += chunkRead;
    }
    return buf;
}

void PythonBridge::writeRequest(const nlohmann::json& header, const uint8_t* frameData, size_t frameSize) {
    std::string headerStr = header.dump();
    uint32_t headerLen = static_cast<uint32_t>(headerStr.size());

    writeExact(&headerLen, sizeof(headerLen));
    writeExact(headerStr.data(), headerLen);
    if (frameSize > 0 && frameData) {
        writeExact(frameData, static_cast<DWORD>(frameSize));
    }
}

nlohmann::json PythonBridge::readResponse() {
    auto lenBytes = readExact(sizeof(uint32_t));
    uint32_t payloadLen;
    std::memcpy(&payloadLen, lenBytes.data(), sizeof(uint32_t));

    auto payloadBytes = readExact(payloadLen);
    std::string payloadStr(payloadBytes.begin(), payloadBytes.end());
    return nlohmann::json::parse(payloadStr);
}

nlohmann::json PythonBridge::sendFrame(const std::string& cmd,
                                         const uint8_t* frameData,
                                         size_t frameSize,
                                         int width,
                                         int height,
                                         const nlohmann::json& extraFields) {
    nlohmann::json header = extraFields;
    header["cmd"] = cmd;
    header["frame_bytes"] = frameSize;
    header["width"] = width;
    header["height"] = height;

    writeRequest(header, frameData, frameSize);
    return readResponse();
}

void PythonBridge::shutdown() {
    if (childStdinWrite_) {
        try {
            nlohmann::json header = {{"cmd", "shutdown"}, {"frame_bytes", 0}};
            writeRequest(header, nullptr, 0);
        } catch (...) {
            // process may already be gone - fine
        }
        CloseHandle(childStdinWrite_);
        childStdinWrite_ = nullptr;
    }
    if (childStdoutRead_) {
        CloseHandle(childStdoutRead_);
        childStdoutRead_ = nullptr;
    }
    if (procInfo_.hProcess) {
        WaitForSingleObject(procInfo_.hProcess, 3000);
        CloseHandle(procInfo_.hProcess);
        CloseHandle(procInfo_.hThread);
        procInfo_.hProcess = nullptr;
    }

    // Stop the stderr drain thread. Closing the read handle unblocks any
    // pending ReadFile call inside stderrDrainLoop so the thread can exit.
    stderrThreadRunning_ = false;
    if (childStderrRead_) {
        CloseHandle(childStderrRead_);
        childStderrRead_ = nullptr;
    }
    if (stderrThread_.joinable()) {
        stderrThread_.join();
    }
}
