cmake_minimum_required(VERSION 3.15)
project(Osmosis LANGUAGES CXX)

# --- Language standard (matches your old CPPVERSION = -std=c++17) ---
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# --- Build type / optimization (matches your old CXXFLAGS = -O2, CXXFLAGS_DEBUG = -g) ---
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE RelWithDebInfo)  # -O2 plus debug symbols, similar to your old flags
endif()

# --- Warnings (matches your old CXXFLAGS_WARN) ---
add_compile_options(-Wall -Wextra -Wunreachable-code -Wshadow -Wpedantic)

# --- OpenCV (this is what vcpkg makes discoverable) ---
find_package(OpenCV REQUIRED)

# --- nlohmann-json (used by PythonBridge to parse the worker protocol) ---
find_package(nlohmann_json CONFIG REQUIRED)

# --- Source files (same list as SRC_FILES in your Makefile) ---
set(SRC_FILES
    main.cpp
    bridge/pythonBridge.cpp
    logicLayer/frameProcessing.cpp
    logicLayer/handDetection.cpp
    logicLayer/keyboardDetection.cpp
    logicLayer/noteTiming.cpp
    logicLayer/sheetGeneration.cpp
    graphicLayer/graphicObjects.cpp
    graphicLayer/displayObjects.cpp
)

add_executable(Osmosis ${SRC_FILES})

target_include_directories(Osmosis PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(Osmosis PRIVATE ${OpenCV_LIBS} nlohmann_json::nlohmann_json)

# NOTE: CMake automatically tracks header dependencies (the .h files your
# .cpp files include) for incremental rebuilds - no need for a `depend`
# target or -MM like in the old Makefile.