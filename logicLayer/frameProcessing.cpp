#include <opencv2/opencv.hpp>
#include <iostream>
#include <string>

using namespace std;
int grabProcessFrame(string videoLocation){
    // 1. Open the video file (Replace with your actual video path)
    // To open a live webcam instead, replace the path string with integer 0
    cv::VideoCapture cap(videoLocation);

    // 2. Check if the video opened successfully
    if (!cap.isOpened()) {
        std::cout << "Error: Could not open the video file." << std::endl;
        return -1;
    }

    // Get the frame rate (FPS) of the original video to pace our loop
    double fps = cap.get(cv::CAP_PROP_FPS);
    int delay = cv::saturate_cast<int>(1000 / fps); // Milliseconds per frame

    cv::Mat frame;
    cv::namedWindow("Video Playback", cv::WINDOW_AUTOSIZE);

    // 3. Process the video loop
    while (true) {
        // Grab and decode the next frame
        cap >> frame; // Alternatively: cap.read(frame);

        // Break the loop if the frame is empty (end of video file)
        if (frame.empty()) {
            std::cout << "End of video sequence reached." << std::endl;
            break;
        }

        // 4. Display the current frame
        cv::imshow("Video Playback", frame);

        // 5. Control frame rate and handle keyboard interrupts
        // Wait for the calculated delay, or look for the 'q' or 'Esc' key to quit early
        char key = (char)cv::waitKey(delay);
        if (key == 'q' || key == 27) { 
            break;
        }
    }

    // 6. Clean up (The objects release automatically via destructors, but explicit release is good practice)
    cap.release();
    cv::destroyAllWindows();
    return 0
}