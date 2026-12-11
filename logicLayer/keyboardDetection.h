#ifndef KEYBOARDDETECTION_H
#define KEYBOARDDETECTION_H

#include <opencv2/opencv.hpp>
#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <utility>
#include <vector>
using namespace std;

struct pianoKey {
    int midi;
    double xCenter;
    double widthBottom;
    double heightBottom;
    double widthTop;
    double heightTop;
    bool black;
};
struct pianoKeyboard {
    vector<pianoKey> layout;
};

class keyboardDetection{
    public:
        keyboardDetection();

    private:
        const int blackKeys;
        const int whiteKeys;


};

#endif