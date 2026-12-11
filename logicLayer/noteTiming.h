#ifndef FRAMEPROCESSING_H
#define FRAMEPROCESSING_H


struct Note {
    int midiPitch;       // 60 = C4
    double onset;       // seconds
    double duration;    // seconds
    int velocity;
};

#endif