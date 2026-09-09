# A line starting with a has is a comment, we'll build up
# the below example

TARGET = Osmosis
SRC_FILES = main.cpp logicLayer/frameProcessing.cpp logicLayer/handDetection.cpp logicLayer/keyboardDetection.cpp logicLayer/noteTiming.cpp logicLayer/sheetGeneration.cpp graphicLayer/graphicObjects.cpp graphicLayer/displayObjects.cpp

# NO EDITS NEEDED BELOW THIS LINE

CXX = g++
CXXFLAGS = -O2
CXXFLAGS_DEBUG = -g
CXXFLAGS_WARN = -Wall -Wextra -Wunreachable-code -Wshadow -Wpedantic
CPPVERSION = -std=c++17

OBJECTS = $(SRC_FILES:.cpp=.o)

ifeq ($(shell echo "Windows"), "Windows")
	TARGET := $(TARGET).exe
	DEL = del
	Q=
else
	DEL = rm -f
	Q="
endif

all: $(TARGET)

$(TARGET): $(OBJECTS)
	$(CXX) -o $@ $^

.cpp.o:
	$(CXX) $(CXXFLAGS) $(CPPVERSION) $(CXXFLAGS_DEBUG) $(CXXFLAGS_WARN) -o $@ -c $<

clean:
	$(DEL) $(TARGET) $(OBJECTS) Makefile.bak

depend:
	@sed -i.bak '/^# DEPENDENCIES/,$$d' Makefile
	@$(DEL) sed*
	@echo $(Q)# DEPENDENCIES$(Q) >> Makefile
	@$(CXX) -MM $(SRC_FILES) >> Makefile

.PHONY: all clean depend

# DEPENDENCIES
main.o: 
sheetGeneration.o: logicLayer/sheetGeneration.cpp logicLayer/sheetGeneration.h
noteTiming.o: logicLayer/noteTiming.cpp logicLayer/noteTiming.h
keyboardDetection.o: logicLayer/keyboardDetection.cpp logicLayer/keyboardDetection.h
handDetection.o: logicLayer/handDetection.cpp logicLayer/handDetection.h
frameProcessing: logicLayer/frameProcessing.cpp logicLayer/frameProcessing.h
graphicObjects: graphicLayer/graphicObjects.cpp graphicLayer/graphicObjects.h
displayObjects: graphicLayer/displayObjects.cpp graphicLayer/displayObjects.h

