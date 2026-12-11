#include <iostream>
#include <fstream>
#include <string>

//generateMusicXML("output.musicxml");

// Function to generate a clean MusicXML file
void generateMusicXML(const std::string& filename) {
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error opening file for writing!" << std::endl;
        return;
    }

    // 1. Write the mandatory XML header and Doctype declarations
    file << "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"no\"?>\n";
    file << "<!DOCTYPE score-partwise PUBLIC \"-//Recordare//DTD MusicXML 4.0 Partwise//EN\" "
         << "\"http://musicxml.org\">\n";
    file << "<score-partwise version=\"4.0\">\n";
    
    // 2. Define the instruments/parts list
    file << "  <part-list>\n";
    file << "    <score-part id=\"P1\">\n";
    file << "      <part-name>Melody</part-name>\n";
    file << "    </score-part>\n";
    file << "  </part-list>\n";
    
    // 3. Start the actual musical data block
    file << "  <part id=\"P1\">\n";
    
    // --- MEASURE 1 ---
    file << "    <measure number=\"1\">\n";
    file << "      <attributes>\n";
    file << "        <divisions>1</divisions>\n"; // 1 division = 1 quarter note. Makes math easy!
    file << "        <key><fifths>0</fifths></key>\n"; // 0 sharps/flats = C Major
    file << "        <time><beats>4</beats><beat-type>4</beat-type></time>\n"; // 4/4 time
    file << "        <clef><sign>G</sign><line>2</line></clef>\n"; // Treble Clef
    file << "      </attributes>\n";

    // Note 1: Middle C (C4) - Quarter Note
    file << "      <note>\n";
    file << "        <pitch><step>C</step><octave>4</octave></pitch>\n";
    file << "        <duration>1</duration>\n"; // 1 division long
    file << "        <type>quarter</type>\n";
    file << "      </note>\n";

    // Note 2: E4 - Quarter Note
    file << "      <note>\n";
    file << "        <pitch><step>E</step><octave>4</octave></pitch>\n";
    file << "        <duration>1</duration>\n";
    file << "        <type>quarter</type>\n";
    file << "      </note>\n";
    
    // A half-rest to fill the remaining 2 beats of the 4/4 measure
    file << "      <note>\n";
    file << "        <rest/>\n";
    file << "        <duration>2</duration>\n";
    file << "        <type>half</type>\n";
    file << "      </note>\n";
    
    file << "    </measure>\n";
    // -----------------

    file << "  </part>\n";
    file << "</score-partwise>\n";

    file.close();
    std::cout << "MusicXML file successfully generated: " << filename << std::endl;
}