#include "imu_snn.h"

#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

int main(int argc, char **argv) {
    const std::string name = argc > 1 ? argv[1] : "golden_vectors.txt";
    std::ifstream vectors(name);
    if (!vectors) {
        const std::string source = __FILE__;
        const auto separator = source.find_last_of("/\\");
        const std::string project = separator == std::string::npos ? "." : source.substr(0, separator);
        vectors.open(project + "/event_model/" + name);
    }
    if (!vectors) {
        std::cerr << "Cannot open Event-SNN reference vectors " << name << '\n';
        return 1;
    }

    int tested = 0;
    for (std::string line; std::getline(vectors, line);) {
        if (line.empty()) {
            continue;
        }
        std::istringstream row(line);
        int expected_class, label;
        int32_t expected[RESULT_COUNT];
        int16_t input[INPUT_DEPTH];
        row >> label >> expected_class;
        for (auto &value : expected) {
            row >> value;
        }
        for (auto &value : input) {
            row >> value;
        }
        std::string extra;
        if (!row || row >> extra || label < 0 || label >= CLASSES ||
            expected_class < 0 || expected_class >= CLASSES) {
            std::cerr << "Malformed vector at row " << tested + 1 << '\n';
            return 1;
        }
        int predicted;
        int32_t result[RESULT_COUNT];
        imu_snn(input, &predicted, result);
        if (predicted != expected_class) {
            std::cerr << "Row " << tested + 1 << ": class " << predicted << " != " << expected_class << '\n';
            return 1;
        }
        for (int i = 0; i < RESULT_COUNT; ++i) {
            if (result[i] != expected[i]) {
                std::cerr << "Row " << tested + 1 << ", output " << i << ": " << result[i]
                          << " != " << expected[i] << '\n';
                return 1;
            }
        }
        ++tested;
    }
    std::cout << "Agreement with Python: " << tested << '/' << tested
              << " (fixed-point class and all nine output words)\n";
    return tested > 0 ? 0 : 1;
}
