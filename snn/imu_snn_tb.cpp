// imu_snn_tb.cpp: runs imu_snn on the test windows exported by snn_mlp.py
// and compares with the label (accuracy) and with PyTorch (prediction agreement).
// Spike counts: written to snn_mlp_model/reports/hls_spikes.csv and compared
// with PyTorch's reports/test_spikes.csv (same windows, same order).
#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <cmath>
#include <cstdlib>

#include "ap_int.h"
#include "snn_mlp_model/models/fpga_export/fpga_weights.h"

typedef ap_int<32> acc_t;

#define N_SPIKE_COUNTS 4   // must match imu_snn.cpp: input, layer 1, layer 2, output layer

// Must match the top function in imu_snn.cpp.
void imu_snn(
    const ap_int<16> *input,
    ap_uint<8> *pred_out,
    ap_int<32> logits_out[NUM_CLASSES + N_SPIKE_COUNTS]
);

static const char* SPIKE_NAMES[N_SPIKE_COUNTS] = {"input", "layer1", "layer2", "layer3"};

// PyTorch's spike counts per window (index,label,pred,input,layer1,layer2,layer3); empty if missing
static std::vector<std::vector<double> > read_python_spikes(const std::string &path)
{
    std::vector<std::vector<double> > rows;
    std::ifstream f(path.c_str());
    std::string line;
    if (!std::getline(f, line)) return rows;          // header
    while (std::getline(f, line)) {
        std::stringstream ss(line);
        std::string cell;
        std::vector<double> v;
        while (std::getline(ss, cell, ',')) v.push_back(std::atof(cell.c_str()));
        if (v.size() == 3 + N_SPIKE_COUNTS) rows.push_back(std::vector<double>(v.begin() + 3, v.end()));
    }
    return rows;
}

static const int N_IN = WINDOW * N_CH;

// Same names and order as CLASS_FOLDERS in snn_mlp.py.
static const char* class_name(int label)
{
    if (label == 0) return "circle";
    if (label == 1) return "square";
    if (label == 2) return "stroke";
    if (label == 3) return "triangle";
    if (label == 4) return "idle";
    return "unknown";
}

// Print per-window results
static const bool VERBOSE = false;

// One line: label python_pred logit0..logitC-1 then N_IN raw int16 samples
static bool parse_vector(const std::string &line, int &label, int &py_pred,
                         ap_int<16> raw[N_IN])
{
    std::istringstream in(line);
    if (!(in >> label >> py_pred)) return false;
    for (int o = 0; o < NUM_CLASSES; o++) {
        float skip;
        if (!(in >> skip)) return false;
    }
    for (int i = 0; i < N_IN; i++) {
        int v;
        if (!(in >> v)) return false;
        raw[i] = v;
    }
    return true;
}

int main()
{
    // <snn>/snn_mlp_model/reports/test_vectors.txt, located relative to this file
    std::string tb_file = __FILE__;
    size_t tb_sep = tb_file.find_last_of("/\\");
    const std::string path =
        (tb_sep == std::string::npos ? std::string(".") : tb_file.substr(0, tb_sep))
        + "/snn_mlp_model/reports/test_vectors.txt";

    std::ifstream infile(path.c_str());
    if (!infile.is_open()) {
        std::cerr << "Cannot open " << path << " (run snn_mlp.py first)" << std::endl;
        return 1;
    }
    std::cout << "Test vectors: " << path << std::endl;

    const std::string reports = path.substr(0, path.find_last_of("/\\"));
    std::vector<std::vector<double> > py_spikes = read_python_spikes(reports + "/test_spikes.csv");
    std::ofstream hls_csv((reports + "/hls_spikes.csv").c_str());
    hls_csv << "index,label,pred,input,layer1,layer2,layer3\n";
    double hls_sum[N_SPIKE_COUNTS] = {0}, py_sum[N_SPIKE_COUNTS] = {0}, abs_diff[N_SPIKE_COUNTS] = {0};
    int input_identical = 0, compared = 0;

    int total = 0;
    int correct = 0;
    int agree = 0;   // HLS prediction == PyTorch prediction

    int confusion[NUM_CLASSES][NUM_CLASSES] = {0};

    static ap_int<16> window[N_IN];
    std::string line;

    while (std::getline(infile, line)) {
        int true_label, py_pred;
        if (!parse_vector(line, true_label, py_pred, window)) continue;

        ap_uint<8> prediction = 0;
        acc_t logits_out[NUM_CLASSES + N_SPIKE_COUNTS];

        imu_snn(window, &prediction, logits_out);

        int pred = (int)prediction;

        // Spike counts follow the logits
        hls_csv << total << "," << true_label << "," << pred;
        for (int k = 0; k < N_SPIKE_COUNTS; k++) {
            double s = (double)(int)logits_out[NUM_CLASSES + k];
            hls_csv << "," << (int)s;
            hls_sum[k] += s;
            if (total < (int)py_spikes.size()) {
                py_sum[k] += py_spikes[total][k];
                abs_diff[k] += std::fabs(s - py_spikes[total][k]);
            }
        }
        hls_csv << "\n";
        if (total < (int)py_spikes.size()) {
            compared++;
            if ((int)logits_out[NUM_CLASSES] == (int)py_spikes[total][0]) input_identical++;
        }

        total++;
        if (pred == true_label) correct++;
        if (pred == py_pred) agree++;

        if (pred >= 0 && pred < NUM_CLASSES) {
            confusion[true_label][pred]++;
        }

        if (VERBOSE) {
            std::cout << "[" << total << "]"
                      << " true=" << class_name(true_label)
                      << " | pred=" << class_name(pred)
                      << " | python=" << class_name(py_pred)
                      << " | logits=[";
            for (int k = 0; k < NUM_CLASSES; k++) {
                std::cout << (int)logits_out[k];
                if (k != NUM_CLASSES - 1) std::cout << ", ";
            }
            std::cout << "]" << std::endl;
        }
    }

    std::cout << "\n====================================" << std::endl;
    std::cout << "Total tested: " << total << std::endl;
    std::cout << "Correct: " << correct << std::endl;

    if (total > 0) {
        float acc = 100.0f * correct / total;
        std::cout << "Accuracy: " << acc << "%" << std::endl;
        std::cout << "Agreement with PyTorch: " << agree << "/" << total
                  << " (" << 100.0f * agree / total << "%)" << std::endl;

        // Spikes per window: HLS vs PyTorch
        std::cout << "\nSpikes per window (mean)   HLS      PyTorch   mean |diff|" << std::endl;
        for (int k = 0; k < N_SPIKE_COUNTS; k++) {
            std::cout << "  " << SPIKE_NAMES[k] << "\t\t" << hls_sum[k] / total;
            if (compared > 0)
                std::cout << "\t" << py_sum[k] / compared << "\t" << abs_diff[k] / compared;
            std::cout << std::endl;
        }
        if (compared > 0)
            std::cout << "Input spikes identical: " << input_identical << "/" << compared << std::endl;
        else
            std::cout << "(no test_spikes.csv from snn_mlp.py: PyTorch comparison skipped)" << std::endl;
    }

    std::cout << "\nConfusion Matrix" << std::endl;
    std::cout << "(rows=true, cols=pred)" << std::endl;

    for (int i = 0; i < NUM_CLASSES; i++) {
        for (int j = 0; j < NUM_CLASSES; j++) {
            std::cout << confusion[i][j] << " ";
        }
        std::cout << std::endl;
    }

    // C-sim fails if no vectors were read
    return total > 0 ? 0 : 1;
}
