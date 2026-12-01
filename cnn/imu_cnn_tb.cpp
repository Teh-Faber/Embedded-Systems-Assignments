// imu_cnn_tb.cpp: runs imu_cnn on the test windows exported by train_cnn.py
// and compares with the label (accuracy) and with Keras (prediction agreement, logit error).
#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <cmath>
#include <iomanip>

#include "ap_fixed.h"
#include "ap_int.h"
#include "imu_cnn_weights.h"   // data_t, WINDOW, N_CH, N_CLASSES

// ---------------- Config ----------------
static const int N_IN = WINDOW * N_CH;

// DUT (must match the top function name/signature)
extern void imu_cnn(
    const ap_int<16> *input,
    int *pred_out,
    data_t logits_out[N_CLASSES]
);

// Test vectors from train_cnn.py, located relative to this file
static std::string vectors_path()
{
    std::string f = __FILE__;
    size_t p = f.find_last_of("/\\");
    return (p == std::string::npos ? std::string(".") : f.substr(0, p))
           + "/trained_model/reports/test_vectors.txt";
}

// Same order as CLASS_FOLDERS in train_cnn.py
static const char* CLASS_NAMES[] = {
    "circle",
    "square",
    "stroke",
    "triangle",
    "idle"
};

// Print per-window results
static const bool VERBOSE_PER_FILE = false;

// One line: label keras_pred logit0..logitC-1 then N_IN raw int16 samples
static bool parse_vector(const std::string &line, int &label, int &keras_pred,
                         float keras_logits[N_CLASSES], ap_int<16> raw[N_IN]) {
    std::istringstream in(line);
    if (!(in >> label >> keras_pred)) return false;
    for (int o = 0; o < N_CLASSES; o++)
        if (!(in >> keras_logits[o])) return false;
    for (int i = 0; i < N_IN; i++) {
        int v;
        if (!(in >> v)) return false;
        raw[i] = v;
    }
    return true;
}

// Print confusion matrix counts + row-normalized
static void print_confusion_matrix(const int cm[N_CLASSES][N_CLASSES]) {
    std::cout << "\nConfusion Matrix (rows=GT, cols=Pred) counts:\n\n";

    std::cout << std::setw(22) << "GT \\ Pred";
    for (int p = 0; p < N_CLASSES; p++) {
        std::cout << std::setw(22) << CLASS_NAMES[p];
    }
    std::cout << "\n";

    for (int g = 0; g < N_CLASSES; g++) {
        std::cout << std::setw(22) << CLASS_NAMES[g];
        for (int p = 0; p < N_CLASSES; p++) {
            std::cout << std::setw(22) << cm[g][p];
        }
        std::cout << "\n";
    }

    std::cout << "\nConfusion Matrix (rows normalized):\n\n";

    std::cout << std::setw(22) << "GT \\ Pred";
    for (int p = 0; p < N_CLASSES; p++) {
        std::cout << std::setw(22) << CLASS_NAMES[p];
    }
    std::cout << "\n";

    for (int g = 0; g < N_CLASSES; g++) {
        int row_sum = 0;
        for (int p = 0; p < N_CLASSES; p++) row_sum += cm[g][p];

        std::cout << std::setw(22) << CLASS_NAMES[g];
        for (int p = 0; p < N_CLASSES; p++) {
            double v = (row_sum > 0) ? (double)cm[g][p] / (double)row_sum : 0.0;
            std::cout << std::setw(22) << std::fixed << std::setprecision(3) << v;
        }
        std::cout << "\n";
    }
}

int main() {
    static ap_int<16> input_flat[N_IN] __attribute__((aligned(64)));

    int cm[N_CLASSES][N_CLASSES] = {};
    int total = 0;
    int correct = 0;
    int agree = 0;               // HLS prediction == Keras prediction
    double max_logit_err = 0.0;  // largest |HLS logit - Keras logit|
    double sum_logit_err = 0.0;

    const std::string path = vectors_path();
    std::ifstream infile(path);
    if (!infile.is_open()) {
        std::cerr << "Cannot open " << path << " (run train_cnn.py first)\n";
        return 1;
    }
    std::cout << "Test vectors: " << path << "\n";
    std::cout << "Window: " << WINDOW << " x " << N_CH << " (flat " << N_IN << ")\n\n";

    std::string line;
    while (std::getline(infile, line)) {
        int gt, keras_pred;
        float keras_logits[N_CLASSES];
        if (!parse_vector(line, gt, keras_pred, keras_logits, input_flat)) continue;

        // Run DUT
        int pred_ret = 0;
        data_t logits[N_CLASSES];

        imu_cnn(&input_flat[0], &pred_ret, logits);

        int pred = pred_ret;
        if (pred < 0) pred = 0;
        if (pred >= N_CLASSES) pred = N_CLASSES - 1;

        cm[gt][pred] += 1;
        total += 1;
        if (pred == gt) correct += 1;
        if (pred == keras_pred) agree += 1;

        for (int o = 0; o < N_CLASSES; o++) {
            double e = std::fabs((double)(float)logits[o] - keras_logits[o]);
            sum_logit_err += e;
            if (e > max_logit_err) max_logit_err = e;
        }

        if (VERBOSE_PER_FILE) {
            std::cout << "Window " << total
                      << " | PRED: " << pred << " (" << CLASS_NAMES[pred] << ")"
                      << " | KERAS: " << keras_pred
                      << " | GT: "   << gt   << " (" << CLASS_NAMES[gt] << ")"
                      << " | logits: [";
            for (int o = 0; o < N_CLASSES; o++)
                std::cout << (float)logits[o] << (o + 1 < N_CLASSES ? ", " : "]\n");
        }
    }

    double acc = (total > 0) ? (double)correct / (double)total : 0.0;
    double agr = (total > 0) ? (double)agree / (double)total : 0.0;
    std::cout << "Finished testing imu_cnn.\n";
    std::cout << "Total: " << total << "  Correct: " << correct
              << "  Accuracy: " << std::fixed << std::setprecision(4) << acc << "\n";
    std::cout << "Agreement with Keras: " << agree << "/" << total << " (" << agr << ")\n";
    std::cout << "Logit error vs Keras: mean " << (total ? sum_logit_err / (total * N_CLASSES) : 0.0)
              << ", max " << max_logit_err << "\n";

    print_confusion_matrix(cm);

    // C-sim fails if no vectors were read
    return total > 0 ? 0 : 1;
}
