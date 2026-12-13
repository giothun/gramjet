// Feed KenLM the same flattened sequence of token IDs as the Rust latency example.
#include "lm/model.hh"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 3) {
        std::cerr << "usage: kenlm_latency PROBING_MODEL CORPUS\n";
        return 2;
    }
    const lm::ngram::ProbingModel model(argv[1]);
    const auto &vocabulary = model.GetVocabulary();
    const auto end = vocabulary.EndSentence();
    std::ifstream input(argv[2]);
    std::vector<lm::WordIndex> ids;
    std::string line;
    while (std::getline(input, line)) {
        std::istringstream words(line);
        std::string token;
        while (words >> token) {
            ids.push_back(vocabulary.Index(token));
        }
        ids.push_back(end);
    }
    if (!input.eof() || ids.empty()) {
        return 2;
    }

    auto evaluate = [&]() {
        lm::ngram::State history[2];
        unsigned current = 0;
        history[current] = model.BeginSentenceState();
        double sum = 0.0;
        for (auto id : ids) {
            sum += model.Score(history[current], id, history[current ^ 1]);
            current ^= 1;
            if (id == end) {
                history[current] = model.BeginSentenceState();
            }
        }
        return sum;
    };
    using Clock = std::chrono::steady_clock;
    const auto reference = evaluate();
    std::array<double, 7> seconds;
    for (double &elapsed : seconds) {
        const auto start = Clock::now();
        const auto sum = evaluate();
        elapsed = std::chrono::duration<double>(Clock::now() - start).count();
        if (reference != sum) {
            return 1;
        }
    }
    std::sort(seconds.begin(), seconds.end());
    const double median = seconds[seconds.size() / 2];
    std::cout << std::setprecision(12) << "{\"tokens\":" << ids.size()
              << ",\"perplexity\":" << std::pow(10., -reference / ids.size())
              << ",\"ns_per_token\":" << median * 1e9 / ids.size()
              << ",\"tokens_s\":" << std::llround(ids.size() / median) << "}\n";
}
