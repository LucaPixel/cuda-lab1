#pragma once
#include <algorithm>
#include <charconv>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Values = std::vector<int>;

struct Problem {
    int rows, cols, k;
    Values image, filter;
};

inline void checkShape(int rows, int cols, int k) {
    if (rows < 1 || cols < 1 || 1LL * rows * cols > INT_MAX ||
        k < 1 || k % 2 == 0 || 1LL * k * k > INT_MAX ||
        std::max(rows, cols) - 1 > INT_MAX - k / 2)
        throw std::runtime_error("Expected positive dimensions and an odd kernel size. "
                                 "Each matrix must fit in 32-bit indexing.");
}

// Buffer a whole row to keep text formatting outside the computation fast.
inline void writeMatrix(const fs::path& file, const Values& data, int rows, int cols,
                        const std::string& header = "") {
    std::ofstream out(file, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << header;
    std::vector<char> line(12ull * cols);
    const int* value = data.data();
    for (int r = 0; r < rows; ++r) {
        char* pos = line.data();
        for (int c = 0; c < cols; ++c) {
            pos = std::to_chars(pos, line.data() + line.size(), *value++).ptr;
            *pos++ = c + 1 == cols ? '\n' : ' ';
        }
        out.write(line.data(), pos - line.data());
    }
    out.close();
}

inline void generate(const fs::path& dir, int rows, int cols, int k, unsigned seed) {
    checkShape(rows, cols, k);
    std::mt19937 rng(seed);
    Values image(rows * cols), filter(k * k);
    for (int& x : image) x = int(rng() % 256);
    for (int& x : filter) x = int(rng() % 7) - 3;
    writeMatrix(dir / "MatrixF.txt", image, rows, cols,
                std::to_string(rows) + " " + std::to_string(cols) + "\n");
    writeMatrix(dir / "ConvolutionM.txt", filter, k, k, std::to_string(k) + "\n");
}

inline Values readValues(std::istream& in, int count, const char* name) {
    Values data(count);
    for (int& x : data)
        if (!(in >> x)) throw std::runtime_error(std::string("Missing or invalid integer in ") + name);
    in >> std::ws;
    if (!in.eof()) throw std::runtime_error(std::string("Extra data in ") + name);
    return data;
}

inline Problem readProblem(const fs::path& dir) {
    std::ifstream f(dir / "MatrixF.txt"), c(dir / "ConvolutionM.txt");
    Problem p{};
    if (!(f >> p.rows >> p.cols) || !(c >> p.k))
        throw std::runtime_error("Cannot read MatrixF.txt or ConvolutionM.txt headers. Run generate first.");
    checkShape(p.rows, p.cols, p.k);
    p.image = readValues(f, p.rows * p.cols, "MatrixF.txt");
    p.filter = readValues(c, p.k * p.k, "ConvolutionM.txt");

    // Bound every partial sum, including inputs with negative coefficients.
    long long peak = 0, norm = 0;
    for (int x : p.image) peak = std::max(peak, std::abs((long long)x));
    for (int x : p.filter) norm += std::abs((long long)x);
    if (peak && norm > INT_MAX / peak)
        throw std::runtime_error("Values could overflow a signed 32-bit convolution.");
    return p;
}

inline void verifyFiles(const fs::path& result, const fs::path& reference) {
    std::ifstream a(result, std::ios::binary), b(reference, std::ios::binary);
    if (!a || !b) throw std::runtime_error("Cannot open files for verification.");
    std::vector<char> x(1 << 20), y(x.size());
    do {
        a.read(x.data(), x.size());
        b.read(y.data(), y.size());
        if (a.bad() || b.bad() || a.gcount() != b.gcount() ||
            !std::equal(x.begin(), x.begin() + a.gcount(), y.begin()))
            throw std::runtime_error("Output file differs from sequential reference or cannot be read.");
    } while (a && b);
    if (!a.eof() || !b.eof()) throw std::runtime_error("Incomplete file comparison.");
}
