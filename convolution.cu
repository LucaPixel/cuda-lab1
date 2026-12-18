#include <cuda_runtime.h>
#include "matrix_io.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>

using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Sequential reference. Coefficients are used in their given order, as in Lab 1.
template<int K>
void cpuFilter(const Problem& p, Values& output) {
    const int k = K ? K : p.k;
    const int radius = k / 2;
    for (int row = 0; row < p.rows; ++row) {
        for (int col = 0; col < p.cols; ++col) {
            int sum = 0;
            for (int i = 0; i < k; ++i) {
                int y = std::clamp(row + (i - radius), 0, p.rows - 1);
                for (int j = 0; j < k; ++j) {
                    int x = std::clamp(col + (j - radius), 0, p.cols - 1);
                    sum += p.image[y * p.cols + x] * p.filter[i * k + j];
                }
            }
            output[row * p.cols + col] = sum;
        }
    }
}

double sequential(const Problem& p, Values& output) {
    auto start = Clock::now();
    if (p.k == 3) cpuFilter<3>(p, output);
    else if (p.k == 5) cpuFilter<5>(p, output);
    else cpuFilter<0>(p, output);
    return elapsed(start);
}

// Each thread owns one output cell. Only very tall grids need a second pass.
template<int K>
__global__ void convolve(const int* __restrict__ image, const int* __restrict__ filter,
                         int* __restrict__ output, int rows, int cols, int size) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= cols) return;
    const int k = K ? K : size;
    const int radius = k / 2;
    for (unsigned row = blockIdx.y * blockDim.y + threadIdx.y;
         row < (unsigned)rows; row += blockDim.y * gridDim.y) {
        int sum = 0;
        for (int dy = -radius; dy <= radius; ++dy) {
            int y = min(rows - 1, max(0, int(row) + dy));
            for (int dx = -radius; dx <= radius; ++dx) {
                int x = min(cols - 1, max(0, col + dx));
                sum += image[y * cols + x] * filter[(dy + radius) * k + dx + radius];
            }
        }
        output[row * cols + col] = sum;
    }
}

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + " failed: " + cudaGetErrorString(status));
}
#define CUDA(call) check((call), #call)

struct DeviceBuffer {
    int* data = nullptr;
    explicit DeviceBuffer(size_t bytes) { CUDA(cudaMalloc(&data, bytes)); }
    ~DeviceBuffer() { cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
};
struct Event {
    cudaEvent_t handle;
    Event() { CUDA(cudaEventCreate(&handle)); }
    ~Event() { cudaEventDestroy(handle); }
    Event(const Event&) = delete;
};

struct Timing { double kernel, total; };

class GpuFilter {
    const Problem& p;
    size_t bytes;
    DeviceBuffer image, filter, output;
    Event before, after;
public:
    explicit GpuFilter(const Problem& input)
        : p(input), bytes(p.image.size() * sizeof(int)), image(bytes),
          filter(p.filter.size() * sizeof(int)), output(bytes) {}

    Timing run(Values& result) {
        // A warp traverses 32 consecutive columns for coalesced reads and writes.
        dim3 block(32, 8);
        dim3 grid(1 + (p.cols - 1) / block.x, std::min(65535u, 1 + (p.rows - 1) / block.y));
        auto start = Clock::now();
        CUDA(cudaMemcpy(image.data, p.image.data(), bytes, cudaMemcpyHostToDevice));
        CUDA(cudaMemcpy(filter.data, p.filter.data(), p.filter.size() * sizeof(int), cudaMemcpyHostToDevice));
        CUDA(cudaEventRecord(before.handle));
        if (p.k == 3)
            convolve<3><<<grid, block>>>(image.data, filter.data, output.data, p.rows, p.cols, p.k);
        else if (p.k == 5)
            convolve<5><<<grid, block>>>(image.data, filter.data, output.data, p.rows, p.cols, p.k);
        else
            convolve<0><<<grid, block>>>(image.data, filter.data, output.data, p.rows, p.cols, p.k);
        CUDA(cudaGetLastError());
        CUDA(cudaEventRecord(after.handle));
        CUDA(cudaMemcpy(result.data(), output.data, bytes, cudaMemcpyDeviceToHost));
        CUDA(cudaEventSynchronize(after.handle));
        double total = elapsed(start);
        float kernel;
        CUDA(cudaEventElapsedTime(&kernel, before.handle, after.handle));
        return {kernel, total};
    }
};

void showDevice() {
    cudaDeviceProp info{};
    CUDA(cudaGetDeviceProperties(&info, 0));
    std::cout << "GPU: " << info.name << " | block: 32 x 8\n";
}

void runCase(const fs::path& dir, int runs, std::ostream* raw = nullptr,
             std::ostream* summary = nullptr) {
    const Problem p = readProblem(dir);
    Values result(p.image.size());
    GpuFilter gpu(p);
    const auto reference = dir / "sequential.txt";
    const auto output = dir / "output.txt";
    std::cout << p.rows << " x " << p.cols << ", k = " << p.k << std::endl;

    // Untimed warm-up and a fixed reference for every subsequent file comparison.
    sequential(p, result);
    writeMatrix(reference, result, p.rows, p.cols);
    gpu.run(result);
    writeMatrix(output, result, p.rows, p.cols);
    verifyFiles(output, reference);

    double cpuSum = 0, kernelSum = 0, totalSum = 0;
    for (int i = 1; i <= runs; ++i) {
        double cpu = sequential(p, result);
        writeMatrix(output, result, p.rows, p.cols);
        verifyFiles(output, reference);

        Timing t = gpu.run(result);
        writeMatrix(output, result, p.rows, p.cols);
        verifyFiles(output, reference);
        cpuSum += cpu;
        kernelSum += t.kernel;
        totalSum += t.total;
        if (raw)
            *raw << p.rows << ',' << p.cols << ',' << p.k << ',' << i << ','
                 << cpu << ',' << t.kernel << ',' << t.total << ",PASS,PASS" << std::endl;
        std::cout << "  " << i << "/" << runs << "  CPU and CUDA files match the reference."
                  << std::endl;
    }
    const double cpu = cpuSum / runs, kernel = kernelSum / runs, total = totalSum / runs;
    std::cout << std::fixed << std::setprecision(6)
              << "Mean CPU " << cpu << " ms | CUDA kernel " << kernel
              << " ms | CUDA with transfers " << total << " ms\n";
    if (summary)
        *summary << p.rows << ',' << p.cols << ',' << p.k << ',' << runs << ','
                 << cpu << ',' << kernel << ',' << total << ',' << cpu / kernel << ','
                 << cpu / total << std::endl;
}

void benchmark() {
    const fs::path dir = "benchmark";
    fs::create_directories(dir);
    std::ofstream raw(dir / "runs.csv"), summary(dir / "means.csv");
    raw.exceptions(std::ios::failbit | std::ios::badbit);
    summary.exceptions(std::ios::failbit | std::ios::badbit);
    raw << std::setprecision(12)
        << "rows,cols,k,run,cpu_ms,kernel_ms,gpu_with_copies_ms,cpu_check,gpu_check\n";
    summary << std::setprecision(12)
            << "rows,cols,k,runs,cpu_ms,kernel_ms,gpu_with_copies_ms,kernel_speedup,total_speedup\n";
    struct Case { int rows, cols, k; };
    const Case cases[] = {{10,10,3}, {1000,1000,3}, {10,10000,5},
                          {10000,10,5}, {10000,10000,5}};
    for (Case c : cases) {
        std::cout << "Generating " << c.rows << " x " << c.cols << std::endl;
        generate(dir, c.rows, c.cols, c.k, 42);
        runCase(dir, 10, &raw, &summary);
    }
    std::cout << "Results saved in benchmark/runs.csv and benchmark/means.csv\n";
}

void selfTest() {
    int passed = 0;
    auto test = [&](const Problem& p, const Values& expected) {
        Values cpu(p.image.size()), gpu(p.image.size());
        sequential(p, cpu);
        GpuFilter(p).run(gpu);
        if (cpu != expected || gpu != expected)
            throw std::runtime_error("Self-test " + std::to_string(passed + 1) + " failed.");
        ++passed;
    };
    test({2,3,3, {1,2,3,4,5,6}, {0,1,0,0,0,0,0,0,0}}, {1,2,3,1,2,3});
    test({2,2,3, {1,2,3,4}, Values(9,1)}, {18,21,24,27});
    test({1,1,5, {-2}, Values(25,1)}, {-50});
    test({1,3,3, {3,5,9}, {0,0,0,-1,0,1,0,0,0}}, {2,6,4});
    test({3,1,1, {1,-2,7}, {-3}}, {-3,6,-21});
    test({2,2,7, {1,2,3,4}, Values(49,1)}, {112,119,126,133});
    Values image(37 * 19), shift(25), expected;
    for (int i = 0; i < int(image.size()); ++i) image[i] = i;
    shift[24] = 1;
    for (int y = 0; y < 19; ++y)
        for (int x = 0; x < 37; ++x)
            expected.push_back(std::min(y + 2, 18) * 37 + std::min(x + 2, 36));
    test({19,37,5,image,shift}, expected);
    std::cout << passed << " CPU and CUDA self-tests passed.\n";
}

int number(const char* text) {
    int value;
    const char* end = text + std::char_traits<char>::length(text);
    auto parsed = std::from_chars(text, end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end || value <= 0)
        throw std::runtime_error("Expected a positive integer.");
    return value;
}

int main(int argc, char** argv) {
    try {
        std::string command = argc == 1 ? "run" : argv[1];
        if (command == "generate" && (argc == 5 || argc == 6)) {
            generate(".", number(argv[2]), number(argv[3]), number(argv[4]),
                     argc == 6 ? number(argv[5]) : 42);
            std::cout << "Created MatrixF.txt and ConvolutionM.txt\n";
        } else if (command == "run" && argc <= 3) {
            showDevice();
            runCase(".", argc == 3 ? number(argv[2]) : 10);
            std::cout << "Verified CUDA result saved in output.txt\n";
        } else if (command == "benchmark" && argc == 2) {
            showDevice();
            benchmark();
        } else if (command == "test" && argc == 2) {
            showDevice();
            selfTest();
        } else {
            std::cerr << "Usage: convolution [run [runs] | generate rows cols k [seed] | test | benchmark]\n";
            return 2;
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
