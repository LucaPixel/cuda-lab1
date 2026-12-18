# Lab 1 · CUDA image convolution

Clone the repository or extract the downloaded ZIP.

```sh
git clone https://github.com/LucaPixel/cuda-lab1.git
cd cuda-lab1
```

On Windows, double-click **run.bat**. It runs seven checks on the CPU and GPU, processes the supplied 10 × 10 example ten times, and leaves the verified GPU matrix in **output.txt**. The console stays open so you can read the timings. The prebuilt Windows x64 executable uses a static CUDA runtime and needs a compatible NVIDIA GPU and driver.

## Run from PowerShell

Open PowerShell in this folder. Each command below runs independently.

| Command | Effect |
| --- | --- |
| `.\convolution.exe test` | Check both implementations against seven known answers. |
| `.\convolution.exe run` | Use the current input files for ten measured runs. |
| `.\convolution.exe run 1` | Do one measured run for a quick check. |
| `.\convolution.exe generate 1000 1000 3 42` | Replace both input files with a random 1000 × 1000 image and a 3 × 3 kernel, using seed 42. Run the filter afterward. |
| `.\convolution.exe benchmark` | Regenerate all five Lab 1 cases and measure each ten times. |

The full benchmark writes into `benchmark/` and reuses that folder on later runs. It keeps the last case's input and output files there. Allow about 2 GB of free disk space, at least 1 GB of free GPU memory and several minutes for file I/O. It leaves the example in the project folder and the measurements in `results/` untouched. Compare your own `benchmark/means.csv` with `results/means.csv`.

## Files and convention

* `MatrixF.txt` starts with **rows columns**, followed by that many rows of signed integers.
* `ConvolutionM.txt` starts with the odd side length **k**, followed by k rows of k signed coefficients.
* `output.txt` contains the last CUDA result. `sequential.txt` contains the fixed CPU reference. Both are plain rows of values without headers. Running again replaces both files.
* `generate rows cols k [seed]` uses the Mersenne Twister, with pixel values from 0 to 255 and weights from -3 to 3. The default seed is 42.
* Dimensions and seed must be positive integers. The program checks matrix sizes and rejects inputs where the largest absolute pixel times the sum of absolute weights could exceed 2,147,483,647.

The filter uses the weights exactly as written. For example, the following kernel copies the pixel directly above each location. The first row stays unchanged because coordinates beyond the image are clamped to the nearest edge.

```text
3
0 1 0
0 0 0
0 0 0
```

## Build from source

The source is in `convolution.cu` and `matrix_io.hpp`. On Windows run `.\build.bat` with the CUDA Toolkit and Visual Studio C++ tools available. If discovery fails, set `CUDA_PATH` to the toolkit folder and run the script from an x64 Visual Studio developer prompt. The build targets the tested RTX 2080 SUPER (sm_75).

On Linux with a compatible CUDA toolkit, the equivalent command is

```sh
nvcc -std=c++17 -O3 -arch=sm_75 convolution.cu -o convolution
./convolution test
./convolution run
```

For another GPU, adjust the architecture flag to match its compute capability. A CUDA error or failed comparison terminates the program with a nonzero exit code.

## Results

[The report](Report.pdf) explains the algorithm, memory requirements and measurements. [runs.csv](results/runs.csv) contains all 50 measured CPU/GPU pairs and the outcome of both file comparisons. [means.csv](results/means.csv) contains their arithmetic means and speedups. File I/O, allocation, warm-up, and verification are outside the timed regions.
