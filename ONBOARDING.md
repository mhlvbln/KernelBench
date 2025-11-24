# Onboarding Document

Welcome to the KernelBench project! This document will help you understand the project structure and how to work with the codebase.

## Project Structure

The project is organized into the following directories:

*   **`KernelBench/`**: Contains the benchmark dataset files.
*   **`assets/`**: Contains assets like images and figures used in the documentation.
*   **`notebooks/`**: Contains Jupyter notebooks for analysis and exploration.
*   **`results/`**: Stores baseline timing results for various hardware configurations.
*   **`scripts/`**: Contains helpful scripts for running the benchmark, generating samples, and analyzing results.
*   **`src/`**: Contains the core logic for KernelBench, including evaluation, dataset handling, and prompt construction.
*   **`.gitignore`**: Specifies files and directories to be ignored by Git.
*   **`LICENSE`**: The project's license.
*   **`README.md`**: The main README file for the project.
*   **`requirements.txt`**: A list of Python dependencies for the project.
*   **`setup.py`**: A script for packaging and distributing the project.

## Evaluation Process

The evaluation process is designed to assess the correctness and performance of generated GPU kernels. The core logic for evaluation is located in `src/eval.py`, and various scripts in the `scripts/` directory provide convenient ways to run evaluations.

### Core Evaluation Logic (`src/eval.py`)

The `eval_kernel_against_ref` function in `src/eval.py` is the heart of the evaluation process. It takes the original model source code and the custom model source code (with the generated kernel) as input and performs the following steps:

1.  **Compilation**: It first attempts to compile the custom model. If compilation fails, the evaluation stops, and the kernel is marked as incorrect.
2.  **Correctness Check**: If compilation is successful, the function proceeds to check the correctness of the generated kernel. It does this by running both the original and the custom models with the same random inputs and comparing their outputs. This is repeated for a configurable number of trials (`num_correct_trials`). A kernel is considered correct only if it passes all trials.
3.  **Performance Measurement**: If the kernel is correct, the evaluation can optionally measure its performance. It runs the custom model for a configurable number of trials (`num_perf_trials`) and records the execution time.

### Running Evaluations (`scripts/run_and_check.py`)

The `scripts/run_and_check.py` script provides a convenient way to evaluate a single kernel. It can be used in two ways:

1.  **Local Evaluation**: You can run the evaluation on your local machine if you have a GPU.
2.  **Modal Evaluation**: You can run the evaluation on a cloud GPU using [Modal](https://modal.com/).

The script takes the reference model and the generated kernel as input and outputs the evaluation results, including correctness, execution time, and speedup over the baseline.

### Overall Benchmark Performance

To compute the overall benchmark performance, the `scripts/greedy_analysis.py` script is used. This script calculates the `fast_p` metric, which is the fraction of tasks that are both correct and have a speedup greater than a certain threshold `p`.
