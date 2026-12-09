# Artifact Evaluation of Kairos
Kairos is a workload-aware mpGEMM kernel switching framework for dynamic AI workloads on GPUs.
Our key idea is to automatically select the most suitable kernel for dynamic workloads.
We first build an offline-profiled, hardware-specific lookup table that maps workload characteristics to the optimal kernel.
Then, we propose an adaptive activation matching method to dynamically align activation bit-widths with the selected kernel.
Finally, we propose a memory-efficient weight conversion method that retains only 4-bit weights in HBM and generates other weight formats on demand.
This repository is provided for the arifact evaluation of Kairos and you can follow the guidelines to run our framework.

## Install Environment


1. Install CUDA 12.6 or higher versions `CUDA12.6 + torch2.6`
```
conda create -n kairos python=3.10 -y
conda activate kairos
pip install --upgrade pip
conda install -n kairos -c conda-forge \
  cuda-nvcc=12.6.* \
  cuda-cudart=12.6.* \
  cuda-cudart-dev=12.6.*
conda install -n kairos -c conda-forge cuda cuda-version=12.6
```

2. Install Dependency Packages
```
pip install --extra-index-url https://download.pytorch.org/whl/cu126 torch==2.6.0
pip install -e .
cd thirdparty
git clone https://github.com/IST-DASLab/marlin.git
cd ..
```

3. Compile CUDA Kernels

```
export TORCH_CUDA_ARCH_LIST="8.0"
sh script/compile_kernel.sh
```

 ## Evaluation
#### 0.Profile the LUT for Runtime Switching.
```
bash script/profiling.sh
```


#### 1.Speedup of Single Linear Layer Evaluation
>  (Figure 10 in Paper) The PNG result is saved in eval_result/***.png
```
bash script/single_linear_perf_test.sh
```

#### 2.Speedup of Compound Linear Layer Evaluation 
> (Figure 12 in Paper) The PNG result is saved in eval_result/***.png

```
bash script/com_qlinear_test.sh
``` 

#### 3.Ablation Evaluation
> (Figure 15 in Paper)
```
bash script/ablation_test.sh
``` 