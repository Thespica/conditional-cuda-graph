cmake_minimum_required(VERSION 3.18)

# Stage 2: GPU 基础版本
add_executable(stage2_gpu_basic main.cu)

# 包含 common 目录
target_include_directories(stage2_gpu_basic PRIVATE ${CMAKE_SOURCE_DIR}/common)

# 设置 C++ 和 CUDA 标准
set_target_properties(stage2_gpu_basic PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    CUDA_SEPARABLE_COMPILATION ON
)

# CUDA 架构（支持 Volta 及以上）
set_target_properties(stage2_gpu_basic PROPERTIES
    CUDA_ARCHITECTURES "70;75;80;86;89;90"
)

# 编译选项
target_compile_options(stage2_gpu_basic PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:
        --expt-relaxed-constexpr
        -lineinfo
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:Debug>:-G -g>
    >
)
