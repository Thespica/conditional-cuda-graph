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

# 链接 NVTX 库 (CUDA 10/11 需要链接 libnvToolsExt，CUDA 12+ 是 header-only)
find_library(NVTX_LIBRARY nvToolsExt HINTS ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}/../lib64)
if(NVTX_LIBRARY)
    target_link_libraries(stage2_gpu_basic PRIVATE ${NVTX_LIBRARY})
endif()
# NVTX3 在 CUDA 12+ 是 header-only，不需要额外链接
