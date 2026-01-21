cmake_minimum_required(VERSION 3.18)

# Stage 3: CUDA Graph 版本
add_executable(stage3_cuda_graph main.cu)

# 包含 common 目录
target_include_directories(stage3_cuda_graph PRIVATE ${CMAKE_SOURCE_DIR}/common)

# 设置 C++ 和 CUDA 标准
set_target_properties(stage3_cuda_graph PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    CUDA_SEPARABLE_COMPILATION ON
)

# CUDA 架构
set_target_properties(stage3_cuda_graph PROPERTIES
    CUDA_ARCHITECTURES "70;75;80;86;89;90"
)

# 编译选项
target_compile_options(stage3_cuda_graph PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:
        --expt-relaxed-constexpr
        -lineinfo
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:Debug>:-G -g>
    >
)

# 链接 NVTX 库
find_library(NVTX_LIBRARY nvToolsExt HINTS ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}/../lib64)
if(NVTX_LIBRARY)
    target_link_libraries(stage3_cuda_graph PRIVATE ${NVTX_LIBRARY})
endif()
