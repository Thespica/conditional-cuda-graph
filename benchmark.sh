#!/bin/bash

# ============================================================================
# CUDA Conditional Node Learning Project - Benchmark Script
# 
# 运行所有阶段并汇总性能对比结果
# ============================================================================

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color
BOLD='\033[1m'

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

# 默认参数
NUM_RUNS=3
WARMUP_RUNS=1

# 解析命令行参数
while getopts "n:w:h" opt; do
    case $opt in
        n) NUM_RUNS=$OPTARG ;;
        w) WARMUP_RUNS=$OPTARG ;;
        h)
            echo "Usage: $0 [-n num_runs] [-w warmup_runs]"
            echo "  -n: Number of benchmark runs (default: 3)"
            echo "  -w: Number of warmup runs (default: 1)"
            exit 0
            ;;
        *)
            echo "Invalid option. Use -h for help."
            exit 1
            ;;
    esac
done

# ============================================================================
# 辅助函数
# ============================================================================

print_header() {
    echo ""
    echo -e "${BOLD}${BLUE}============================================================================${NC}"
    echo -e "${BOLD}${BLUE}  $1${NC}"
    echo -e "${BOLD}${BLUE}============================================================================${NC}"
    echo ""
}

print_stage() {
    echo -e "${CYAN}▶ $1${NC}"
}

print_result() {
    echo -e "${GREEN}  ✓ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}  ⚠ $1${NC}"
}

print_error() {
    echo -e "${RED}  ✗ $1${NC}"
}

# 从程序输出中提取时间（毫秒）
extract_time() {
    local output="$1"
    local pattern="$2"
    echo "$output" | grep -oP "$pattern\s*:\s*\K[\d.]+" | head -1
}

# 从程序输出中提取迭代次数
extract_iterations() {
    local output="$1"
    echo "$output" | grep -oP "Total iterations:\s*\K\d+" | head -1
}

# 计算平均值
calc_average() {
    local sum=0
    local count=0
    for val in "$@"; do
        sum=$(echo "$sum + $val" | bc -l)
        count=$((count + 1))
    done
    echo "scale=4; $sum / $count" | bc -l
}

# ============================================================================
# 检查构建
# ============================================================================

print_header "CUDA Conditional Node Benchmark"

echo "Configuration:"
echo "  Build directory: ${BUILD_DIR}"
echo "  Benchmark runs:  ${NUM_RUNS}"
echo "  Warmup runs:     ${WARMUP_RUNS}"
echo ""

# 检查是否已构建
if [ ! -d "${BUILD_DIR}" ]; then
    print_warning "Build directory not found. Building project..."
    mkdir -p "${BUILD_DIR}"
    cd "${BUILD_DIR}"
    cmake .. -DCMAKE_BUILD_TYPE=Release
    cmake --build . -j$(nproc)
    cd "${SCRIPT_DIR}"
fi

# 定义阶段
declare -A STAGE_NAMES
declare -A STAGE_EXES
declare -A STAGE_TIMES
declare -A STAGE_ITERS

STAGE_NAMES[1]="CPU Baseline"
STAGE_NAMES[2]="GPU Basic"
STAGE_NAMES[3]="CUDA Graph"
STAGE_NAMES[4]="Conditional Graph"

STAGE_EXES[1]="${BUILD_DIR}/stage1_cpu/stage1_cpu"
STAGE_EXES[2]="${BUILD_DIR}/stage2_gpu_basic/stage2_gpu_basic"
STAGE_EXES[3]="${BUILD_DIR}/stage3_cuda_graph/stage3_cuda_graph"
STAGE_EXES[4]="${BUILD_DIR}/stage4_conditional_graph/stage4_conditional_graph"

# ============================================================================
# 运行 Benchmark
# ============================================================================

print_header "Running Benchmarks"

for stage in 1 2 3 4; do
    exe="${STAGE_EXES[$stage]}"
    name="${STAGE_NAMES[$stage]}"
    
    if [ ! -f "$exe" ]; then
        print_warning "Stage $stage ($name) executable not found: $exe"
        continue
    fi
    
    print_stage "Stage $stage: $name"
    
    # Warmup runs
    for ((i=1; i<=WARMUP_RUNS; i++)); do
        echo -n "    Warmup $i/$WARMUP_RUNS..."
        "$exe" > /dev/null 2>&1
        echo " done"
    done
    
    # Benchmark runs
    times=()
    for ((i=1; i<=NUM_RUNS; i++)); do
        echo -n "    Run $i/$NUM_RUNS..."
        output=$("$exe" 2>&1)
        
        # 提取总时间
        total_time=$(extract_time "$output" "Total time")
        iterations=$(extract_iterations "$output")
        
        if [ -n "$total_time" ]; then
            times+=("$total_time")
            echo " ${total_time} ms (${iterations} iterations)"
        else
            echo " failed to extract time"
        fi
    done
    
    # 计算平均值
    if [ ${#times[@]} -gt 0 ]; then
        avg_time=$(calc_average "${times[@]}")
        STAGE_TIMES[$stage]=$avg_time
        STAGE_ITERS[$stage]=$iterations
        print_result "Average: ${avg_time} ms"
    fi
    
    echo ""
done

# ============================================================================
# 汇总结果
# ============================================================================

print_header "Benchmark Results Summary"

# 获取基准时间（Stage 1）
baseline_time=${STAGE_TIMES[1]:-0}

echo -e "${BOLD}Performance Comparison:${NC}"
echo ""
printf "%-25s %15s %15s %15s %12s\n" "Stage" "Total Time" "Per Iteration" "Iterations" "Speedup"
printf "%-25s %15s %15s %15s %12s\n" "-------------------------" "---------------" "---------------" "---------------" "------------"

for stage in 1 2 3 4; do
    name="${STAGE_NAMES[$stage]}"
    time="${STAGE_TIMES[$stage]:-N/A}"
    iters="${STAGE_ITERS[$stage]:-N/A}"
    
    if [ "$time" != "N/A" ] && [ "$iters" != "N/A" ] && [ "$iters" != "0" ]; then
        per_iter=$(echo "scale=4; $time / $iters" | bc -l)
        
        if [ "$baseline_time" != "0" ] && [ "$baseline_time" != "N/A" ]; then
            speedup=$(echo "scale=2; $baseline_time / $time" | bc -l)
            speedup_str="${speedup}x"
        else
            speedup_str="1.00x"
        fi
        
        printf "%-25s %12.2f ms %12.4f ms %15s %12s\n" \
            "Stage $stage: $name" "$time" "$per_iter" "$iters" "$speedup_str"
    else
        printf "%-25s %15s %15s %15s %12s\n" \
            "Stage $stage: $name" "N/A" "N/A" "N/A" "N/A"
    fi
done

echo ""

# ============================================================================
# 详细分析
# ============================================================================

print_header "Analysis"

if [ "${STAGE_TIMES[1]:-0}" != "0" ] && [ "${STAGE_TIMES[2]:-0}" != "0" ]; then
    gpu_speedup=$(echo "scale=2; ${STAGE_TIMES[1]} / ${STAGE_TIMES[2]}" | bc -l)
    echo -e "${GREEN}✓${NC} GPU acceleration (Stage 1 → 2): ${BOLD}${gpu_speedup}x${NC} speedup"
fi

if [ "${STAGE_TIMES[2]:-0}" != "0" ] && [ "${STAGE_TIMES[3]:-0}" != "0" ]; then
    graph_speedup=$(echo "scale=2; ${STAGE_TIMES[2]} / ${STAGE_TIMES[3]}" | bc -l)
    echo -e "${GREEN}✓${NC} CUDA Graph benefit (Stage 2 → 3): ${BOLD}${graph_speedup}x${NC} speedup"
fi

if [ "${STAGE_TIMES[3]:-0}" != "0" ] && [ "${STAGE_TIMES[4]:-0}" != "0" ]; then
    cond_speedup=$(echo "scale=2; ${STAGE_TIMES[3]} / ${STAGE_TIMES[4]}" | bc -l)
    echo -e "${GREEN}✓${NC} Conditional Node benefit (Stage 3 → 4): ${BOLD}${cond_speedup}x${NC} speedup"
fi

if [ "${STAGE_TIMES[1]:-0}" != "0" ] && [ "${STAGE_TIMES[4]:-0}" != "0" ]; then
    total_speedup=$(echo "scale=2; ${STAGE_TIMES[1]} / ${STAGE_TIMES[4]}" | bc -l)
    echo ""
    echo -e "${BOLD}${GREEN}★ Total improvement (Stage 1 → 4): ${total_speedup}x speedup${NC}"
fi

echo ""

# ============================================================================
# 技术要点
# ============================================================================

print_header "Key Takeaways"

cat << 'EOF'
┌─────────────────────────────────────────────────────────────────────────────┐
│  Stage 1 → 2: GPU Parallelization                                          │
│    - Parallel execution of vector operations                               │
│    - Memory transfer overhead (cudaMemcpy)                                  │
│    - Kernel launch overhead per iteration                                   │
├─────────────────────────────────────────────────────────────────────────────┤
│  Stage 2 → 3: CUDA Graph                                                    │
│    - Reduced kernel launch overhead                                         │
│    - Graph captures multiple kernels                                        │
│    - Still requires host-side loop control                                  │
├─────────────────────────────────────────────────────────────────────────────┤
│  Stage 3 → 4: Conditional Nodes                                             │
│    - Single graph launch for entire computation                             │
│    - GPU-side control flow (WHILE + IF)                                     │
│    - No cudaMemcpy during iteration                                         │
│    - CPU is completely free during execution                                │
└─────────────────────────────────────────────────────────────────────────────┘
EOF

echo ""
echo -e "${BOLD}Benchmark completed!${NC}"
echo ""
