# CUDA Conditional Node 渐进式学习项目

## 🎯 项目目标

学习 CUDA 的 Conditional Node 特性（CUDA 12.4+ 引入），通过一个递进式的学习路径，从 CPU 到 GPU 到 CUDA Graph 再到 Conditional Graph，逐步掌握这一强大特性。

**参考资料**：
- [NVIDIA Blog: Dynamic Control Flow in CUDA Graphs with Conditional Nodes](https://developer.nvidia.com/blog/dynamic-control-flow-in-cuda-graphs-with-conditional-nodes)
- [CUDA Programming Guide: Conditional Graph Nodes](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html#conditional-graph-nodes)
- [CUDA Samples: graphConditionalNodes](https://github.com/NVIDIA/cuda-samples/tree/master/Samples/3_CUDA_Features/graphConditionalNodes)

---

## 📋 核心问题：带边界检查的迭代收敛

**问题描述**：给定一个向量 `V[N]`，反复迭代直到收敛。每次迭代中：
1. **检查是否有元素超过上限** `MAX_VAL`（IF 条件）
2. 如果有超限元素，**先执行裁剪操作**（clamp）
3. 然后执行**缩放操作**（除以 2）
4. 计算所有元素绝对值之和，判断是否小于 `epsilon`（WHILE 条件）

**问题特点**：
- ✅ 需要迭代直到收敛（自然引入 **WHILE 循环**）
- ✅ 需要条件分支处理超限元素（自然引入 **IF 判断**）
- ✅ 计算简单（向量操作）
- ✅ Reduction 操作（经典 GPU 模式）

**伪代码**：
```
initialize V[N] with random floats (some may exceed MAX_VAL)

while (sum(|V[i]|) >= epsilon):          // WHILE 条件
    if (any V[i] > MAX_VAL):             // IF 条件
        clamp(V[i], -MAX_VAL, MAX_VAL)   // 裁剪超限元素
    
    V[i] = V[i] / 2  for all i           // 缩放操作
    
print iterations and final sum
```

**控制流图**：
```
         ┌─────────────────────────────────────────────┐
         │                                             │
         v                                             │
    ┌─────────┐     ┌──────────────┐                   │
    │  Start  │────>│ Check Bounds │                   │
    └─────────┘     └──────┬───────┘                   │
                           │                           │
                    has_overflow?                      │
                     /          \                      │
                   Yes           No                    │
                   /               \                   │
         ┌────────v──────┐          │                  │
         │ Clamp Kernel  │          │                  │
         └────────┬──────┘          │                  │
                  │                 │                  │
                  v                 v                  │
              ┌───────────────────────┐                │
              │    Halve Kernel       │                │
              └───────────┬───────────┘                │
                          │                            │
                          v                            │
              ┌───────────────────────┐                │
              │  Reduce Sum Kernel    │                │
              └───────────┬───────────┘                │
                          │                            │
                    sum >= epsilon?                    │
                     /          \                      │
                   Yes           No                    │
                   │              \                    │
                   └───────────────>───────────────────┘
                                    │
                                    v
                              ┌──────────┐
                              │   End    │
                              └──────────┘
```

---

## 🚀 四阶段学习路径

| 阶段 | 名称 | 技术栈 | 学习目标 |
|------|------|--------|----------|
| **阶段1** | CPU 基础版本 | 纯 C++ | 理解问题本身，建立性能基准 |
| **阶段2** | GPU 基础版本 | CUDA Kernel | 学习 GPU 并行编程基础，内存管理 |
| **阶段3** | CUDA Graph 版本 | CUDA Graph | 学习 Graph 概念、捕获、执行 |
| **阶段4** | Conditional Graph 版本 | Conditional Node | 使用 WHILE + IF 条件节点 |

---

## 📝 阶段详细设计

### 阶段1：CPU 基础版本

**目标**：建立问题理解和性能基准

**实现内容**：
1. 初始化向量 V[N]（随机浮点数，部分可能超过 MAX_VAL）
2. 迭代循环：
   - 检查是否有元素超过 MAX_VAL
   - 如果有，执行裁剪
   - 将每个元素除以 2
   - 计算所有元素绝对值之和 (sum)
   - 如果 sum < epsilon，退出循环
3. 输出迭代次数和最终 sum

**学习点**：
- 问题逻辑理解
- 循环控制流 (while)
- 条件分支 (if)
- 求和 reduction

**文件位置**：`stage1_cpu/`

---

### 阶段2：GPU 基础版本

**目标**：学习 CUDA 并行编程基础

**实现内容**：
```cpp
// Kernel 1: 检查是否有元素超限，输出标志位
__global__ void check_bounds_kernel(float* V, int N, float max_val, int* has_overflow);

// Kernel 2: 裁剪超限元素
__global__ void clamp_kernel(float* V, int N, float max_val);

// Kernel 3: 将每个元素除以 2
__global__ void halve_kernel(float* V, int N);

// Kernel 4: 计算绝对值之和
__global__ void reduce_sum_kernel(float* V, int N, float* sum);
```

**主机端控制流**：
```cpp
while (sum >= epsilon) {
    check_bounds_kernel<<<...>>>();
    cudaMemcpy(&has_overflow, d_has_overflow, ...);
    
    if (has_overflow) {                    // Host 端 IF
        clamp_kernel<<<...>>>();
    }
    
    halve_kernel<<<...>>>();
    reduce_sum_kernel<<<...>>>();
    cudaMemcpy(&sum, d_sum, ...);
}
```

**学习点**：
- `cudaMalloc` / `cudaMemcpy` 内存管理
- Kernel 启动配置 `<<<blocks, threads>>>`
- 基础 Reduction 模式
- Host-Device 同步
- Host 端条件分支控制 Kernel 执行

**文件位置**：`stage2_gpu_basic/`

---

### 阶段3：CUDA Graph 版本

**目标**：学习 CUDA Graph 创建和重复执行

**挑战**：由于有 IF 分支，需要创建两个不同的 Graph：
- Graph A：包含 clamp（有超限元素时）
- Graph B：不包含 clamp（无超限元素时）

**实现内容**：
```cpp
// 捕获两个 Graph
cudaGraph_t graphWithClamp, graphWithoutClamp;

// Graph A: check -> clamp -> halve -> reduce
captureGraph(&graphWithClamp, /* includeClamp = */ true);

// Graph B: check -> halve -> reduce
captureGraph(&graphWithoutClamp, /* includeClamp = */ false);

// 主机端循环
while (sum >= epsilon) {
    check_bounds_kernel<<<...>>>();
    cudaMemcpy(&has_overflow, ...);
    
    if (has_overflow) {
        cudaGraphLaunch(graphWithClamp, stream);
    } else {
        cudaGraphLaunch(graphWithoutClamp, stream);
    }
    
    cudaMemcpy(&sum, d_sum, ...);
}
```

**学习点**：
- `cudaStreamBeginCapture` / `cudaStreamEndCapture`
- `cudaGraphInstantiate`
- `cudaGraphLaunch`
- 理解 Graph 的优势（减少 launch overhead）
- **理解 Graph 的局限性**：条件分支仍需回到 Host

**文件位置**：`stage3_cuda_graph/`

---

### 阶段4：Conditional Graph 版本

**目标**：使用 WHILE + IF 条件节点，完全消除主机循环和分支

**图结构**：
```
┌─────────────────────────────────────────────────────────────────────┐
│                        WHILE Conditional Node                        │
│  (handle_while, 初始值=1, 根据 sum >= epsilon 设置)                   │
│                                                                       │
│  ┌─────────────────────────────────────────────────────────────────┐ │
│  │                         Body Graph                               │ │
│  │                                                                   │ │
│  │   ┌────────────────┐                                             │ │
│  │   │ Check Bounds   │                                             │ │
│  │   │ + Set IF Handle│                                             │ │
│  │   └───────┬────────┘                                             │ │
│  │           │                                                       │ │
│  │           v                                                       │ │
│  │   ┌─────────────────────────────────────────┐                    │ │
│  │   │         IF Conditional Node              │                    │ │
│  │   │  (handle_if, 根据 has_overflow 设置)     │                    │ │
│  │   │                                           │                    │ │
│  │   │   ┌─────────────────────────────────┐    │                    │ │
│  │   │   │  Body: Clamp Kernel             │    │                    │ │
│  │   │   └─────────────────────────────────┘    │                    │ │
│  │   └───────────────────┬─────────────────────┘                    │ │
│  │                       │                                           │ │
│  │                       v                                           │ │
│  │               ┌───────────────┐                                  │ │
│  │               │ Halve Kernel  │                                  │ │
│  │               └───────┬───────┘                                  │ │
│  │                       │                                           │ │
│  │                       v                                           │ │
│  │           ┌───────────────────────┐                              │ │
│  │           │ Reduce Sum Kernel     │                              │ │
│  │           │ + Set WHILE Handle    │                              │ │
│  │           └───────────────────────┘                              │ │
│  │                                                                   │ │
│  └─────────────────────────────────────────────────────────────────┘ │
│                                                                       │
└─────────────────────────────────────────────────────────────────────┘
```

**关键代码**：
```cpp
// 创建两个条件句柄
cudaGraphConditionalHandle handle_while, handle_if;
cudaGraphConditionalHandleCreate(&handle_while, graph, 1, cudaGraphCondAssignDefault);
cudaGraphConditionalHandleCreate(&handle_if, graph, 0, cudaGraphCondAssignDefault);

// 创建 WHILE 条件节点
cudaGraphNodeParams whileParams = { cudaGraphNodeTypeConditional };
whileParams.conditional.handle = handle_while;
whileParams.conditional.type = cudaGraphCondTypeWhile;
whileParams.conditional.size = 1;

// 在 WHILE 的 body graph 中创建 IF 条件节点
cudaGraphNodeParams ifParams = { cudaGraphNodeTypeConditional };
ifParams.conditional.handle = handle_if;
ifParams.conditional.type = cudaGraphCondTypeIf;
ifParams.conditional.size = 1;
```

**设置条件的 Kernel**：
```cpp
// 检查边界并设置 IF 条件
__global__ void check_and_set_if_handle(
    float* V, int N, float max_val, 
    cudaGraphConditionalHandle handle_if
) {
    // 检查是否有超限元素（使用共享内存或原子操作）
    __shared__ int has_overflow;
    if (threadIdx.x == 0) has_overflow = 0;
    __syncthreads();
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N && fabsf(V[idx]) > max_val) {
        has_overflow = 1;
    }
    __syncthreads();
    
    // 只有第一个线程设置条件
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        cudaGraphSetConditional(handle_if, has_overflow);
    }
}

// 计算 sum 并设置 WHILE 条件
__global__ void reduce_and_set_while_handle(
    float* V, int N, float epsilon,
    cudaGraphConditionalHandle handle_while,
    float* sum_out
) {
    // ... reduction 计算 sum ...
    
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        // sum >= epsilon 时继续循环 (设为1)，否则停止 (设为0)
        cudaGraphSetConditional(handle_while, (*sum_out >= epsilon) ? 1 : 0);
    }
}
```

**学习点**：
- `cudaGraphConditionalHandleCreate`
- `cudaGraphCondTypeWhile` + `cudaGraphCondTypeIf`
- `cudaGraphSetConditional` (device 端调用)
- **嵌套条件节点**（WHILE 内嵌套 IF）
- 完全 GPU 端控制流
- 与阶段3的性能对比

**文件位置**：`stage4_conditional_graph/`

---

## 🔄 学习收益对比

| 方面 | 阶段1 CPU | 阶段2 GPU | 阶段3 Graph | 阶段4 Conditional |
|------|-----------|-----------|-------------|-------------------|
| WHILE 控制 | Host | Host | Host | **Device** |
| IF 控制 | Host | Host | Host | **Device** |
| Launch 开销 | N/A | 每迭代 3-4次 | 每迭代 1-2次 | **总共 1次** |
| CPU 占用 | 100% | 等待同步 | 等待同步 | **解放** |
| 代码复杂度 | ⭐ | ⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐ |

---

## 📁 项目结构

```
learn_cuda_graph/
├── README.md                 # 项目说明和学习指南（本文件）
├── stage1_cpu/
│   ├── main.cpp
│   └── Makefile
├── stage2_gpu_basic/
│   ├── main.cu
│   └── Makefile
├── stage3_cuda_graph/
│   ├── main.cu
│   └── Makefile
├── stage4_conditional_graph/
│   ├── main.cu
│   └── Makefile
└── common/
    ├── timer.h               # 计时工具
    └── utils.h               # 共用工具函数
```

---

## 🔧 环境要求

- **CUDA Toolkit**: 12.4+ (Conditional Node 支持)
- **GPU**: 支持 CUDA Compute Capability 7.0+
- **编译器**: nvcc, g++

---

## 📚 Conditional Node 类型参考

| 类型 | 描述 | CUDA 版本 | 本项目使用 |
|------|------|-----------|-----------|
| `cudaGraphCondTypeIf` | 条件为真时执行一次 body graph | 12.4+ | ✅ 裁剪分支 |
| `cudaGraphCondTypeWhile` | 条件为真时重复执行 body graph | 12.4+ | ✅ 收敛循环 |
| `cudaGraphCondTypeIf` (with ELSE) | 支持 IF/ELSE 分支 | 12.8+ | 可扩展 |
| `cudaGraphCondTypeSwitch` | 根据条件值执行 N 个分支之一 | 12.8+ | 可扩展 |

---

## 🚦 进度追踪

- [ ] 阶段1：CPU 基础版本
- [ ] 阶段2：GPU 基础版本
- [ ] 阶段3：CUDA Graph 版本
- [ ] 阶段4：Conditional Graph 版本（WHILE + IF）
- [ ] 性能对比分析

---

## 💡 扩展想法

完成基础四阶段后，可以考虑：

1. **IF/ELSE 分支**（CUDA 12.8+）：根据数据特征选择不同算法
2. **SWITCH 分支**（CUDA 12.8+）：多种收敛策略的动态选择
3. **多层嵌套**：更复杂的控制流结构
4. **性能分析**：使用 Nsight Systems 分析各阶段的性能差异
5. **实际应用**：将学到的技术应用到迭代求解器（如共轭梯度法）
