#pragma once

#include <chrono>
#include <string>
#include <iostream>

/**
 * 简单的计时器类，用于测量代码执行时间
 */
class Timer {
public:
    Timer() : running_(false), elapsed_(0) {}

    void start() {
        start_time_ = std::chrono::high_resolution_clock::now();
        running_ = true;
    }

    void stop() {
        if (running_) {
            auto end_time = std::chrono::high_resolution_clock::now();
            elapsed_ += std::chrono::duration<double, std::milli>(end_time - start_time_).count();
            running_ = false;
        }
    }

    void reset() {
        elapsed_ = 0;
        running_ = false;
    }

    // 返回经过的时间（毫秒）
    double elapsed_ms() const {
        if (running_) {
            auto now = std::chrono::high_resolution_clock::now();
            return elapsed_ + std::chrono::duration<double, std::milli>(now - start_time_).count();
        }
        return elapsed_;
    }

    // 返回经过的时间（秒）
    double elapsed_sec() const {
        return elapsed_ms() / 1000.0;
    }

private:
    std::chrono::high_resolution_clock::time_point start_time_;
    bool running_;
    double elapsed_;  // 累计时间（毫秒）
};

/**
 * RAII 风格的作用域计时器
 * 在构造时开始计时，析构时自动打印结果
 */
class ScopedTimer {
public:
    explicit ScopedTimer(const std::string& name) : name_(name) {
        timer_.start();
    }

    ~ScopedTimer() {
        timer_.stop();
        std::cout << "[" << name_ << "] Elapsed: " << timer_.elapsed_ms() << " ms\n";
    }

private:
    std::string name_;
    Timer timer_;
};
