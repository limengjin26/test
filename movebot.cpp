/*
 * MIT License
 *
 * Copyright (c) 2024 Carnegie Mellon University
 *
 * This file is part of Tartan.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
*/

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#include "args.h"
#include "env.h"
#include "log.h"
#include "lsh.h"
#include "pid.h"
#include "utils.h"
#include "vcl/vectorclass.h"
#include "zsim_hooks.h"
#include <atomic>  // 确保包含原子操作头文件
#include <omp.h>   // 添加OpenMP头文件



const int MAX_PREVIOUS_CONFIGS = 10;  // 最多保存前10个配置

using std::chrono::duration_cast;
using std::chrono::high_resolution_clock;
using std::chrono::nanoseconds;






typedef std::vector<float> JOINT_CFG;
Environment *env;
std::vector<JOINT_CFG> rrtVertices;
std::vector<JOINT_CFG> path;
std::vector<float> controlSignals;




// 在文件顶部，其他全局变量之后添加
std::vector<JOINT_CFG> previousConfigs;  // 保存前几个配置用于重叠率分析
std::vector<std::vector<int>> previousAccessedNodes;  // 对应的访问节点序列
// movebot.cpp - 全局变量区域新增
std::vector<int> lastAccessedNodes; // 上一个配置访问的Octree节点
double totalOverlapRate = 0.0;     // 所有相邻配置的平均重叠率
int overlapCount = 0;              // 重叠率计算次数




double totalExecTime = 0, nnsTime = 0;

/* LoCoBot */
const int numJoints = 5;
float rDesc[6][6] = {
    {0, 0, 0, 0.08, 0, 0.159},   {0, 0, 0, 0, 0, 0.04125},
    {0, 0, 0, 0.05, 0, 0.2},     {0, 0, 0, 0.2002, 0, 0},
    {0, 0, 0, 0.063, 0.0001, 0}, {0, 0, 0, 0.106525, 0, 0.0050143}};
float axis[6][3]{{0, 0, 1}, {0, 1, 0},  {0, 1, 0},
                 {0, 1, 0}, {-1, 0, 0}, {0, 1, 0}};
float TLink[6][4][4];
float TJoint[6][4][4];
float TCurr[6][4][4];
float q[6] = {0, 0, 0, 0, 0, 0};
const float qMin = -PI / 2;
const float qMax = PI / 2;
float cIdx[4] = {1, 2, 3, 4};
float cDesc[4][6] = {
    {0, 0, 0, 0, 0, 0.09},
    {0, 0, 0, 0.075, 0, 0},
    {0, 0, 0, 0.027, -0.012, 0},
    {0, 0, 0, 0.055, 0, 0.01},
};
float cDim[4][3] = {
    {0.05, 0.05, 0.25},
    {0.25, 0.05, 0.05},
    {0.07, 0.076, 0.05},
    {0.11, 0.11, 0.07},
};
float TBlock[4][4][4];
float TColl[4][4][4];
float cPoints[4][9][3] = {};
float cAxes[4][3][3] = {};

int findNearest(const JOINT_CFG &q);
void run(const JOINT_CFG &start, const JOINT_CFG &goal, float threshold,
         int maxSamples, float goalBias);
JOINT_CFG sampleRobotCfg();
bool detectCollNode(const JOINT_CFG ang);
bool detectCollEdge(const JOINT_CFG &ang1, const JOINT_CFG &ang2,
                    int numSteps = 5);
void forwardKin(const JOINT_CFG &ang);
void compCollBlockPoints(const JOINT_CFG &ang);
float getNorm(const JOINT_CFG &q1, const JOINT_CFG &q2);

// PID controllers for each joint
std::vector<PIDController> pids = {{1.0, 0.1, 0.05},
                                   {1.0, 0.1, 0.05},
                                   {1.0, 0.1, 0.05},
                                   {1.0, 0.1, 0.05},
                                   {1.0, 0.1, 0.05}};

/* General */
float I4[4][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};

void outputLog(std::string fileName, const JOINT_CFG &startCfg,
               const JOINT_CFG &goalCfg, std::vector<float> const &signals);

LSHTable lsh;

int main(int argc, const char **argv) {
    using args::KVArg;
    using args::Parser;

    //1. 解析命令行参数
    Parser parser(argv[0], argc, argv, false);
    KVArg<std::string> inputMapArg(parser, "map", "", "Input map file");
    KVArg<float> thresholdArg(parser, "thresh", "",
                              "Threshold (epsilon and radius)");
    KVArg<int> samplesArg(parser, "samples", "",
                          "The maximum number of samples");
    KVArg<float> goalBiasArg(parser, "bias", "", "Bias towards goal in RRT");
    KVArg<std::string> outputLogArg(parser, "output", "", "Output path file");

    if (!parser.parse()) assert(false);

    assert_msg(inputMapArg.found(), "Input map file is not provided");

    // 2. 设置默认参数值
    const char *inputFile = inputMapArg.value().c_str();
    float goalBias = goalBiasArg.found() ? goalBiasArg.value() : 0.05;      // RRT目标偏向
    float threshold = thresholdArg.found() ? thresholdArg.value() : 0.25;   // 距离阈值
    int samples = samplesArg.found() ? samplesArg.value() : 3000;           // 最大采样数
    const char *outputFile =
        outputLogArg.found() ? outputLogArg.value().c_str() : "/dev/null";

    // 3. 定义起始和目标配置
    JOINT_CFG start = {-1.3962634, 0, 0, 0, 0};
    JOINT_CFG goal = {0, 1.04719755, -1.30899694, -1.30899694, 0};

    // 4. 创建环境对象（加载障碍物，构建Octree）
    env = new Environment(inputFile);

    // 5. 初始化机械臂运动学参数
    for (int i = 0; i < 6; i++) {
        rpyxyzToH(rDesc[i][0], rDesc[i][1], rDesc[i][2], rDesc[i][3],
                  rDesc[i][4], rDesc[i][5], TLink[i]);
        std::copy(&I4[0][0], &I4[0][0] + 16, &TJoint[i][0][0]);
        std::copy(&I4[0][0], &I4[0][0] + 16, &TCurr[i][0][0]);
    }

    // 6. 计算初始正运动学
    forwardKin({0, 0, 0, 0, 0});

    // 7. 初始化碰撞块变换矩阵
    for (int i = 0; i < 4; i++) {
        rpyxyzToH(cDesc[i][0], cDesc[i][1], cDesc[i][2], cDesc[i][3],
                  cDesc[i][4], cDesc[i][5], TBlock[i]);
        std::copy(&I4[0][0], &I4[0][0] + 16, &TColl[i][0][0]);
    }

    srand(0); // 固定随机种子确保可重复性

    auto t0 = high_resolution_clock::now();
    // >>> ROI (性能测试区域开始)
    zsim_roi_begin();

    // 8. 执行RRT路径规划
    run(start, goal, threshold, samples, goalBias);

    zsim_roi_end();

    // <<< ROI  (性能测试区域结束)
    auto t1 = high_resolution_clock::now();
    totalExecTime += duration_cast<nanoseconds>(t1 - t0).count() * 1e-9;

    outputLog(outputFile, start, goal, controlSignals);

#ifndef HIGHPERF
    std::cout << "totalExecTime: " << totalExecTime << std::endl;
    std::cout << "nnsTime: " << nnsTime << std::endl;
    std::cout << "nnsTimeContribution: " << nnsTime / totalExecTime
              << std::endl;
#endif
    // movebot.cpp - main函数末尾
    // 输出最终统计结果
    std::cout << "===== global Octree access stats =====" << std::endl;
    std::cout << "Total redundant accesses: " << env->accessStats.redundantAccesses << std::endl;
    std::cout << "Average overlap rate for all adjacent configurations: " << (overlapCount > 0 ? totalOverlapRate / overlapCount : 0.0) << std::endl;
    env->printOctreeAccessStats(); // 输出详细统计
    
    delete env;

    return 0;
}

void outputLog(std::string fileName, const JOINT_CFG &startCfg,
               const JOINT_CFG &goalCfg, std::vector<float> const &signals) {
    auto printCfg = [](const JOINT_CFG &cfg) {
        std::string str = "";
        for (auto c : cfg)
            str += std::to_string(c) + " ";
        return str;
    };

    std::ofstream pathFile;
    pathFile.open(fileName);
    pathFile << "Start CFG: " << printCfg(startCfg) << std::endl;
    pathFile << "Goal CFG: " << printCfg(goalCfg) << std::endl;
    pathFile << "Path:" << std::endl;
    for (auto cfg : path) {
        pathFile << printCfg(cfg) << std::endl;
    }

    pathFile << "Signals: ";
    for (auto s : signals)
        pathFile << s << " ";

    pathFile << std::endl << std::string(30, '-') << std::endl;

    pathFile.close();
}

#ifndef TARTAN
int findNearest(const JOINT_CFG &q) {
    int bestIdx = 0;
    float minDist = getNorm(rrtVertices[0], q);

    for (int idx = 1; idx < static_cast<int>(rrtVertices.size()); idx++) {
        float d = getNorm(rrtVertices[idx], q);
        if (d < minDist) {
            bestIdx = idx;
            minDist = d;
        }
    }

    return bestIdx;
}
#endif

#ifdef TARTAN
int findNearest(const JOINT_CFG &q) { return lsh.findNearest(q); }
#endif

void run(const JOINT_CFG &start, const JOINT_CFG &goal, float threshold,
         int maxSamples, float goalBias) {

    std::vector<int> rrtEdges;
    rrtVertices.push_back(start);

#ifdef TARTAN
    lsh.add(start, rrtVertices.size() - 1);
#endif

    rrtEdges.push_back(0);
    bool foundSol = false;

    while (static_cast<int>(rrtVertices.size()) < maxSamples) {
        JOINT_CFG qRand = sampleRobotCfg();
        if (static_cast<float>(rand()) / RAND_MAX < 0.05 ) qRand = goal;

#ifndef HIGHPERF
        auto t0 = high_resolution_clock::now();
#endif

        int idxNear = findNearest(qRand);

#ifndef HIGHPERF
        auto t1 = high_resolution_clock::now();
        nnsTime += duration_cast<nanoseconds>(t1 - t0).count() * 1e-9;
#endif

        assert(idxNear < static_cast<int>(rrtEdges.size()));
        assert(idxNear < static_cast<int>(rrtVertices.size()));
        JOINT_CFG qNear = rrtVertices[idxNear];
        assert(qNear.size() == qRand.size());

        JOINT_CFG qConnect;
        float randNearDist = getNorm(qRand, qNear);

        if (randNearDist > threshold) {
            float f = threshold / randNearDist;
            for (int i = 0; i < static_cast<int>(qRand.size()); i++) {
                qConnect.push_back(qNear[i] + f * (qRand[i] - qNear[i]));
            }
        } else {
            qConnect = qRand;
        }

        bool y = detectCollEdge(qConnect, qNear);
        if (!y) {
            rrtVertices.push_back(qConnect);

#ifdef TARTAN
            lsh.add(qConnect, rrtVertices.size() - 1);
#endif

            rrtEdges.push_back(idxNear);
        }

#ifndef HIGHPERF
        auto t2 = high_resolution_clock::now();
#endif

        idxNear = findNearest(goal);

#ifndef HIGHPERF
        auto t3 = high_resolution_clock::now();
        nnsTime += duration_cast<nanoseconds>(t3 - t2).count() * 1e-9;
#endif
        if (getNorm(goal, rrtVertices[idxNear]) < threshold) {
            rrtVertices.push_back(goal);
            rrtEdges.push_back(idxNear);
            foundSol = true;
            break;
        }
    }

    assert(rrtVertices.size() == rrtEdges.size());

    if (foundSol) {
        // Last vertex is goal
        int c = static_cast<int>(rrtVertices.size()) - 1;
        JOINT_CFG cfg1 = rrtVertices[c];
        path.push_back(cfg1);
        do {
            c = rrtEdges[c];
            JOINT_CFG cfg2 = rrtVertices[c];
            path.push_back(cfg2);

            for (size_t j = 0; j < cfg1.size(); j++) {
                controlSignals.push_back(
                    pids[j].update(cfg1[j], cfg2[j], 0.01));
            }

            cfg1 = cfg2;
        } while (c != 0);
    }
}

JOINT_CFG sampleRobotCfg() {
    JOINT_CFG cfg;
    for (int i = 0; i < numJoints; i++) {
        float r = static_cast<float>(rand()) / RAND_MAX;
        cfg.push_back(qMin + (qMax - qMin) * r);
    }

    return cfg;
}

/**
 * @brief 检测机械臂在特定关节配置下是否与环境障碍物发生碰撞（使用Octree优化版本）
 * 
 * @param ang 机械臂的关节配置（包含各关节角度信息）
 * @return bool 如果检测到碰撞返回true，否则返回false
 * @note 该版本使用Octree空间索引优化碰撞检测，只对可能碰撞的障碍物进行详细检测
 */


bool detectCollNode(const JOINT_CFG ang) {
        // 1. 重置当前配置的统计数据
    env->resetOctreeAccessStats();
    std::vector<int> potentialCollisions;
    std::vector<int> accessedNodes;

    // 1. 根据关节配置计算机械臂各碰撞块的位置和姿态信息
    compCollBlockPoints(ang);

    // 2. 获取环境中的障碍物信息
    auto pointsObs = env->getPointsObs();
    auto axesObs = env->getAxesObs();
    
    // 确保障碍物的点和轴数据数量一致
    assert(pointsObs.size() == axesObs.size());

    // 使用原子变量存储碰撞状态，确保多线程安全
    std::atomic<bool> collisionDetected(false);



#ifdef HIGHPERF
    // 使用OpenMP并行区域，但不在并行循环中使用break
    #pragma omp parallel num_threads(4)
    {
        int threadId = omp_get_thread_num();
        int numThreads = omp_get_num_threads();
        
        // 每个线程处理一部分碰撞块
        for (int i = threadId; i < 4 && !collisionDetected.load(std::memory_order_relaxed); i += numThreads) {
            // 为每个线程创建局部变量，避免数据竞争
            float localCPoints[9][3];
            float localCAxes[3][3];
            
            // 复制全局数据到局部变量
            for (int j = 0; j < 9; ++j) {
                for (int k = 0; k < 3; ++k) {
                    localCPoints[j][k] = cPoints[i][j][k];
                }
            }
            for (int j = 0; j < 3; ++j) {
                for (int k = 0; k < 3; ++k) {
                    localCAxes[j][k] = cAxes[i][j][k];
                }
            }

            // 计算当前碰撞块的最小包围盒（AABB）
            float minX = FLT_MAX, minY = FLT_MAX, minZ = FLT_MAX;
            float maxX = -FLT_MAX, maxY = -FLT_MAX, maxZ = -FLT_MAX;
            
            // 使用局部变量计算包围盒
            for (int j = 0; j < 9; ++j) {
                minX = std::min(minX, localCPoints[j][0]);
                minY = std::min(minY, localCPoints[j][1]);
                minZ = std::min(minZ, localCPoints[j][2]);
                maxX = std::max(maxX, localCPoints[j][0]);
                maxY = std::max(maxY, localCPoints[j][1]);
                maxZ = std::max(maxZ, localCPoints[j][2]);
            }
            
            // 再次检查碰撞状态
            if (collisionDetected.load(std::memory_order_relaxed)) {
                continue;  // 跳过当前迭代
            }

            // 使用Octree空间索引查找可能碰撞的障碍物
            std::vector<int> potentialCollisions;
            env->findPotentialCollisions(minX, minY, minZ, maxX, maxY, maxZ, potentialCollisions, accessedNodes);

                
            // 只对可能碰撞的障碍物进行详细检测
            for (int j : potentialCollisions) {
                // 每次循环开始都检查碰撞状态
                if (collisionDetected.load(std::memory_order_relaxed)) {
                    break;  // 退出内部循环
                }

                // 使用局部变量进行碰撞检测，避免数据竞争
                if (cuboidCuboidCollision(localCPoints, localCAxes, pointsObs[j].point, axesObs[j].axes)) {
                    // 设置碰撞状态
                    collisionDetected.store(true, std::memory_order_relaxed);
                    break;  // 退出当前循环
                }
            }
        }
        
    }
#else
    // 非并行版本，保持原有逻辑
    for (int i = 0; i < 4; i++) {
        // 为每个线程创建局部变量，避免数据竞争
        float localCPoints[9][3];
        float localCAxes[3][3];
        
        // 复制全局数据到局部变量
        for (int j = 0; j < 9; ++j) {
            for (int k = 0; k < 3; ++k) {
                localCPoints[j][k] = cPoints[i][j][k];
            }
        }
        for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 3; ++k) {
                localCAxes[j][k] = cAxes[i][j][k];
            }
        }

        // 计算当前碰撞块的最小包围盒（AABB）
        float minX = FLT_MAX, minY = FLT_MAX, minZ = FLT_MAX;
        float maxX = FLT_MIN, maxY = FLT_MIN, maxZ = FLT_MIN;
        
        // 使用局部变量计算包围盒
        for (int j = 0; j < 9; ++j) {
            minX = std::min(minX, localCPoints[j][0]);
            minY = std::min(minY, localCPoints[j][1]);
            minZ = std::min(minZ, localCPoints[j][2]);
            maxX = std::max(maxX, localCPoints[j][0]);
            maxY = std::max(maxY, localCPoints[j][1]);
            maxZ = std::max(maxZ, localCPoints[j][2]);
        }

        // 使用Octree空间索引查找可能碰撞的障碍物
        std::vector<int> potentialCollisions;
        env->findPotentialCollisions(minX, minY, minZ, maxX, maxY, maxZ, potentialCollisions, accessedNodes);
        
        // 只对可能碰撞的障碍物进行详细检测
        for (int j : potentialCollisions) {
            // 使用局部变量进行碰撞检测，避免数据竞争
            if (cuboidCuboidCollision(localCPoints, localCAxes, pointsObs[j].point, axesObs[j].axes)) {
                // 设置碰撞状态
                collisionDetected.store(true, std::memory_order_relaxed);
                break;  // 退出当前循环
            }
        }
        
        if (collisionDetected.load()) {
            break;  // 退出外层循环
        }
    }
#endif
      // 4. 计算与上一个配置的重叠率（如果有上一个配置）
    if (!lastAccessedNodes.empty()) {
        double overlap = env->calculateOverlapRate(lastAccessedNodes);
        totalOverlapRate += overlap;
        overlapCount++;
        std::cout << "the redundant access rate of the current configuration with the last configuration: " << overlap << std::endl;
    }
    
    // 5. 保存当前配置的访问节点，供下一次计算
    lastAccessedNodes = env->accessStats.accessedNodes;  
    return collisionDetected.load();
}
/**
 * @brief 检测机械臂在两个关节配置之间移动时是否与环境障碍物发生碰撞
 * 
 * 该函数采用分段线性插值的方法，在起始关节配置(ang1)和目标关节配置(ang2)之间
 * 生成numSteps个中间关节配置，并对每个中间配置调用detectCollNode函数进行碰撞检测。
 * 如果任何一个中间配置发生碰撞，则认为该运动轨迹不可行。
 * 
 * @param ang1 起始关节配置（包含各关节角度信息的向量）
 * @param ang2 目标关节配置（包含各关节角度信息的向量）
 * @param numSteps 插值步数，用于控制碰撞检测的精度
 *                 步数越多，检测精度越高，但计算开销越大
 * 
 * @return bool 如果检测到任何碰撞返回true，表示运动轨迹不可行；否则返回false
 * 
 * @note 该函数是机械臂路径规划中的关键组件，用于确保规划的路径在运动学上是可行的
 * @see detectCollNode 用于检测单个关节配置的碰撞情况
 */
bool detectCollEdge(const JOINT_CFG &ang1, const JOINT_CFG &ang2,
                    int numSteps) {
    // 验证起始和目标关节配置的维度是否一致
    assert(ang1.size() == ang2.size());

    // 计算每一步的插值系数增量
    float stride = 1.0 / (numSteps - 1);
    
    // 在起始和目标配置之间生成中间配置并进行碰撞检测
    for (float s = 0; s <= 1; s += stride) {
        // 创建中间关节配置
        JOINT_CFG ang;
        
        // 对每个关节进行线性插值计算中间角度
        for (size_t k = 0; k < ang1.size(); k++) {
            ang.push_back(ang1[k] + s * (ang2[k] - ang1[k]));
        }

        // 检测当前中间关节配置是否发生碰撞
        if (detectCollNode(ang)) return true;  // 发生碰撞，立即返回true
    }

    // 所有中间配置都未发生碰撞，返回false
    return false;
}

void forwardKin(const JOINT_CFG &ang) {
    for (int i = 0; i < numJoints; i++) {
        q[i] = ang[i];
    }

    auto isAxis = [&](int idx, const float(&c)[3]) {
        return std::equal(std::begin(axis[idx]), std::end(axis[idx]),
                          std::begin(c));
    };

    // Compute current joint and end effector coordinate frames
    // Notice not all joints rotate about the z axis!
    for (int i = 0; i < 6; i++) {
        if (isAxis(i, {0, 0, 1})) {
            float t[4][4] = {{cosf(q[i]), -sinf(q[i]), 0, 0},
                             {sinf(q[i]), cosf(q[i]), 0, 0},
                             {0, 0, 1, 0},
                             {0, 0, 0, 1}};
            std::copy(&t[0][0], &t[0][0] + 16, &TJoint[i][0][0]);
        } else if (isAxis(i, {-1, 0, 0})) {
            float t[4][4] = {{1, 0, 0, 0},
                             {0, cosf(q[i]), sinf(q[i]), 0},
                             {0, -sinf(q[i]), cosf(q[i]), 0},
                             {0, 0, 0, 1}};
            std::copy(&t[0][0], &t[0][0] + 16, &TJoint[i][0][0]);
        } else if (isAxis(i, {0, 1, 0})) {
            float t[4][4] = {{cosf(q[i]), 0, sinf(q[i]), 0},
                             {0, 1, 0, 0},
                             {-sinf(q[i]), 0, cosf(q[i]), 0},
                             {0, 0, 0, 1}};
            std::copy(&t[0][0], &t[0][0] + 16, &TJoint[i][0][0]);
        } else {
            panic("Axis rotation is not defined");
        }

        if (i == 0) {
            matrixMultiplication<float, 4, 4, 4, 4>(TLink[i], TJoint[i],
                                                    TCurr[i]);
        } else {
            float temp[4][4];
            matrixMultiplication<float, 4, 4, 4, 4>(TCurr[i - 1], TLink[i],
                                                    temp);
            matrixMultiplication<float, 4, 4, 4, 4>(temp, TJoint[i], TCurr[i]);
        }
    }
}

void compCollBlockPoints(const JOINT_CFG &ang) {
    forwardKin(ang);

    // Compute current collision boxes for the arm
    for (int i = 0; i < 4; i++) {
        int idx = cIdx[i];
        matrixMultiplication<float, 4, 4, 4, 4>(
            TCurr[idx] /*Joint frame*/, TBlock[i] /*Local box transform*/,
            TColl[i]);

        for (int j = 0; j < 3; j++) {
            for (int k = 0; k < 3; k++) {
                cAxes[i][j][k] = TColl[i][k][j];
            }
        }

        blockDescToBoundingBox(TColl[i], cDim[i], cPoints[i]);
    }
}

float getNorm(const JOINT_CFG &q1, const JOINT_CFG &q2) {
    assert(q1.size() == q2.size());
    float dist = 0;
    for (int i = 0; i < static_cast<int>(q1.size()); i++) {
        dist += (q1[i] - q2[i]) * (q1[i] - q2[i]);
    }
    return sqrt(dist);
}