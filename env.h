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

#pragma once

#include "log.h"
#include "utils.h"
#include "octree.h"  // 新增：包含Octree头文件
#include <algorithm>
#include <cmath>     // 新增：包含数学函数头文件
#include <float.h>   // 新增：包含浮点数常量头文件
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <unordered_map>  // 新增：包含unordered_map头文件
#include <unordered_set>  // 新增：包含unordered_set头文件


struct PointsObs {
    float point[9][3];

    explicit PointsObs(float (&p)[9][3]) {
        std::copy(&p[0][0], &p[0][0] + 9 * 3, &point[0][0]);
    }
};

struct AxesObs {
    float axes[3][3];

    explicit AxesObs(float (&a)[3][3]) {
        std::copy(&a[0][0], &a[0][0] + 3 * 3, &axes[0][0]);
    }
};


class Environment {
  public:
    explicit Environment(const char *fileName) : octree(nullptr) {
        std::ifstream file(fileName);
        assert(file.good());
        std::string line;

        while (std::getline(file, line)) {
            while (line.size() && line.front() == ' ')
                line.erase(0, 1);
            while (line.size() && line.back() == ' ')
                line.pop_back();
            if (line.size() == 0) continue;
            if (line[0] == '#') continue;

            line.erase(std::remove(line.begin(), line.end(), ','), line.end());

            std::stringstream ss(line);
            float token;
            std::vector<float> nums;
            while (ss >> token) {
                nums.push_back(token);
            }
            if (nums.size() != 9) {
                std::cout << line << std::endl;
                printContainer(nums);
            }
            assert(nums.size() == 9);

            float H[4][4];
            rpyxyzToH(nums[0], nums[1], nums[2], nums[3], nums[4], nums[5], H);

            float corners[9][3];
            float dim[3] = {nums[6], nums[7], nums[8]};
            blockDescToBoundingBox(H, dim, corners);

            float axes[3][3];
            for (int i = 0; i < 3; i++) {
                for (int j = 0; j < 3; j++) {
                    axes[i][j] = H[j][i];
                }
            }

            this->pointsObs.push_back(PointsObs(corners));
            this->axesObs.push_back(AxesObs(axes));
        }

        file.close();

        // ==================== 新增：Octree构建代码 ====================
        // 计算环境边界
        float minX = FLT_MAX, minY = FLT_MAX, minZ = FLT_MAX;
        float maxX = FLT_MIN, maxY = FLT_MIN, maxZ = FLT_MIN;
        
        for (const auto& obs : pointsObs) {
            for (int i = 0; i < 9; ++i) {
                minX = std::min(minX, obs.point[i][0]);
                minY = std::min(minY, obs.point[i][1]);
                minZ = std::min(minZ, obs.point[i][2]);
                maxX = std::max(maxX, obs.point[i][0]);
                maxY = std::max(maxY, obs.point[i][1]);
                maxZ = std::max(maxZ, obs.point[i][2]);
            }
        }
        
        // 扩展边界一点，确保所有障碍物都在Octree内
        float padding = 0.1;
        
        // 修复：处理空环境情况
        if (pointsObs.empty()) {
            // 如果没有障碍物，创建一个默认大小的Octree
            minX = -1.0; minY = -1.0; minZ = -1.0;
            maxX = 1.0; maxY = 1.0; maxZ = 1.0;
        }
        
        octree = new Octree(minX - padding, minY - padding, minZ - padding,
                           maxX + padding, maxY + padding, maxZ + padding);
        
        // 将所有障碍物添加到Octree
        for (size_t i = 0; i < pointsObs.size(); ++i) {
            const auto& obs = pointsObs[i];
            // 使用障碍物中心点和最大半径作为球体近似
            float centerX = obs.point[0][0];
            float centerY = obs.point[0][1];
            float centerZ = obs.point[0][2];
            
            // 计算最大半径（从中心到最远角点的距离）
            float maxRadius = 0;
            for (int j = 1; j < 9; ++j) {
                float dx = obs.point[j][0] - centerX;
                float dy = obs.point[j][1] - centerY;
                float dz = obs.point[j][2] - centerZ;
                float radius = sqrt(dx*dx + dy*dy + dz*dz);
                maxRadius = std::max(maxRadius, radius);
            }
            
            octree->addObstacle(i, centerX, centerY, centerZ, maxRadius);
        }
        // ============================================================
    }

    ~Environment() {
        delete octree;
    }
    // 新增：Octree访问统计结构（放在类内部）
    struct OctreeAccessStats {
        std::unordered_map<int, int> nodeAccessCount;  // 节点ID -> 访问次数
        std::vector<int> accessedNodes;  // 本次查询访问的节点序列
        int totalQueries = 0;  // 总查询次数
        int redundantAccesses = 0;  // 冗余访问次数
        double overlapRate = 0.0;  // 重叠率
    };
    const std::vector<PointsObs>& getPointsObs() const { return pointsObs; }
    const std::vector<AxesObs>& getAxesObs() const { return axesObs; }
    
    // 新增：使用Octree查找可能碰撞的障碍物
    void findPotentialCollisions(float minX, float minY, float minZ, 
                               float maxX, float maxY, float maxZ, 
                               std::vector<int>& result,
                            std::vector<int>& accessedNodes) const;
    // 新增：获取障碍物中心
    float* getObstacleCenter(int index);
    OctreeAccessStats accessStats;  // 作为类的成员变量
    // 类的成员函数：计算/更新统计数据（你可能漏定义了这个函数）
    // env.h - Environment类public区域新增
    // 重置统计数据
    void resetOctreeAccessStats() {
        accessStats.nodeAccessCount.clear();
        accessStats.accessedNodes.clear();
        accessStats.totalQueries = 0;
        accessStats.redundantAccesses = 0;
        accessStats.overlapRate = 0.0;
    }
    
    // 记录单个节点的访问行为（统计冗余）
    void recordOctreeNodeAccess(int nodeId) {
        // 如果节点已被访问过，冗余次数+1
        if (accessStats.nodeAccessCount.find(nodeId) != accessStats.nodeAccessCount.end()) {
            accessStats.redundantAccesses++;
        }
        // 更新节点总访问次数
        accessStats.nodeAccessCount[nodeId]++;
        // 记录本次访问的节点序列
        accessStats.accessedNodes.push_back(nodeId);
    }
    
    // 计算相邻配置的Octree节点访问重叠率
    // prevAccessedNodes: 上一个配置访问的节点列表
    double calculateOverlapRate(const std::vector<int>& prevAccessedNodes) {
        if (accessStats.accessedNodes.empty() || prevAccessedNodes.empty()) {
            return 0.0;
        }
        // 转换为集合方便计算交/并集
        std::unordered_set<int> currSet(accessStats.accessedNodes.begin(), accessStats.accessedNodes.end());
        std::unordered_set<int> prevSet(prevAccessedNodes.begin(), prevAccessedNodes.end());
        
        // 计算交集大小
        int intersection = 0;
        for (int nodeId : prevSet) {
            if (currSet.count(nodeId)) {
                intersection++;
            }
        }
        // 计算并集大小 = 两个集合大小和 - 交集
        int unionSize = currSet.size() + prevSet.size() - intersection;
        // 计算重叠率（避免除零）
        double overlap = unionSize == 0 ? 0.0 : (double)intersection / unionSize;
        accessStats.overlapRate = overlap;
        return overlap;
    }
    
    // 输出统计结果（调试用）
    void printOctreeAccessStats() const {
        std::cout << "===== Octree Total accessed nodes =====" << std::endl;
        std::cout << "Total Queries: " << accessStats.totalQueries << std::endl;
        std::cout << "Redundant Accesses: " << accessStats.redundantAccesses << std::endl;
        std::cout << "Overlap Rate: " << accessStats.overlapRate << std::endl;
        std::cout << "Total Accessed Nodes: " << accessStats.nodeAccessCount.size() << std::endl;
    }

  private:
    std::vector<PointsObs> pointsObs;
    std::vector<AxesObs> axesObs;
    Octree* octree; // 新增：Octree指针
};

// 修复：将函数实现移到类定义之后
inline float* Environment::getObstacleCenter(int index) {
    static float center[3];
    const auto& obs = pointsObs[index];
    center[0] = obs.point[0][0];
    center[1] = obs.point[0][1];
    center[2] = obs.point[0][2];
    return center;
}



// 修复：将函数实现移到类定义之后
inline void Environment::findPotentialCollisions(float minX, float minY, float minZ, 
                                               float maxX, float maxY, float maxZ, 
                                               std::vector<int>& result,
                                               std::vector<int>& accessedNodes) const {
    if (octree) {  // 修复：添加空指针检查
        // 传递this指针给Octree，用于统计
        octree->findPotentialCollisions(minX, minY, minZ, maxX, maxY, maxZ, result, accessedNodes, const_cast<Environment*>(this));
    }
}