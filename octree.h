// octree.h
#pragma once
// 前向声明 Environment 类，替代 #include "env.h"
class Environment;
#include <vector>
#include <array>
#include "utils.h"


// 新增：存储障碍物信息的结构体
struct ObstacleInfo {
    float center[3];  // 障碍物中心点
    float radius;     // 障碍物半径
};

struct OctreeNode {
    // 节点边界
    float minX, minY, minZ;
    float maxX, maxY, maxZ;
    
    // 子节点（八叉树有8个子节点）
    OctreeNode* children[8];
    
    // 叶子节点存储的障碍物索引
    std::vector<int> obstacleIndices;
    
    // 构造函数
    OctreeNode(float minX, float minY, float minZ, float maxX, float maxY, float maxZ);
    ~OctreeNode();
    
    // 判断是否为叶子节点
    bool isLeaf() const;
    
    // 更新：添加障碍物时需要传递障碍物信息
    void addObstacle(int index, float centerX, float centerY, float centerZ, float radius, 
                    const std::vector<ObstacleInfo>& obstacleInfos);
    
    // 查找可能碰撞的障碍物
    void findPotentialCollisions(float minX, float minY, float minZ, 
                                 float maxX, float maxY, float maxZ, 
                                 std::vector<int>& result,
                                 std::vector<int>& accessedNodes);
};

class Octree {
private:
    OctreeNode* root;
    float minX, minY, minZ;
    float maxX, maxY, maxZ;
    std::vector<ObstacleInfo> obstacleInfos;  // 新增：存储障碍物信息
    
public:
    Octree(float minX, float minY, float minZ, float maxX, float maxY, float maxZ);
    ~Octree();
    
    // 添加障碍物
    void addObstacle(int index, float centerX, float centerY, float centerZ, float radius);
    
    // 查找可能碰撞的障碍物
    void findPotentialCollisions(float minX, float minY, float minZ, 
                                float maxX, float maxY, float maxZ, 
                                std::vector<int>& result,
                                std::vector<int>& accessedNodes,
                            Environment* env = nullptr);
};