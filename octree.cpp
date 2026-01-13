// octree.cpp
#include "octree.h"
#include "env.h"  // 这里必须包含env.h来获取Environment类的完整定义
OctreeNode::OctreeNode(float minX, float minY, float minZ, float maxX, float maxY, float maxZ)
    : minX(minX), minY(minY), minZ(minZ), maxX(maxX), maxY(maxY), maxZ(maxZ) {
    for (int i = 0; i < 8; ++i) {
        children[i] = nullptr;
    }
}

OctreeNode::~OctreeNode() {
    for (int i = 0; i < 8; ++i) {
        delete children[i];
    }
}

bool OctreeNode::isLeaf() const {
    return children[0] == nullptr;
}

// 更新：修改addObstacle函数，接收障碍物信息向量
void OctreeNode::addObstacle(int index, float centerX, float centerY, float centerZ, float radius, 
                            const std::vector<ObstacleInfo>& obstacleInfos) {
    // 如果是叶子节点且包含的障碍物数量较少，直接添加
    if (isLeaf() && obstacleIndices.size() < 8) {
        obstacleIndices.push_back(index);
        return;
    }
    
    // 如果是叶子节点但包含的障碍物数量较多，分裂节点
    if (isLeaf()) {
        float midX = (minX + maxX) / 2;
        float midY = (minY + maxY) / 2;
        float midZ = (minZ + maxZ) / 2;
        
        children[0] = new OctreeNode(minX, minY, minZ, midX, midY, midZ);
        children[1] = new OctreeNode(midX, minY, minZ, maxX, midY, midZ);
        children[2] = new OctreeNode(minX, midY, minZ, midX, maxY, midZ);
        children[3] = new OctreeNode(midX, midY, minZ, maxX, maxY, midZ);
        children[4] = new OctreeNode(minX, minY, midZ, midX, midY, maxZ);
        children[5] = new OctreeNode(midX, minY, midZ, maxX, midY, maxZ);
        children[6] = new OctreeNode(minX, midY, midZ, midX, maxY, maxZ);
        children[7] = new OctreeNode(midX, midY, midZ, maxX, maxY, maxZ);
        
        // 将现有障碍物分配到子节点
        for (int existingIndex : obstacleIndices) {
            // 从障碍物信息向量中获取信息，不再依赖外部env变量
            const ObstacleInfo& info = obstacleInfos[existingIndex];
            
            int childIndex = 0;
            if (info.center[0] > midX) childIndex |= 1;
            if (info.center[1] > midY) childIndex |= 2;
            if (info.center[2] > midZ) childIndex |= 4;
            
            children[childIndex]->addObstacle(existingIndex, info.center[0], info.center[1], info.center[2], info.radius, obstacleInfos);
        }
        obstacleIndices.clear();
    }
    
    // 将新障碍物分配到合适的子节点
    int childIndex = 0;
    float midX = (minX + maxX) / 2;
    float midY = (minY + maxY) / 2;
    float midZ = (minZ + maxZ) / 2;
    
    if (centerX > midX) childIndex |= 1;
    if (centerY > midY) childIndex |= 2;
    if (centerZ > midZ) childIndex |= 4;
    
    children[childIndex]->addObstacle(index, centerX, centerY, centerZ, radius, obstacleInfos);
}

void OctreeNode::findPotentialCollisions(float minX, float minY, float minZ, 
                                         float maxX, float maxY, float maxZ, 
                                         std::vector<int>& result,
                                        std::vector<int>& accessedNodes) 
{

    // 记录当前节点被访问
    accessedNodes.push_back(reinterpret_cast<intptr_t>(this));
    // 如果当前节点与查询范围不重叠，直接返回
    if (maxX < this->minX || minX > this->maxX ||
        maxY < this->minY || minY > this->maxY ||
        maxZ < this->minZ || minZ > this->maxZ) {
        return;
    }
    
    // 如果是叶子节点，返回所有障碍物
    if (isLeaf()) {
        result.insert(result.end(), obstacleIndices.begin(), obstacleIndices.end());
        return;
    }
    
    // 否则查询所有子节点
    for (int i = 0; i < 8; ++i) {
        children[i]->findPotentialCollisions(minX, minY, minZ, maxX, maxY, maxZ, result,accessedNodes);
    }
}

Octree::Octree(float minX, float minY, float minZ, float maxX, float maxY, float maxZ)
    : minX(minX), minY(minY), minZ(minZ), maxX(maxX), maxY(maxY), maxZ(maxZ) {
    root = new OctreeNode(minX, minY, minZ, maxX, maxY, maxZ);
}

Octree::~Octree() {
    delete root;
}

void Octree::addObstacle(int index, float centerX, float centerY, float centerZ, float radius) {
    // 存储障碍物信息 - 修复符号比较警告
    if (static_cast<size_t>(index) >= obstacleInfos.size()) {
        obstacleInfos.resize(index + 1);
    }
    obstacleInfos[index].center[0] = centerX;
    obstacleInfos[index].center[1] = centerY;
    obstacleInfos[index].center[2] = centerZ;
    obstacleInfos[index].radius = radius;
    
    // 调用根节点的addObstacle方法，并传递障碍物信息
    root->addObstacle(index, centerX, centerY, centerZ, radius, obstacleInfos);
}

void Octree::findPotentialCollisions(float minX, float minY, float minZ, 
                                     float maxX, float maxY, float maxZ, 
                                     std::vector<int>& result,
                                     std::vector<int>& accessedNodes,
                                    Environment* env) {
    if (root) {
        root->findPotentialCollisions(minX, minY, minZ, maxX, maxY, maxZ, result, accessedNodes);
        // 遍历访问的节点，传递给Environment统计
        if (env != nullptr) {
            for (int nodeId : accessedNodes) {
                // 注意：原代码中nodeId是reinterpret_cast<intptr_t>(this)，直接用即可
                env->recordOctreeNodeAccess(nodeId);
            }
            env->accessStats.totalQueries++; // 总查询次数+1
        }
    }
}