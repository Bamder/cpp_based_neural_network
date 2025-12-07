#include "fnn/optimizer/momentum.hpp"

namespace fnn {
namespace optimizer {
// momentum optimizer Momentum优化器
// Formula: 
// 1.weightMomentums = momentum * weightMomentums + learningRate * gradient
// 2.weight = weight - weightMomentums
// 3.biasMomentums = momentum * biasMomentums + learningRate * gradient
// 4.bias = bias - biasMomentums
// 公式：
// 1.权重动量 = 动量系数 * 权重动量 + 学习率 * 梯度
// 2.权重 = 权重 - 权重动量
// 3.偏置动量 = 动量系数 * 偏置动量 + 学习率 * 梯度
// 4.偏置 = 偏置 - 偏置动量

// Initialize momentum cache 初始化动量缓存
void Momentum::initMomentums(int layerIndex, int neuronIndex, int weightIndex) {
    // Ensure layer at layerIndex exists 确保layerIndex对应的层存在
    if (layerIndex >= weightMomentums_.size()) {
        weightMomentums_.resize(layerIndex + 1);
        biasMomentums_.resize(layerIndex + 1);
    }
    
    // Ensure neuron at neuronIndex exists 确保neuronIndex对应的神经元存在
    if (neuronIndex >= weightMomentums_[layerIndex].size()) {
        weightMomentums_[layerIndex].resize(neuronIndex + 1);
        biasMomentums_[layerIndex].resize(neuronIndex + 1);
    }
    
    // Ensure weight at weightIndex exists 确保weightIndex对应的权重存在
    if (weightIndex >= weightMomentums_[layerIndex][neuronIndex].size()) {
        weightMomentums_[layerIndex][neuronIndex].resize(weightIndex + 1, 0.0);
    }
    
    // Initialize bias momentum if not yet initialized 初始化偏置动量（如果尚未初始化）
    if (biasMomentums_[layerIndex][neuronIndex] == 0.0) {
        biasMomentums_[layerIndex][neuronIndex] = 0.0;
    }
}

// Update weight 更新权重
void Momentum::updateWeight(double& weight, double gradient, int layerIndex, int neuronIndex, int weightIndex) {
    // Initialize momentum cache 初始化动量缓存
    initMomentums(layerIndex, neuronIndex, weightIndex);
    
    // Calculate momentum term 计算动量项
    weightMomentums_[layerIndex][neuronIndex][weightIndex] = 
        momentum_ * weightMomentums_[layerIndex][neuronIndex][weightIndex] + 
        learningRate_ * gradient;
    
    // Update weight 更新权重
    weight -= weightMomentums_[layerIndex][neuronIndex][weightIndex];
}

// Update bias 更新偏置
void Momentum::updateBias(double& bias, double gradient, int layerIndex, int neuronIndex) {
    // Initialize momentum cache 初始化动量缓存
    initMomentums(layerIndex, neuronIndex, 0); // Weight index 0 only used to initialize layer and neuron 权重索引0仅用于初始化层和神经元
    
    // Calculate momentum term 计算动量项
    biasMomentums_[layerIndex][neuronIndex] = 
        momentum_ * biasMomentums_[layerIndex][neuronIndex] + 
        learningRate_ * gradient;
    
    // Update bias 更新偏置
    bias -= biasMomentums_[layerIndex][neuronIndex];
}

// Reset optimizer state 重置优化器状态
void Momentum::reset() {
    // Clear all momentum caches 清空所有动量缓存
    weightMomentums_.clear();
    biasMomentums_.clear();
}

} // namespace optimizer
} // namespace fnn