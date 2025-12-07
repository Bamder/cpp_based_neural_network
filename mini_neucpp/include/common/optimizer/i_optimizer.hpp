#ifndef I_OPTIMIZER_HPP
#define I_OPTIMIZER_HPP

#include <vector>

namespace common {
namespace optimizer {

// Optimizer interface (pure virtual base class) 优化器接口 (纯虚基类)
class IOptimizer {
public:
    virtual ~IOptimizer() = default;
    
    // Update weight 更新权重
    virtual void updateWeight(double& weight, double gradient, int layerIndex, int neuronIndex, int weightIndex) = 0;
    
    // Update bias 更新偏置
    virtual void updateBias(double& bias, double gradient, int layerIndex, int neuronIndex) = 0;
    
    // Get learning rate 获取学习率
    virtual double getLearningRate() const = 0;
    
    // Set learning rate 设置学习率
    virtual void setLearningRate(double learningRate) = 0;
    
    // Reset optimizer state 重置优化器状态
    virtual void reset() = 0;
    
    // Start a new training step 开始新的训练步骤
    // Default implementation does nothing (for optimizers that don't need it)
    // 默认实现为空（适用于不需要此功能的优化器）
    // Attention:
    // - Should be called at the beginning of each updateWeights() call
    // - 应该在每次 updateWeights() 调用开始时被调用
    virtual void startStep() {}
};

} // namespace optimizer
} // namespace common

#endif // I_OPTIMIZER_HPP