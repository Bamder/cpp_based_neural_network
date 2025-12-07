#ifndef OPTIMIZER_BASE_HPP
#define OPTIMIZER_BASE_HPP

#include "i_optimizer.hpp"

namespace common {
namespace optimizer {

// Optimizer abstract base class, implements common functionality of IOptimizer interface 优化器抽象基类，实现IOptimizer接口的通用功能
class OptimizerBase : public IOptimizer {
public:
    explicit OptimizerBase(double learningRate = 0.01) : learningRate_(learningRate) {}
    
    virtual ~OptimizerBase() = default;
    
    // Get learning rate 获取学习率
    double getLearningRate() const override {
        return learningRate_;
    }
    
    // Set learning rate 设置学习率
    void setLearningRate(double learningRate) override {
        learningRate_ = learningRate;
    }
    
    // Reset optimizer state 重置优化器状态
    void reset() override {
    }
    
    // Default implementation for updating weight (subclasses should override) 更新权重的默认实现（子类应重写）
    void updateWeight(double& weight, double gradient, int layerIndex, int neuronIndex, int weightIndex) override {
        // Default implementation uses basic gradient descent 默认实现使用基本的梯度下降
        weight -= learningRate_ * gradient;
    }
    
    // Default implementation for updating bias (subclasses should override) 更新偏置的默认实现（子类应重写）
    void updateBias(double& bias, double gradient, int layerIndex, int neuronIndex) override {
        // Default implementation uses basic gradient descent 默认实现使用基本的梯度下降
        bias -= learningRate_ * gradient;
    }
    
protected:
    double learningRate_; // Learning rate 学习率
};

} // namespace optimizer
} // namespace common

#endif // OPTIMIZER_BASE_HPP