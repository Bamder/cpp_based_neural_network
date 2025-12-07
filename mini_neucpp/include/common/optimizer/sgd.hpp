#ifndef SGD_HPP
#define SGD_HPP

#include "optimizer_base.hpp"

namespace common {
namespace optimizer {

// Stochastic gradient descent optimizer 随机梯度下降优化器
class SGD : public OptimizerBase {
public:
    explicit SGD(double learningRate = 0.01) : OptimizerBase(learningRate) {}
    
    ~SGD() override = default;
    
    // Update weight 更新权重
    void updateWeight(double& weight, double gradient, int layerIndex, int neuronIndex, int weightIndex) override;
    
    // Update bias 更新偏置
    void updateBias(double& bias, double gradient, int layerIndex, int neuronIndex) override;
    
    // Reset optimizer state 重置优化器状态
    void reset() override;
};

} // namespace optimizer
} // namespace common

#endif // SGD_HPP