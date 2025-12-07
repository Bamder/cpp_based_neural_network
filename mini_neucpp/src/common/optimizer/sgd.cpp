#include "common/optimizer/sgd.hpp"

namespace common {
namespace optimizer {
// Stochastic gradient descent optimizer 随机梯度下降优化器
// Formula: weight/bias = weight/bias - learningRate * gradient
// 公式：权重/偏置 = 权重/偏置 - 学习率 * 梯度


// Update weight 更新权重
void SGD::updateWeight(double& weight, double gradient, int layerIndex, int neuronIndex, int weightIndex) {
    weight -= learningRate_ * gradient;
}

// Update bias 更新偏置
void SGD::updateBias(double& bias, double gradient, int layerIndex, int neuronIndex) {
    bias -= learningRate_ * gradient;
}

// Reset optimizer state 重置优化器状态
void SGD::reset() {
}

} // namespace optimizer
} // namespace common