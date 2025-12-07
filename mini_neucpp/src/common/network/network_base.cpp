#include "common/network/network_base.hpp"
#include <memory>

namespace common {
namespace network {

// Set loss function 设置损失函数
void NetworkBase::setLossFunction(std::shared_ptr<common::loss::ILossFunction> lossFunc) {
    if (lossFunc != nullptr) {
        lossFunction = lossFunc;
    }
}

// Set optimizer 设置优化器
void NetworkBase::setOptimizer(std::shared_ptr<common::optimizer::IOptimizer> optim) {
    if (optim != nullptr) {
        // Reset optimizer state to ensure clean start 重置优化器状态，确保从干净状态开始
        // This is important for optimizers with internal state (e.g., Adam, Momentum)
        // 这对于有内部状态的优化器（如Adam、Momentum）很重要
        optim->reset();
        optimizer = optim;
    }
}

// Calculate the error of the network based on the loss function 计算网络误差
double NetworkBase::calculateError(const std::vector<double>& targetOutputs) const {
    if (lossFunction == nullptr) {
        return 0.0;  // No loss function set 未设置损失函数
    }
    
    const std::vector<double>& predicted = getOutputs();
    return lossFunction->calculate(predicted, targetOutputs);
}

} // namespace network
} // namespace common

