#ifndef NETWORK_BASE_HPP
#define NETWORK_BASE_HPP

#include "i_network.hpp"
#include "../loss_function/i_loss_function.hpp"
#include "../optimizer/i_optimizer.hpp"
#include <memory>

namespace common {
namespace network {

// Base class for network 网络基类
// Subclasses (FNN, CNN, RNN, etc.) need to implement network-specific operations
// 子类（FNN、CNN、RNN等）需实现网络特定的操作，如前向传播、反向传播、更新权重等
class NetworkBase : public INetwork {
protected:
    // Loss function 损失函数
    std::shared_ptr<common::loss::ILossFunction> lossFunction;
    
    // Optimizer 优化器
    std::shared_ptr<common::optimizer::IOptimizer> optimizer;

public:
    NetworkBase() = default;
    virtual ~NetworkBase() = default;
    
    // Set loss function 设置损失函数
    void setLossFunction(std::shared_ptr<common::loss::ILossFunction> lossFunc) override;
    
    // Set optimizer 设置优化器
    void setOptimizer(std::shared_ptr<common::optimizer::IOptimizer> optim) override;
    
    // Calculate the error of the network based on the loss function 计算网络误差
    double calculateError(const std::vector<double>& targetOutputs) const override;
    
    // Protected helper to get loss function 获取损失函数
    std::shared_ptr<common::loss::ILossFunction> getLossFunction() const {
        return lossFunction;
    }
    
    // Protected helper to get optimizer 获取优化器
    std::shared_ptr<common::optimizer::IOptimizer> getOptimizer() const {
        return optimizer;
    }
};

} // namespace network
} // namespace common

#endif // NETWORK_BASE_HPP

