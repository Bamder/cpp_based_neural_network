#ifndef I_NETWORK_HPP
#define I_NETWORK_HPP

#include "../loss_function/i_loss_function.hpp"
#include "../optimizer/i_optimizer.hpp"
#include <vector>
#include <memory>
#include <string>
#include <iostream>

namespace common {
namespace network {

// Network interface 网络接口
class INetwork {
public:
    virtual ~INetwork() = default;
    
    // Set loss function 设置损失函数
    virtual void setLossFunction(std::shared_ptr<common::loss::ILossFunction> lossFunc) = 0;
    
    // Set optimizer 设置优化器
    virtual void setOptimizer(std::shared_ptr<common::optimizer::IOptimizer> optimizer) = 0;
    
    // Forward propagation 前向传播
    virtual void feedForward(const std::vector<double>& inputs) = 0;
    
    // Backward propagation 反向传播
    virtual void backPropagate(const std::vector<double>& targetOutputs) = 0;
    
    // Update weights 更新权重
    virtual void updateWeights() = 0;
    
    // Get the outputs of the network 获取网络输出
    virtual std::vector<double> getOutputs() const = 0;
    
    // Calculate the error of the network based on the loss function 计算网络误差
    virtual double calculateError(const std::vector<double>& targetOutputs) const = 0;
    
    // Get errors for chain backpropagation (returns first hidden layer errors)
    // 获取用于链式反向传播的误差（返回第一层隐藏层的误差项）
    // Note: Input layer is the output layer of the previous network
    // 注意：输入层是前一个网络的输出层
    virtual std::vector<double> getErrorsForChainPropagation() const = 0;
    
    // Backward propagation from errors (for chain backpropagation) 
    // 从误差进行反向传播用于链式反向传播
    // chainErrors: errors from next network's first hidden layer for chain propagation
    // 参数来自下一个网络第一层隐藏层的误差，用于链式传播
    virtual void backPropagateFromErrors(const std::vector<double>& chainErrors) = 0;
    
    // Get network type identifier (e.g., "FNN", "CNN", "RNN") 获取网络类型标识符
    // Used for serialization/deserialization 用于序列化/反序列化
    virtual std::string getNetworkType() const = 0;
    
    // Save network parameters to output stream 保存网络参数到输出流
    // Output stream is offered by save() method of model(the caller of this method)
    // 输出流由模型（调用此方法的模型）的 save() 方法提供
    virtual void saveParameters(std::ostream& os) const = 0;
    
    // Load network parameters from input stream 从输入流加载网络参数
    // Attention:
    // - Network structure (topology) must be defined in model constructor before calling this
    // - 必须预先在模型构造函数中定义网络结构（拓扑结构）后，才能调用此方法加载参数
    virtual bool loadParameters(std::istream& is) = 0;
};

} // namespace network
} // namespace common

#endif // I_NETWORK_HPP

