#ifndef NETWORK_HPP
#define NETWORK_HPP

#include "layer.hpp"
#include "common/network/network_base.hpp"
#include "common/activation/activation.hpp"
#include "common/loss_function/i_loss_function.hpp"
#include "common/loss_function/mse.hpp"
#include "common/optimizer/i_optimizer.hpp"
#include "common/optimizer/sgd.hpp"
#include <vector>
#include <memory>

namespace fnn {

class Network : public common::network::NetworkBase {
private:
    std::vector<Layer> layers;
    
    // Calculate hidden layer error terms (from back to front) 计算隐藏层误差项（从后往前）
    void calculateHiddenLayerErrors();

public:
    // Constructor 构造函数
    //=======================================
    // topology: network topology (layer sizes) 网络拓扑结构（各层大小）
    // activationFunc: activation function for all layers 所有层的激活函数
    // derivFunc: derivative function for all layers 所以层的激活函数导数 
    // lossFunc: 损失函数
    // optimizer: 优化器
    //=======================================
    // Attention:
    // - To create a network safely, use fnn::createNetwork() instead
    // - 为了安全地创建网络，务必使用 fnn::createNetwork() 代替直接调用构造函数
    Network(const std::vector<int>& topology,
            common::activation::ActivationFunction activationFunc,
            common::activation::ActivationDerivative derivFunc,
            std::shared_ptr<common::loss::ILossFunction> lossFunc,
            std::shared_ptr<common::optimizer::IOptimizer> optimizer);
    
    // Forward propagation 前向传播
    void feedForward(const std::vector<double>& inputs) override;
    
    // Backward propagation 反向传播
    void backPropagate(const std::vector<double>& targetOutputs) override;
    
    // Update weights 更新权重
    void updateWeights() override;
    
    // Get the outputs of the network 获取网络输出
    std::vector<double> getOutputs() const override;
    
    // Get errors for chain backpropagation (returns first hidden layer errors)
    // 获取用于链式反向传播的误差（返回第一层隐藏层的误差项）
    std::vector<double> getErrorsForChainPropagation() const override;
    
    // Backward propagation from errors (for chain backpropagation) 
    // 从误差进行反向传播用于链式反向传播
    void backPropagateFromErrors(const std::vector<double>& chainErrors) override;
    
    // Get network type identifier 获取网络类型标识符
    std::string getNetworkType() const override;
    
    // Save network parameters to output stream 保存网络参数到输出流
    void saveParameters(std::ostream& os) const override;
    
    // Load network parameters from input stream 从输入流加载网络参数
    bool loadParameters(std::istream& is) override;
};

// Helper function to create FNN network
// 辅助函数：创建FNN网络
// This function creates default loss function (MSE) and optimizer (SGD with lr=0.01) if not provided
// 如果未提供，此函数会创建默认损失函数（MSE）和优化器（SGD，学习率0.01）
inline Network* createNetwork(
    const std::vector<int>& topology,
    common::activation::ActivationFunction activationFunc = common::activation::sigmoid,
    common::activation::ActivationDerivative derivFunc = nullptr,
    std::shared_ptr<common::loss::ILossFunction> lossFunc = nullptr,
    std::shared_ptr<common::optimizer::IOptimizer> optimizer = nullptr) {
    // Note: derivFunc will automatically lookup from mapping table if it is nullptr
    // 注意：如果 derivFunc 为 nullptr，则会自动从映射表查找
        
    // Create default loss function if not provided 未提供则创建默认损失函数
    if (lossFunc == nullptr) {
        lossFunc = std::make_shared<common::loss::MSE>();
    }
    
    // Create default optimizer if not provided 未提供则创建默认优化器
    // Use default learning rate (0.01) 使用默认学习率（0.01）
    if (optimizer == nullptr) {
        optimizer = std::make_shared<common::optimizer::SGD>(0.01);
    }
    
    return new Network(topology, activationFunc, derivFunc, lossFunc, optimizer);
}

} // namespace fnn

#endif // NETWORK_HPP