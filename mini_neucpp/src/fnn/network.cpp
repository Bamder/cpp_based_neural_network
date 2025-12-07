#include "fnn/network.hpp"
#include "fnn/layer.hpp"
#include "common/loss_function/i_loss_function.hpp"
#include "common/loss_function/mse.hpp"
#include "common/optimizer/sgd.hpp"
#include "common/activation/activation.hpp"
#include <iostream>
#include <memory>
#include <sstream>
#include <iomanip>

namespace fnn {

// Network constructor 网络构造函数
// Attention: 
// - lossFunc and optimizer must not be nullptr (use fnn::createNetwork() for default values)
// - lossFunc 和 optimizer 必须非空（使用 fnn::createNetwork() 获取默认值）
Network::Network(const std::vector<int>& topology,
                 common::activation::ActivationFunction activationFunc,
                 common::activation::ActivationDerivative derivFunc,
                 std::shared_ptr<common::loss::ILossFunction> lossFunc,
                 std::shared_ptr<common::optimizer::IOptimizer> optimizer) {
    // Store loss function and optimizer 存储损失函数和优化器
    lossFunction = lossFunc;
    this->optimizer = optimizer;
    
    // Create network layers with specified activation function and derivative 创建网络层（使用指定的激活函数和导数）
    for (size_t i = 0; i < topology.size(); ++i) {
        layers.emplace_back(Layer(topology[i], activationFunc, derivFunc));
        
        // Add weight connections for non-input layers 为非输入层添加权重连接
        if (i > 0) {
            layers[i].initConnections(layers[i-1]);
        }
    }
}

// Forward propagation 前向传播
void Network::feedForward(const std::vector<double>& inputs) {
    // Set input layer neuron values 设置输入层神经元值
    for (size_t i = 0; i < layers[0].getNeurons().size(); ++i) {
        if (i < inputs.size()) {
            layers[0].getNeurons()[i].setValue(inputs[i]);
        }
    }
    
    // Forward propagate layer by layer 逐层前向传播
    for (size_t i = 1; i < layers.size(); ++i) {
        layers[i].feedForward(layers[i-1]);
    }
}

// Backward propagation 反向传播
void Network::backPropagate(const std::vector<double>& targetOutputs) {
    // Calculate output layer error terms 计算输出层误差项
    Layer& outputLayer = layers.back();
    const std::vector<double>& predicted = getOutputs();
    // Calculate derivative of loss function with respect to predicted values 计算损失函数对预测值的导数
    std::vector<double> dLoss_dPredicted = lossFunction->derivative(predicted, targetOutputs); 
    
    for (size_t i = 0; i < outputLayer.getNeurons().size(); ++i) {
        Neuron& neuron = outputLayer.getNeurons()[i];
        double errorTerm = dLoss_dPredicted[i] * neuron.getActivationDerivative();
        // Set error term 设置误差项
        neuron.setError(errorTerm);
    }
    
    // Calculate hidden layer error terms 计算隐藏层误差项
    calculateHiddenLayerErrors();
    }
    
    // Calculate hidden layer error terms (from back to front) 计算隐藏层误差项（从后往前）
void Network::calculateHiddenLayerErrors() {
    for (int i = layers.size() - 2; i > 0; --i) {
        Layer& currentLayer = layers[i];
        Layer& nextLayer = layers[i+1];
        
        for (size_t j = 0; j < currentLayer.getNeurons().size(); ++j) {
            Neuron& neuron = currentLayer.getNeurons()[j];
            double weightedErrorSum = 0.0;
            
            // Calculate sum of errors from next layer 计算来自下一层的误差总和
            for (const Neuron& nextNeuron : nextLayer.getNeurons()) {
                weightedErrorSum += nextNeuron.getWeights()[j] * nextNeuron.getError();
            }
            
            // Formula: errorTerm = Sum(weight * error) * activationDerivative
            // 公式：误差项 = 求和(权重 * 误差) * 激活函数导数
            double errorTerm = weightedErrorSum * neuron.getActivationDerivative();
            neuron.setError(errorTerm);
        }
    }
}

// Update weights(include weights and bias) 更新权重（包括权重和偏置）
void Network::updateWeights() {
    // Start new training step 开始新的训练步骤
    // Note:
    // - Some optimizers (e.g., Adam) need this to reset internal state per step
    // - 某些优化器（如Adam）需要此功能来重置每个步骤的内部状态
    // - For optimizers that don't need it, the default implementation is a no-op
    // - 对于不需要此功能的优化器，默认实现为空操作
    optimizer->startStep();
    
    // Update weights layer by layer starting from output layer 从输出层开始，更新每一层的权重
    for (size_t i = 1; i < layers.size(); ++i) {
        Layer& currentLayer = layers[i];
        Layer& previousLayer = layers[i-1];
        
        for (size_t j = 0; j < currentLayer.getNeurons().size(); ++j) {
            Neuron& neuron = currentLayer.getNeurons()[j];
            std::vector<double>& weights = neuron.getWeights();
            double error = neuron.getError();
            
            // Update connection weights with each neuron in previous layer 更新与前一层每个神经元的连接权重
            for (size_t k = 0; k < previousLayer.getNeurons().size(); ++k) {
                double gradient = error * previousLayer.getNeurons()[k].getOutput();
                optimizer->updateWeight(weights[k], gradient, i, j, k);
            }
            
            // Update bias weight 更新偏置权重
            double biasGradient = error;
            optimizer->updateBias(weights.back(), biasGradient, i, j);
        }
    }
}

// Get network outputs 获取网络输出
std::vector<double> Network::getOutputs() const {
    std::vector<double> outputs;
    const Layer& outputLayer = layers.back();
    
    for (const Neuron& neuron : outputLayer.getNeurons()) {
        outputs.push_back(neuron.getOutput());
    }
    
    return outputs;
}

// Get errors for chain backpropagation (returns first hidden layer errors)
// 获取用于链式反向传播的误差（返回第一层隐藏层的误差项）
// Note: Input layer is the output layer of the previous network
// 注意：输入层是前一个网络的输出层
std::vector<double> Network::getErrorsForChainPropagation() const {
    std::vector<double> chainErrors;
    
    // If network has only one layer (input layer only), return empty vector
    // 如果网络只有一层（只有输入层），返回空向量
    if (layers.size() <= 1) {
        return chainErrors;
    }
    
    // Get errors from the first hidden layer (layers[1])
    // 从第一层隐藏层（layers[1]）获取误差
    const Layer& firstHiddenLayer = layers[1];
    chainErrors.reserve(firstHiddenLayer.getNeurons().size());
    
    for (const Neuron& neuron : firstHiddenLayer.getNeurons()) {
        chainErrors.push_back(neuron.getError());
    }
    
    return chainErrors;
}

// Backward propagation from errors (for chain backpropagation) 从误差进行反向传播（用于链式反向传播）
void Network::backPropagateFromErrors(const std::vector<double>& chainErrors) {
    if (layers.empty()) {
        return;
    }
    
    // Set output layer error terms directly from the provided chain errors
    // 直接从提供的链式传播误差设置输出层误差项
    Layer& outputLayer = layers.back();
    
    if (chainErrors.size() != outputLayer.getNeurons().size()) {
        return;  // Size mismatch 大小不匹配
    }
    
    // Set output layer errors 设置输出层误差
    for (size_t i = 0; i < outputLayer.getNeurons().size(); ++i) {
        Neuron& neuron = outputLayer.getNeurons()[i];
        // Directly use the error terms (provided by next network for chain propagation)
        // 直接使用误差项（由下一个网络提供，用于链式传播）
        neuron.setError(chainErrors[i]);
    }
    
    // Calculate hidden layer error terms 计算隐藏层误差项
    calculateHiddenLayerErrors();
}

// Get network type identifier 获取网络类型标识符
std::string Network::getNetworkType() const {
    return "FNN";
}

// Save network parameters to output stream 保存网络参数到输出流
// Format 格式:
// 1. Network header 网络头
//    <network_type> 网络类型
//    <num_layers> 层数
//    <topology> 拓扑结构（每层神经元数量）
// 2. Layer list 层列表
//    (For each layer starting from layer 1 对于从第1层开始的每一层)
//    (For each neuron 对于每个神经元)
//    <num_weights> 权重数量
//    <weight1> <weight2> ... <bias>
//    (最后一位存储偏置，其余存储权重)
void Network::saveParameters(std::ostream& os) const {
    // Save network type 保存网络类型
    os << getNetworkType() << "\n";
    
    // Save number of layers 保存层数
    os << layers.size() << "\n";
    
    // Save topology (neuron counts for each layer) 保存拓扑结构（每层神经元数量）
    for (size_t i = 0; i < layers.size(); ++i) {
        if (i > 0) os << " ";
        os << layers[i].getNumNeurons();
    }
    os << "\n";
    
    // Save parameters for each layer (starting from layer 1, layer 0 has no weights)
    // 保存每一层的参数（从第1层开始，第0层没有权重）
    for (size_t layerIdx = 1; layerIdx < layers.size(); ++layerIdx) {
        const Layer& layer = layers[layerIdx];
        
        // Save parameters for each neuron 保存每个神经元的参数
        for (size_t neuronIdx = 0; neuronIdx < layer.getNumNeurons(); ++neuronIdx) {
            const Neuron& neuron = layer.getNeurons()[neuronIdx];
            const std::vector<double>& weights = neuron.getWeights();
            
            // Save number of weights (including bias) 保存权重数量（包括偏置）
            os << weights.size();
            
            // Save all weights and bias with high precision 保存所有权重和偏置，使用高精度流格式化输出
            // Save original stream format state (to avoid affecting subsequent output)
            // 保存原始流格式状态（避免影响后续输出）
            std::ios_base::fmtflags flags = os.flags();
            std::streamsize precision = os.precision();
            os << std::fixed << std::setprecision(15);
            for (double w : weights) {
                os << " " << w;
            }
            os << "\n";
            // Restore original stream format state 恢复原始流格式状态
            os.flags(flags);
            os.precision(precision);
        }
    }
}

// Load network parameters from input stream 从输入流加载网络参数
// Attention:
// - Network structure (topology) must be defined in model constructor before calling this
// - 必须预先在模型构造函数中定义网络结构（拓扑结构）后，才能调用此方法加载参数
bool Network::loadParameters(std::istream& is) {
    // Read network type 读取网络类型
    std::string networkType;
    if (!(is >> networkType)) {
        std::cerr << "Error [Network::loadParameters]: Cannot read network type from stream" << std::endl;
        return false;
    }
    
    // Verify network type matches 验证网络类型匹配
    if (networkType != getNetworkType()) {
        std::cerr << "Error [Network::loadParameters]: Network type mismatch. Expected: " << getNetworkType() 
                  << ", Found: " << networkType << std::endl;
        return false;
    }
    
    // Read number of layers 读取层数
    size_t numLayers;
    if (!(is >> numLayers) || numLayers != layers.size()) {
        std::cerr << "Error [Network::loadParameters]: Number of layers mismatch. Expected: " << layers.size() 
                  << ", Found: " << numLayers << std::endl;
        return false;  // Topology mismatch 拓扑结构不匹配
    }
    
    // Read and verify topology 读取并验证拓扑结构
    for (size_t i = 0; i < numLayers; ++i) {
        int neuronCount;
        if (!(is >> neuronCount)) {
            std::cerr << "Error [Network::loadParameters]: Cannot read neuron count for layer " << i << std::endl;
            return false;
        }
        
        // Verify topology matches 验证拓扑结构是否匹配
        if (layers[i].getNumNeurons() != static_cast<size_t>(neuronCount)) {
            std::cerr << "Error [Network::loadParameters]: Topology mismatch at layer " << i 
                      << ". Expected: " << layers[i].getNumNeurons() 
                      << ", Found: " << neuronCount << std::endl;
            return false;  // Topology mismatch 拓扑结构不匹配
        }
    }
    
    // Load parameters for each layer (starting from layer 1)
    // 加载每一层的参数（从第1层开始）
    for (size_t layerIdx = 1; layerIdx < layers.size(); ++layerIdx) {
        Layer& layer = layers[layerIdx];
        
        // Load parameters for each neuron 加载每个神经元的参数
        for (size_t neuronIdx = 0; neuronIdx < layer.getNumNeurons(); ++neuronIdx) {
            Neuron& neuron = layer.getNeurons()[neuronIdx];
            std::vector<double>& weights = neuron.getWeights();
            
            // Read number of weights 读取权重数量
            size_t numWeights;
            if (!(is >> numWeights)) {
                std::cerr << "Error [Network::loadParameters]: Cannot read weight count for layer " << layerIdx 
                          << ", neuron " << neuronIdx << std::endl;
                return false;
            }
            
            if (numWeights != weights.size()) {
                std::cerr << "Error [Network::loadParameters]: Weight count mismatch at layer " << layerIdx 
                          << ", neuron " << neuronIdx << ". Expected: " << weights.size() 
                          << ", Found: " << numWeights << std::endl;
                return false;  // Weight count mismatch 权重数量不匹配
            }
            
            // Read all weights and bias 读取所有权重和偏置
            for (size_t i = 0; i < numWeights; ++i) {
                if (!(is >> weights[i])) {
                    std::cerr << "Error [Network::loadParameters]: Cannot read weight " << i 
                              << " for layer " << layerIdx << ", neuron " << neuronIdx << std::endl;
                    return false;
                }
            }
        }
    }
    
    return true;
}

} // namespace fnn