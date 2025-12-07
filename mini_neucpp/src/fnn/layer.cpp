#include "fnn/layer.hpp"

namespace fnn {

Layer::Layer(int numNeurons, ActivationFunction actFunc, ActivationDerivative derivFunc) 
    : activationFunc_(actFunc), derivFunc_(derivFunc) {
    // Initialize neurons 初始化层的神经元
    neurons.reserve(numNeurons);
    for (int i = 0; i < numNeurons; ++i) {
        // Initialize the neuron with the template value(0) and activation function
        // 初始化神经元，临时值为0，并设置激活函数和导数函数
        neurons.emplace_back(0, actFunc, derivFunc);
    }
}

// Initialize connections with previous layer 初始化与前一层的连接
void Layer::initConnections(const Layer& previousLayer) {
    size_t numInputs = previousLayer.getNumNeurons();
    
    // Reinitialize each neuron with correct input count and preserve activation function
    // 重新初始化每个神经元，设置正确的输入数量，并保留激活函数和导数函数
    for (Neuron& neuron : neurons) {
        // Preserve the activation function and derivative when reinitializing 重新初始化时保留激活函数和导数
        Neuron newNeuron(numInputs, activationFunc_, derivFunc_);
        neuron = std::move(newNeuron);
    }
}

// Forward propagation 前向传播
void Layer::feedForward(const Layer& previousLayer) {
    // Get outputs from previous layer 获取前一层的输出
    std::vector<double> previousOutputs = previousLayer.getOutputs();
    
    // Forward propagate for each neuron in current layer 对当前层的每个神经元执行前向传播
    for (Neuron& neuron : neurons) {
        neuron.feedForward(previousOutputs);
    }
}

std::vector<double> Layer::getOutputs() const {
    std::vector<double> outputs;
    outputs.reserve(neurons.size());
    
    for (const auto& neuron : neurons) {
        outputs.push_back(neuron.getOutput());
    }
    
    return outputs;
}

} // namespace fnn