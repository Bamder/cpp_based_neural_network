#ifndef LAYER_HPP
#define LAYER_HPP

#include "neuron.hpp"
#include <vector>

namespace fnn {

class Layer {
private:
    std::vector<Neuron> neurons;
    ActivationFunction activationFunc_;  // Activation function for neurons 神经元的激活函数
    ActivationDerivative derivFunc_;     // Derivative function for neurons 神经元的导数函数

public:
    // Constructor 构造函数
    //=======================================
    // numNeurons: number of neurons 神经元数量
    // actFunc: activation function for neurons (default: sigmoid) 神经元的激活函数（默认：sigmoid）
    // derivFunc: derivative function for neurons (default: nullptr, for auto lookup) 
    // 神经元的导数函数（默认：nullptr，用于自动查找）
    //=======================================  
    Layer(int numNeurons, 
          ActivationFunction actFunc = common::activation::sigmoid,
          ActivationDerivative derivFunc = nullptr);
    
    // Initialize connections with previous layer 初始化与前一层的连接
    void initConnections(const Layer& previousLayer);
    
    // Forward propagation 前向传播
    void feedForward(const Layer& previousLayer);
    
    // Get layer outputs 获取层的输出
    std::vector<double> getOutputs() const;
    
    // Get neuron 获取神经元
    Neuron& getNeuron(int index) { return neurons[index]; }
    const Neuron& getNeuron(int index) const { return neurons[index]; }
    
    // Get all neurons 获取所有神经元
    std::vector<Neuron>& getNeurons() { return neurons; }
    const std::vector<Neuron>& getNeurons() const { return neurons; }
    
    // Get number of neurons 获取神经元数量 
    size_t getNumNeurons() const { return neurons.size(); }
};

} // namespace fnn

#endif // LAYER_HPP