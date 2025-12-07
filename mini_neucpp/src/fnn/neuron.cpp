#include "fnn/neuron.hpp"
#include "common/activation/activation.hpp"
#include <algorithm>
#include <cmath>
#include <random>

namespace fnn {

// Neuron class implementation Neuron类实现

Neuron::Neuron(int numInputs, ActivationFunction actFunc, ActivationDerivative derivFunc) 
    : bias(0.0), input(0.0), output(0.0), error(0.0), act(actFunc), deriv(derivFunc) {
    // random number generator for weight initialization 随机数生成器
    static std::random_device rd;
    static std::mt19937 gen(rd());
    static std::uniform_real_distribution<double> dis(-0.5, 0.5);
    
    // Initialize weights 初始化权重
    for (int i = 0; i < numInputs; ++i) {
        // Initialize weights with random values (-0.5 to 0.5) 使用随机值初始化权重 (-0.5 到 0.5)
        weights.push_back(dis(gen));
    }
    
    // Initialize bias 初始化偏置
    bias = dis(gen);
    
    // Store bias as last weight for convenience 将偏置作为最后一个权重存储，方便计算
    weights.push_back(bias);
}

// Forward propagation 前向传播
double Neuron::feedForward(const std::vector<double>& inputs) {
    double sum = 0.0;
    
    // Calculate weighted sum 计算加权和：
    // sum = inputs[0]*weights[0] + ... + inputs[n-1]*weights[n-1]
    size_t numWeights = weights.size() - 1;
    size_t numInputsToProcess = std::min(inputs.size(), numWeights);
    
    for (size_t i = 0; i < numInputsToProcess; ++i) {
        sum += inputs[i] * weights[i];
    }
    
    // Add bias 添加偏置
    // sum = sum + bias = sum + weight[n]
    sum += weights.back();
    
    // Store input value (before activation) 保存输入值（激活前）
    input = sum;
    
    // Apply activation function 应用激活函数
    output = act(sum);
    
    return output;
}

// Get activation function derivative 获取激活函数的导数
// Note: This method calls output and input automatically
// 注意：此方法自调用output和input成员变量
double Neuron::getActivationDerivative() const {
    // Use custom derivative function if provided
    // 如果提供了自定义导数函数，则使用它
    if (deriv != nullptr) {
        return deriv(output, input);
    }
    
    // Otherwise, lookup derivative function from mapping table
    // 未提供则从映射表查找导数函数
    common::activation::ActivationDerivative derivFuncFromMappingTable = 
        common::activation::getDerivative(act);
    
    if (derivFuncFromMappingTable == nullptr) {
        // Default to sigmoid derivative if activation function is not recognized
        // 如果激活函数未识别，默认使用 sigmoid 导数
        return common::activation::sigmoidDerivative(output, input);
    }
    
    // Call derivative function from mapping table
    // 调用映射表中的导数函数
    return derivFuncFromMappingTable(output, input);
}

} // namespace fnn