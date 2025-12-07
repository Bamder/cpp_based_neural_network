#ifndef NEURON_HPP
#define NEURON_HPP

#include "common/activation/activation.hpp"
#include <vector>

namespace fnn {

// Use activation function type from common namespace 使用common命名空间的激活函数类型
using ActivationFunction = common::activation::ActivationFunction;
using ActivationDerivative = common::activation::ActivationDerivative;

class Neuron {
private:
    std::vector<double> weights;  // Weights 权重
    double bias;                  // Bias 偏置
    double input;                 // Input value (before activation) 输入值（激活前）
    double output;                // Output value (after activation) 输出值（激活后）
    double error;                 // Error term 误差项
    ActivationFunction act;
    ActivationDerivative deriv;   // Custom derivative function (nullptr = use mapping table) 自定义导数函数（nullptr = 使用映射表）

public:
    // Constructor 构造函数
    //====================
    // numInputs: number of inputs (from previous layer) 输入数量（来自前一层）
    // actFunc: activation function 激活函数
    // derivFunc: custom derivative function 自定义导数函数
    // (Auto lookup from mapping table if nullptr 如果为 nullptr则自动从映射表查找) 
    //==================== 
    Neuron(int numInputs, 
           ActivationFunction actFunc = common::activation::sigmoid,
           ActivationDerivative derivFunc = nullptr);
    
    // Forward propagation 前向传播
    double feedForward(const std::vector<double>& inputs);
    
    // Get activation function derivative 获取激活函数的导数
    double getActivationDerivative() const;
    
    // Set activation function 设置激活函数
    // It will auto lookup from mapping table if derivFunc is nullptr
    // 如果 derivFunc 为 nullptr，则自动从映射表查找
    void setActivationFunction(ActivationFunction actFunc, ActivationDerivative derivFunc = nullptr) {
        act = actFunc;
        deriv = derivFunc;
    }
    
    // Set value (for input neurons) 设置值（用于输入神经元）
    void setValue(double value) { output = value; }
    
    // Set error term 设置误差项
    void setError(double e) { error = e; }
    
    // Getters 获取属性值
    std::vector<double>& getWeights() { return weights; }
    const std::vector<double>& getWeights() const { return weights; }
    double getOutput() const { return output; }
    double getError() const { return error; }
    double& getBias() { return bias; }
    const double& getBias() const { return bias; }
};

} // namespace fnn

#endif // NEURON_HPP