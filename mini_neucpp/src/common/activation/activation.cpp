#include "common/activation/activation.hpp"
#include <cmath>
#include <unordered_map>

namespace common {
namespace activation {

// f(x) = 1 / (1 + exp(-x))
double sigmoid(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

// f(x) = max(0, x)
double relu(double x) {
    return (x > 0.0) ? x : 0.0;
}

// f(x) = tanh(x)
double tanhAct(double x) {
    return std::tanh(x);
}

// Activation function derivatives 激活函数导数

// f'(x) = f(x) * (1 - f(x)) = output * (1 - output)
double sigmoidDerivative(double output, double input) {
    (void)input; // Unused parameter, can be calculated from output only 未使用的参数，可以仅从输出值计算
    return output * (1.0 - output);
}

// f'(x) = 1 if x > 0, else 0
// 当 x > 0 时，f'(x) = 1；
// 当 x <= 0 时，f'(x) = 0
double reluDerivative(double output, double input) {
    (void)output; // Unused parameter, derivative depends on input 未使用的参数，导数取决于输入
    return (input > 0.0) ? 1.0 : 0.0;
}

// f'(x) = 1 - f(x)^2 = 1 - output^2
double tanhDerivative(double output, double input) {
    (void)input; // Unused parameter, can be calculated from output only 未使用的参数，可以仅从输出值计算
    return 1.0 - output * output;
}

// Get derivative function for a given activation function
// 获取给定激活函数对应的导数函数
ActivationDerivative getDerivative(ActivationFunction actFunc) {
    // Store activation function to derivative function mapping
    // 存储激活函数到导数函数的映射
    static std::unordered_map<ActivationFunction, ActivationDerivative> derivativeMap = {
        {sigmoid, sigmoidDerivative},
        {relu, reluDerivative},
        {tanhAct, tanhDerivative}
    };
    
    auto it = derivativeMap.find(actFunc);
    if (it != derivativeMap.end()) {
        return it->second;
    }
    
    // Return nullptr if not found
    // 未识别则返回 nullptr
    return nullptr;
}

} // namespace activation
} // namespace common

