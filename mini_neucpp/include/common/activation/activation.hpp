#ifndef ACTIVATION_HPP
#define ACTIVATION_HPP

namespace common {
namespace activation {

// Type definition for activation function pointer 激活函数指针的类型定义
using ActivationFunction = double (*)(double);

// Type definition for activation derivative function pointer 激活函数导数指针的类型定义
// Parameters: (output, input) where output = activation(input)
// 参数：(激活值, 原始值)
// 1.output = f(x)
// 2.input = x
using ActivationDerivative = double (*)(double output, double input);

// Pre-defined common activation functions 预定义的常用激活函数

// f(x) = 1 / (1 + exp(-x))
double sigmoid(double x);

// f(x) = max(0, x)
double relu(double x);

// f(x) = tanh(x)
double tanhAct(double x);

// Activation function derivatives 激活函数导数

// f'(x) = f(x) * (1 - f(x))
double sigmoidDerivative(double output, double input);

// f'(x) = 1 if x > 0 else 0
double reluDerivative(double output, double input);

// f'(x) = 1 - f(x)^2
double tanhDerivative(double output, double input);

// Get derivative function for a given activation function
// 获取给定激活函数对应的导数函数
ActivationDerivative getDerivative(ActivationFunction actFunc);

} // namespace activation
} // namespace common

#endif // ACTIVATION_HPP

