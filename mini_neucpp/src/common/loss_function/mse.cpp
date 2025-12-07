#include "common/loss_function/mse.hpp"
#include <stdexcept>
#include <cmath>


namespace common {
namespace loss {
// Calculate mean squared error 计算均方误差
// Formula: (1/n) * sum((predicted[i] - target[i])^2) 
// 公式: (1/n) * sum((predicted[i] - target[i])^2)
double MSE::calculate(const std::vector<double>& predicted, const std::vector<double>& target) const {
    // Validate input 验证输入
    if (predicted.empty() || target.empty()) {
        throw std::invalid_argument("Input vectors cannot be empty");
    }
    
    if (predicted.size() != target.size()) {
        throw std::invalid_argument("Predicted and target vectors must have the same size");
    }
    
    double sum = 0.0;
    for (size_t i = 0; i < predicted.size(); ++i) {
        double diff = predicted[i] - target[i];
        sum += diff * diff;
    }
    
    return sum / predicted.size();
}

// Calculate derivative of loss function with respect to predicted values 计算损失函数对预测值的导数
// Formula: 2*(predicted[i] - target[i])/n 
// 公式: 2*(predicted[i] - target[i])/n
std::vector<double> MSE::derivative(const std::vector<double>& predicted, const std::vector<double>& target) const {
    // Validate input 验证输入
    if (predicted.empty() || target.empty()) {
        throw std::invalid_argument("Input vectors cannot be empty");
    }
    
    if (predicted.size() != target.size()) {
        throw std::invalid_argument("Predicted and target vectors must have the same size");
    }
    
    std::vector<double> derivatives(predicted.size());
    double factor = 2.0 / predicted.size();
    
    for (size_t i = 0; i < predicted.size(); ++i) {
        derivatives[i] = factor * (predicted[i] - target[i]);
    }
    
    return derivatives;
}

} // namespace loss
} // namespace common       