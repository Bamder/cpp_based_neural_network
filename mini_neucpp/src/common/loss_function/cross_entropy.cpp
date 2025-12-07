#include "common/loss_function/cross_entropy.hpp"
#include <stdexcept>
#include <cmath>

namespace common {
namespace loss {
// Calculate cross entropy loss 计算交叉熵损失
// Formula: -sum(target[i] * log(predicted[i])) 公式: -求和(目标值[i] * log(预测值[i]))
// Note: use epsilon to ensure numerical stability, avoid log(0) and log(1) 注意：使用epsilon来确保数值稳定性，避免log(0)和log(1)
double CrossEntropy::calculate(const std::vector<double>& predicted, const std::vector<double>& target) const {
    // Validate input 验证输入
    if (predicted.empty() || target.empty()) {
        throw std::invalid_argument("Input vectors cannot be empty");
    }
    
    if (predicted.size() != target.size()) {
        throw std::invalid_argument("Predicted and target vectors must have the same size");
    }
    
    const double epsilon = 1e-15; // Small constant for numerical stability 用于数值稳定性的小常数
    double loss = 0.0;
    
    for (size_t i = 0; i < predicted.size(); ++i) {
        // Ensure predicted[i] is in [epsilon, 1-epsilon] range 确保predicted[i]在[epsilon, 1-epsilon]范围内
        double p = std::max(epsilon, std::min(1.0 - epsilon, predicted[i]));
        
        if (target[i] == 1.0) {
            loss -= std::log(p);
        } else if (target[i] == 0.0) {
            loss -= std::log(1.0 - p);
        } else {
            // Handle non-binary classification cases 处理非二元分类情况
            loss -= target[i] * std::log(p);
        }
    }
    
    return loss / predicted.size(); // Take average 取平均值
}

// Calculate derivative of cross entropy loss with respect to predicted values 计算交叉熵损失对预测值的导数
// Formula: (predicted[i] - target[i]) / (predicted[i] * (1 - predicted[i])) 
// 公式: (预测值[i] - 目标值[i]) / (预测值[i] * (1 - 预测值[i]))
// Note: for binary classification, simplified to (predicted[i] - target[i]) 
// 注意：对于二元分类，简化为 (预测值[i] - 目标值[i])
std::vector<double> CrossEntropy::derivative(const std::vector<double>& predicted, const std::vector<double>& target) const {
    // Validate input 验证输入
    if (predicted.empty() || target.empty()) {
        throw std::invalid_argument("Input vectors cannot be empty");
    }
    
    if (predicted.size() != target.size()) {
        throw std::invalid_argument("Predicted and target vectors must have the same size");
    }
    
    const double epsilon = 1e-15; // Small constant for numerical stability 用于数值稳定性的小常数
    std::vector<double> derivatives(predicted.size());
    
    for (size_t i = 0; i < predicted.size(); ++i) {
        // Ensure predicted[i] is in [epsilon, 1-epsilon] range 确保predicted[i]在[epsilon, 1-epsilon]范围内
        double p = std::max(epsilon, std::min(1.0 - epsilon, predicted[i]));
        
        // For binary classification, derivative simplified to (predicted - target) 
        // For multi-class classification, need to use softmax activation function 
        // 对于二元分类，导数简化为 (预测值 - 目标值)
        // 对于多类别分类，需要使用softmax激活函数
        derivatives[i] = (p - target[i]) / predicted.size();
    }
    
    return derivatives;
}

} // namespace loss
} // namespace common    