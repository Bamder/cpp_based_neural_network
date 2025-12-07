#ifndef MOMENTUM_HPP
#define MOMENTUM_HPP

#include "common/optimizer/optimizer_base.hpp"
#include <vector>
#include <unordered_map>

namespace fnn {
namespace optimizer {

// Momentum optimizer Momentum优化器
class Momentum : public common::optimizer::OptimizerBase {
public:
    explicit Momentum(double learningRate = 0.01, double momentum = 0.9) : 
        common::optimizer::OptimizerBase(learningRate), momentum_(momentum) {}
    
    ~Momentum() override = default;
    
    // Update weight 更新权重
    void updateWeight(double& weight, double gradient, int layerIndex, int neuronIndex, int weightIndex) override;
    
    // Update bias 更新偏置
    void updateBias(double& bias, double gradient, int layerIndex, int neuronIndex) override;
    
    // Reset optimizer state 重置优化器状态
    void reset() override;
    
    // Get momentum coefficient 获取动量系数
    double getMomentum() const { return momentum_; }
    
    // Set momentum coefficient 设置动量系数
    void setMomentum(double momentum) { momentum_ = momentum; }
    
private:
    double momentum_; // Momentum coefficient 动量系数
    
    // Momentum cache for weights 权重的动量缓存
    std::vector<std::vector<std::vector<double>>> weightMomentums_;
    
    // Momentum cache for bias 偏置的动量缓存
    std::vector<std::vector<double>> biasMomentums_;
    
    // Initialize momentum cache 初始化动量缓存
    void initMomentums(int layerIndex, int neuronIndex, int weightIndex);
};

} // namespace optimizer
} // namespace fnn

#endif // MOMENTUM_HPP