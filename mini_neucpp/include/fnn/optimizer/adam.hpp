#ifndef ADAM_HPP
#define ADAM_HPP

#include "common/optimizer/optimizer_base.hpp"
#include <vector>

namespace fnn {
namespace optimizer {

// Adam optimizer Adam优化器
class Adam : public common::optimizer::OptimizerBase {
public:
    explicit Adam(double learningRate = 0.001, double beta1 = 0.9, double beta2 = 0.999, double epsilon = 1e-8) : 
        common::optimizer::OptimizerBase(learningRate), beta1_(beta1), beta2_(beta2), epsilon_(epsilon), timeStep_(0), stepStarted_(false) {}
    
    ~Adam() override = default;
    
    // Update weight 更新权重
    void updateWeight(double& weight, double gradient, int layerIndex, int neuronIndex, int weightIndex) override;
    
    // Update bias 更新偏置
    void updateBias(double& bias, double gradient, int layerIndex, int neuronIndex) override;
    
    // Reset optimizer state 重置优化器状态
    void reset() override;
    
    // Start a new training step (reset step flag) 开始新的训练步骤（重置步骤标志）
    void startStep() override;
    
    // Get beta1 parameter 获取beta1参数
    double getBeta1() const { return beta1_; }
    
    // Set beta1 parameter 设置beta1参数
    void setBeta1(double beta1) { beta1_ = beta1; }
    
    // Get beta2 parameter 获取beta2参数
    double getBeta2() const { return beta2_; }
    
    // Set beta2 parameter 设置beta2参数
    void setBeta2(double beta2) { beta2_ = beta2; }
    
    // Get epsilon parameter 获取epsilon参数
    double getEpsilon() const { return epsilon_; }
    
    // Set epsilon parameter 设置epsilon参数
    void setEpsilon(double epsilon) { epsilon_ = epsilon; }
    
private:
    double beta1_; // Exponential decay rate for first moment estimate 一阶矩估计的指数衰减率
    double beta2_; // Exponential decay rate for second moment estimate 二阶矩估计的指数衰减率
    double epsilon_; // Small constant to prevent division by zero 防止除零的小常数
    int timeStep_; // Time step 时间步长
    bool stepStarted_; // Flag to track if time step has been incremented in current step 标志：当前步骤中时间步是否已递增
    
    // First moment estimate for weights 权重的一阶矩估计
    std::vector<std::vector<std::vector<double>>> weightM_;
    
    // Second moment estimate for weights 权重的二阶矩估计
    std::vector<std::vector<std::vector<double>>> weightV_;
    
    // First moment estimate for bias 偏置的一阶矩估计
    std::vector<std::vector<double>> biasM_;
    
    // Second moment estimate for bias 偏置的二阶矩估计
    std::vector<std::vector<double>> biasV_;
    
    // Initialize Adam state 初始化Adam状态
    void initAdamState(int layerIndex, int neuronIndex, int weightIndex);
};

} // namespace optimizer
} // namespace fnn

#endif // ADAM_HPP