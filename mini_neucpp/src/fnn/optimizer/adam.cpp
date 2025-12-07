#include "fnn/optimizer/adam.hpp"

namespace fnn {
namespace optimizer {
// Adam optimizer Adam优化器
// Algorithm: 
// Step 1: Initialize first moment vector m and second moment vector v 
// 第一步：初始化一阶矩向量m和二阶矩向量v
//
// Step 2: At each time step t, update m and v for each parameter 
// 第二步：在每个时间步t，对每个参数更新m和v：
//    m = beta1 * m + (1 - beta1) * gradient
//    v = beta2 * v + (1 - beta2) * gradient^2
//
// Step 3: Correct bias in first and second moment estimates 
// 第三步：对一阶和二阶矩估计进行偏差校正：
//    m_hat = m / (1 - beta1^t)
//    v_hat = v / (1 - beta2^t)
//
// Step 4: Update parameters using the corrected moment estimates 
// 第四步：使用校正后的一阶和二阶矩更新参数：
//    weight = weight - learningRate * m_hat / (sqrt(v_hat) + epsilon)
//
// Step 5: Repeat for all weights and biases 
// 第五步：对所有权重和偏置重复上述过程
//
// Symbols (符号说明):
// - m: First moment estimate (exponential moving average of gradients) 
//   一阶矩估计（梯度的指数移动平均）
// - v: Second moment estimate (exponential moving average of squared gradients) 
//   二阶矩估计（梯度平方的指数移动平均）
// - t: Time step (iteration count, starts from 1) 
//   时间步（迭代次数，从1开始）
// - beta1 (β₁): Exponential decay rate for first moment (default: 0.9) 
//   一阶矩的指数衰减率（默认：0.9）
//   Meaning: Keeps 90% of history, adds 10% of new gradient 
//   含义：保留90%历史信息，加入10%新梯度
// - beta2 (β₂): Exponential decay rate for second moment (default: 0.999) 
//   二阶矩的指数衰减率（默认：0.999）
//   Meaning: Keeps 99.9% of history, adds 0.1% of new squared gradient 
//   含义：保留99.9%历史信息，加入0.1%新梯度平方
// - m_hat (m̂): Bias-corrected first moment estimate 
//   偏差校正后的一阶矩估计
// - v_hat (v̂): Bias-corrected second moment estimate 
//   偏差校正后的二阶矩估计
// - gradient (g): Gradient of loss function with respect to weight/bias 
//   损失函数对权重/偏置的梯度
// - learningRate (α): Base learning rate (default: 0.001) 
//   基础学习率（默认：0.001）
// - epsilon (ε): Small constant to prevent division by zero (default: 1e-8) 
//   防止除零的小常数（默认：1e-8）

// Initialize Adam state 初始化Adam状态
void Adam::initAdamState(int layerIndex, int neuronIndex, int weightIndex) {
    // Ensure layer at layerIndex exists 确保layerIndex对应的层存在
    if (layerIndex >= weightM_.size()) {
        weightM_.resize(layerIndex + 1);
        weightV_.resize(layerIndex + 1);
        biasM_.resize(layerIndex + 1);
        biasV_.resize(layerIndex + 1);
    }
    
    // Ensure neuron at neuronIndex exists 确保neuronIndex对应的神经元存在
    if (neuronIndex >= weightM_[layerIndex].size()) {
        weightM_[layerIndex].resize(neuronIndex + 1);
        weightV_[layerIndex].resize(neuronIndex + 1);
        biasM_[layerIndex].resize(neuronIndex + 1);
        biasV_[layerIndex].resize(neuronIndex + 1);
    }
    
    // Ensure weight at weightIndex exists 确保weightIndex对应的权重存在
    if (weightIndex >= weightM_[layerIndex][neuronIndex].size()) {
        weightM_[layerIndex][neuronIndex].resize(weightIndex + 1, 0.0);
        weightV_[layerIndex][neuronIndex].resize(weightIndex + 1, 0.0);
    }
    
    // Initialize first and second moment estimates for bias if not yet initialized 初始化偏置的一阶矩和二阶矩（如果尚未初始化）
    if (biasM_[layerIndex][neuronIndex] == 0.0) {
        biasM_[layerIndex][neuronIndex] = 0.0;
        biasV_[layerIndex][neuronIndex] = 0.0;
    }
}

// Update weight 更新权重
void Adam::updateWeight(double& weight, double gradient, int layerIndex, int neuronIndex, int weightIndex) {
    // Initialize Adam state 初始化Adam状态
    initAdamState(layerIndex, neuronIndex, weightIndex);
    
    // Increment time step only once per training step 每个训练步骤只递增一次时间步
    // All parameters in the same step should use the same time step for bias correction
    // 同一训练步骤中的所有参数应使用相同的时间步进行偏差校正
    if (!stepStarted_) {
        timeStep_++;
        stepStarted_ = true;
    }
    
    // Calculate first moment estimate 计算一阶矩估计
    weightM_[layerIndex][neuronIndex][weightIndex] = 
        beta1_ * weightM_[layerIndex][neuronIndex][weightIndex] + 
        (1 - beta1_) * gradient;
    
    // Calculate second moment estimate 计算二阶矩估计
    weightV_[layerIndex][neuronIndex][weightIndex] = 
        beta2_ * weightV_[layerIndex][neuronIndex][weightIndex] + 
        (1 - beta2_) * gradient * gradient;
    
    // Calculate bias-corrected first moment estimate 计算偏差校正的一阶矩估计
    double mHat = weightM_[layerIndex][neuronIndex][weightIndex] / (1 - pow(beta1_, timeStep_));
    
    // Calculate bias-corrected second moment estimate 计算偏差校正的二阶矩估计
    double vHat = weightV_[layerIndex][neuronIndex][weightIndex] / (1 - pow(beta2_, timeStep_));
    
    // Update weight 更新权重
    weight -= learningRate_ * mHat / (sqrt(vHat) + epsilon_);
}

// Update bias 更新偏置
void Adam::updateBias(double& bias, double gradient, int layerIndex, int neuronIndex) {
    // Initialize Adam state 初始化Adam状态
    initAdamState(layerIndex, neuronIndex, 0); // Weight index 0 only used to initialize layer and neuron 权重索引0仅用于初始化层和神经元
    
    // Increment time step only once per training step 每个训练步骤只递增一次时间步
    // All parameters in the same step should use the same time step for bias correction
    // 同一训练步骤中的所有参数应使用相同的时间步进行偏差校正
    if (!stepStarted_) {
        timeStep_++;
        stepStarted_ = true;
    }
    
    // Calculate first moment estimate 计算一阶矩估计
    biasM_[layerIndex][neuronIndex] = 
        beta1_ * biasM_[layerIndex][neuronIndex] + 
        (1 - beta1_) * gradient;
    
    // Calculate second moment estimate 计算二阶矩估计
    biasV_[layerIndex][neuronIndex] = 
        beta2_ * biasV_[layerIndex][neuronIndex] + 
        (1 - beta2_) * gradient * gradient;
    
    // Calculate bias-corrected first moment estimate 计算偏差校正的一阶矩估计
    double mHat = biasM_[layerIndex][neuronIndex] / (1 - pow(beta1_, timeStep_));
    
    // Calculate bias-corrected second moment estimate 计算偏差校正的二阶矩估计
    double vHat = biasV_[layerIndex][neuronIndex] / (1 - pow(beta2_, timeStep_));
    
    // Update bias 更新偏置
    bias -= learningRate_ * mHat / (sqrt(vHat) + epsilon_);
}

// Start a new training step (reset step flag) 开始新的训练步骤（重置步骤标志）
void Adam::startStep() {
    stepStarted_ = false; 
}

// Reset optimizer state 重置优化器状态
void Adam::reset() {
    // Clear all state variables 清空所有状态变量
    weightM_.clear();
    weightV_.clear();
    biasM_.clear();
    biasV_.clear();
    
    // Reset time step and step flag 重置时间步长和步骤标志
    timeStep_ = 0;
    stepStarted_ = false;
}

} // namespace optimizer
} // namespace fnn