#ifndef SUB_MODEL_BASE_HPP
#define SUB_MODEL_BASE_HPP

#include "i_model.hpp"
#include "common/network/i_network.hpp"
#include <vector>
#include <string>
#include <iostream>
#include <iomanip>
#include <fstream>
#include <sstream>

namespace model {
// Attention:
// - subclasses of SubModelBase are sequential models 
// - Complex logic (branching, jumping) should be implemented externally via model composition 
// - SubModelBase的子类是串联模型，其复杂逻辑（分支、跳转）应在外部通过模型组合实现
class SubModelBase : public IModel {
protected:
    // Network chain for sequential connection 网络序列，用于串联连接
    std::vector<common::network::INetwork*> networks_;

public:
    // Constructor 构造函数
    SubModelBase() = default;
    
    SubModelBase(const SubModelBase&) = delete;
    SubModelBase& operator=(const SubModelBase&) = delete;
    
    virtual ~SubModelBase() {
        // Automatically destroy all networks 自动销毁所有网络
        clearNetworks();
    }

    // Get network at index 获取指定索引的网络
    common::network::INetwork* getNetwork(size_t index) {
        if (index >= networks_.size()) {
            return nullptr;
        }
        return networks_[index];
    }
    
    const common::network::INetwork* getNetwork(size_t index) const {
        if (index >= networks_.size()) {
            return nullptr;
        }
        return networks_[index];
    }
    
    // Add network to sequence 添加网络到序列中
    void addNetwork(common::network::INetwork* network) {
        if (network != nullptr) {
            networks_.push_back(network);
        }
    }
    
    // Clear networks 清空网络序列
    void clearNetworks() {
        // Delete all network pointers 删除所有网络指针
        for (auto* network : networks_) {
            if (network != nullptr) {
                delete network;
            }
        }
        networks_.clear();
    }
    
    // Predict the output of the model 预测模型输出
    // Sequential chain propagation 串联传播
    std::vector<double> predict(const std::vector<double>& input) override {
        if (networks_.empty()) {
            return input;
        }
        
        std::vector<double> currentInput = input;
        
        // Sequentially propagate through each network in the chain 依次通过链中的每个网络传播
        for (auto* network : networks_) {
            if (network != nullptr) {
                network->feedForward(currentInput);
                currentInput = network->getOutputs();
            }
        }
        
        return currentInput;
    }
    
    // Predict the output of the model for multiple inputs 预测模型输出多个输入
    std::vector<std::vector<double>> predictBatch(const std::vector<std::vector<double>>& inputs) override {
        std::vector<std::vector<double>> results;
        results.reserve(inputs.size());
        
        for (const auto& input : inputs) {
            results.push_back(predict(input));
        }
        
        return results;
    }
    
    // Train the model 训练模型
    void train(const std::vector<std::vector<double>>& inputs,
               const std::vector<std::vector<double>>& targets) override {
        if (networks_.empty() || inputs.empty() || targets.empty()) {
            return;
        }
        
        if (inputs.size() != targets.size()) {
            return;  // Input and target sizes must match 输入和目标大小必须匹配
        }
        
        // Train on each sample 对每个样本进行训练
        for (size_t i = 0; i < inputs.size(); ++i) {
            // Forward propagation through all networks 
            // 所有网络的前向传播
            std::vector<double> currentInput = inputs[i];
            
            for (auto* network : networks_) {
                if (network != nullptr) {
                    network->feedForward(currentInput);
                    currentInput = network->getOutputs();
                }
            }
            
            // Backward propagation from last network to first: 
            // 从最后一个网络到第一个网络进行反向传播

            // Step 1: Last network uses Loss Function to calculate errors and complete backward propagation 
            // 第一步：最后一个网络使用Loss Function计算误差，并完成反向传播
            if (!networks_.empty() && networks_.back() != nullptr) {
                networks_.back()->backPropagate(targets[i]);
            }
            
            // Step 2: Propagate errors backwards through the chain 
            // 第二步：通过链向后传播误差
            // (Each network gets errors from the next network's first hidden layer for chain propagation)
            //  每个网络从下一个网络的第一层隐藏层获取误差，用于链式传播
            for (int j = static_cast<int>(networks_.size()) - 2; j >= 0; --j) {
                if (networks_[j] != nullptr && networks_[j + 1] != nullptr) {
                    // Get errors for chain propagation from the next network 从下一个网络获取用于链式传播的误差
                    std::vector<double> nextNetworkErrors = networks_[j + 1]->getErrorsForChainPropagation();
                    
                    if (!nextNetworkErrors.empty()) {
                        // Use these errors to backpropagate through current network 
                        // 使用误差对网络进行反向传播
                        networks_[j]->backPropagateFromErrors(nextNetworkErrors);
                    }
                }
            }
            
            // Step 3: Update weights for all networks 
            // 第三步：更新所有网络的权重
            for (auto* network : networks_) {
                if (network != nullptr) {
                    network->updateWeights();
                }
            }
        }
    }
    
    // Test the model 测试模型
    // Calculate and print average error 计算并打印平均误差
    // targets: ground truth labels/values 真实标签/真实值
    void test(const std::vector<std::vector<double>>& inputs,
              const std::vector<std::vector<double>>& targets) override {
        // Validate input parameters 验证输入参数
        if (networks_.empty() || inputs.empty() || targets.empty()) {
            std::cout << "Model test: No data to test" << std::endl;
            return;
        }
        
        // Check if the number of input samples matches the number of target samples
        // 检查输入样本数量是否与真实标签数量匹配
        if (inputs.size() != targets.size()) {
            std::cout << "Model test: Input and target sizes do not match" << std::endl;
            return;
        }
        
        double totalError = 0.0;
        size_t correctCount = 0;
        
        // Test on each sample 对每个样本进行测试
        for (size_t i = 0; i < inputs.size(); ++i) {
            // Predict output 预测输出
            std::vector<double> predicted = predict(inputs[i]);
            
            // Calculate error using the last network's loss function 使用最后一个网络的损失函数计算误差
            if (!networks_.empty() && networks_.back() != nullptr) {
                double error = networks_.back()->calculateError(targets[i]);
                totalError += error;
            }
            
            // For classification tasks, check if prediction matches target
            // 对于分类任务，检查预测是否匹配目标
            if (predicted.size() == targets[i].size()) {
                
                // Get the index of maximum value in predicted and target
                // 获取预测值和目标值中最大值的索引
                size_t predIndex = 0;
                size_t targetIndex = 0;
                for (size_t j = 1; j < predicted.size(); ++j) {
                    if (predicted[j] > predicted[predIndex]) {
                        predIndex = j;
                    }
                    if (targets[i][j] > targets[i][targetIndex]) {
                        targetIndex = j;
                    }
                }
                
                if (predIndex == targetIndex) {
                    // The prediction is correct if the indexes are the same.
                    // 如果预测值和目标值中最大值的索引相同，则预测正确
                    correctCount++;
                }
            }
        }
        
        // Print test results 打印测试结果
        double averageError = totalError / inputs.size();
        double accuracy = static_cast<double>(correctCount) / inputs.size() * 100.0;
        
        std::cout << "Model: " << getName() << std::endl;
        std::cout << "Test samples: " << inputs.size() << std::endl;
        std::cout << "Average error: " << std::fixed << std::setprecision(6) << averageError << std::endl;
        std::cout << "Accuracy: " << std::fixed << std::setprecision(2) << accuracy << "% (" 
                  << correctCount << "/" << inputs.size() << ")" << std::endl;
    }
    
    // Get the model name 获取模型名称
    // Subclasses should override
    // 子类应重写此方法
    std::string getName() const override {
        return "UnknownModel";
    }
    
    // Save model to file 保存模型到文件
    // Format格式:
    // 1. Model header 模型头   
    //    <version> 保存协议版本号
    //    <model_name> 模型名称
    //    <num_networks> 网络数量（非空网络数量）
    // 2. Network list 网络列表
    //    (For each non-null network 对于每个非空网络)
    //    <network_header> 网络头 
    //    (includes network type and etc. 包含网络类型和其它信息) 
    //    <layer_list> 层列表
    bool save(const std::string& filepath) const override {
        std::ofstream ofs(filepath);
        if (!ofs.is_open()) {
            std::cerr << "Error [SubModelBase::save]: Cannot open file for writing: " << filepath << std::endl;
            return false;
        }
        
        // Count non-null networks 统计非空网络数量
        size_t nonNullNetworkCount = 0;
        for (auto* network : networks_) {
            if (network != nullptr) {
                nonNullNetworkCount++;
            }
        }
        
        // Save version (to confirm the format) 
        // 保存版本号（以确认文件格式）
        ofs << "1.0\n";
        
        // Save model name 保存模型名称
        ofs << getName() << "\n";
        
        // Save number of non-null networks 保存非空网络数量
        ofs << nonNullNetworkCount << "\n";
        
        // Save each non-null network 保存每个非空网络
        for (auto* network : networks_) {
            if (network != nullptr) {
                // Save network parameters
                // 保存网络参数
                network->saveParameters(ofs);
                
                // Check if stream is still good 检查流状态是否正常
                if (!ofs.good()) {
                    std::cerr << "Error [SubModelBase::save]: Failed to write network parameters to file" << std::endl;
                    ofs.close();
                    return false;
                }
            }
        }
        
        ofs.close();
        return true;
    }
    
    // Load model from file 从文件加载模型
    // Attention:
    // - Network structure (topology) must be defined in model constructor before calling this
    // - 必须预先在模型构造函数中定义网络结构（拓扑结构）后，才能调用此方法加载参数
    bool load(const std::string& filepath) override {
        std::ifstream ifs(filepath);
        if (!ifs.is_open()) {
            std::cerr << "Error [SubModelBase::load]: Cannot open file for reading: " << filepath << std::endl;
            return false;
        }
        
        // Read version 读取版本号
        std::string version;
        if (!(ifs >> version)) {
            std::cerr << "Error [SubModelBase::load]: Cannot read version from file" << std::endl;
            return false;
        }
        
        // Read model name (for verification) 读取模型名称（用于验证）
        std::string modelName;
        if (!(ifs >> modelName)) {
            std::cerr << "Error [SubModelBase::load]: Cannot read model name from file" << std::endl;
            return false;
        }
        
        // Read number of networks 读取网络数量（文件中的非空网络数量）
        size_t numNetworksInFile;
        if (!(ifs >> numNetworksInFile)) {
            std::cerr << "Error [SubModelBase::load]: Cannot read number of networks from file" << std::endl;
            return false;
        }
        
        // Count non-null networks in model 统计模型中的非空网络数量
        size_t nonNullNetworkCount = 0;
        for (auto* network : networks_) {
            if (network != nullptr) {
                nonNullNetworkCount++;
            }
        }
        // Verify the number of non-null networks matches the number in the file
        // 验证非空网络数量是否与文件中的数量匹配
        if (numNetworksInFile != nonNullNetworkCount) {
            std::cerr << "Error [SubModelBase::load]: Number of non-null networks mismatch. Expected: " << nonNullNetworkCount 
                      << ", Found: " << numNetworksInFile << std::endl;
            return false;
        }
        
        // Load each network 加载每个网络
        for (size_t i = 0; i < networks_.size(); ++i) {
            // Skip null networks 跳过空网络
            if (networks_[i] == nullptr) {
                continue;
            }
            
            // Load network parameters
            // 加载网络参数
            if (!networks_[i]->loadParameters(ifs)) {
                std::cerr << "Error [SubModelBase::load]: Failed to load parameters for network " << i << std::endl;
                return false;
            }
        }
        
        ifs.close();
        return true;
    }
};

} // namespace model

#endif // SUB_MODEL_BASE_HPP

