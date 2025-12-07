#include "../include/data_loader.hpp"
#include <fstream>
#include <sstream>
#include <iostream>
#include <algorithm>
#include <random>
#include <numeric>

namespace iris {

// Load data from file 从文件加载数据
DataSet DataLoader::loadData(const std::string& filename) {
    std::vector<std::vector<double>> inputs; // input (feature) vector of samples 样本输入（特征）向量
    std::vector<std::vector<double>> targets; // label (one-hot encoding) vector of samples 样本标签（one-hot编码）向量
    
    // Open file 打开文件
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error: Cannot open file " << filename << std::endl;
        // Cannot open file, return empty dataset 文件打开失败，返回空数据集
        return {inputs, targets};
    }
    
    // Read file line by line 读取文件的每一行
    // Format of a line: feature1,feature2,feature3,feature4,label
    // 行格式：特征1,特征2,特征3,特征4,标签
    std::string line;
    while (std::getline(file, line)) {
        if (line.empty()) continue; // Skip empty lines 跳过空行
        
        std::stringstream ss(line); // String stream 字符串流
        std::string token; // Substring 子字符串
        std::vector<std::string> tokens; // Vector of strings 字符串向量
        
        // Split stringstream by comma 按逗号分割字符串流
        while (std::getline(ss, token, ',')) {
            tokens.push_back(token); // Add token to vector 添加子字符串到向量
        }

        // Skip invalid lines (number of tokens doesn't match) 跳过无效行（token数量不匹配）
        if (tokens.size() != 5) continue; 
        
        // Parse features (first 4 values) 解析特征（前4个值）
        std::vector<double> input(4);
        for (int i = 0; i < 4; ++i) {
            input[i] = std::stod(tokens[i]); // Convert string to double 将字符串转换为double
        }
        inputs.push_back(input); // Add a sample to inputs 添加一个样本到inputs
        
        // Get label (last value of tokens of a sample) 获取标签（tokens的最后一个值）
        std::string label = tokens[4];
        // label vector (3 classes, initial value is 0.0) 
        // 标签向量（3个类别，初始值为0.0）
        std::vector<double> target(3, 0.0);
        
        // Set taget vector as one-hot encoding 设置标签向量为one-hot编码
        if (label == "Iris-setosa") {
            target[0] = 1.0;
        } else if (label == "Iris-versicolor") {
            target[1] = 1.0;
        } else if (label == "Iris-virginica") {
            target[2] = 1.0;
        }
        
        targets.push_back(target);
    }
    
    file.close();
    return {inputs, targets};
}

// Split data into training and testing sets 将数据分割为训练集和测试集
std::pair<DataSet, DataSet> DataLoader::splitData(
    const std::vector<std::vector<double>>& inputs,
    const std::vector<std::vector<double>>& targets,
    double trainRatio
) {
    // Calculate total size of data 计算数据集总大小
    size_t totalSize = inputs.size();
    
    // Create index vector of samples创建样本索引向量
    std::vector<size_t> indices(totalSize); 
    // Filled from 0 to totalSize-1 按顺序填充从0到totalSize-1(队尾)
    std::iota(indices.begin(), indices.end(), 0); 
    
    // Randomly shuffle data before splitting to ensure balanced distribution
    // 在分割前随机打乱数据，确保训练集和测试集的分布均衡
    std::random_device rd;
    std::mt19937 gen(rd());
    // Shuffle indices 打乱索引
    std::shuffle(indices.begin(), indices.end(), gen);
    
    // Calculate training size 计算训练集大小
    size_t trainSize = static_cast<size_t>(totalSize * trainRatio);
    
    // Create training set 创建训练集
    std::vector<std::vector<double>> trainInputs;
    std::vector<std::vector<double>> trainTargets;
    trainInputs.reserve(trainSize);  
    trainTargets.reserve(trainSize);
    
    // Add samples to training set 添加样本到训练集
    for (size_t i = 0; i < trainSize; ++i) {
        trainInputs.push_back(inputs[indices[i]]);
        trainTargets.push_back(targets[indices[i]]);
    }
    
    // Create testing set 创建测试集
    std::vector<std::vector<double>> testInputs;
    std::vector<std::vector<double>> testTargets;
    testInputs.reserve(totalSize - trainSize);
    testTargets.reserve(totalSize - trainSize);
    
    // Add the rest of the samples to testing set 添加剩余的样本到测试集
    for (size_t i = trainSize; i < totalSize; ++i) {
        testInputs.push_back(inputs[indices[i]]);
        testTargets.push_back(targets[indices[i]]);
    }
    
    return {
        {trainInputs, trainTargets}, // Training set 训练集
        {testInputs, testTargets} // Testing set 测试集
    };
}

} // namespace iris

