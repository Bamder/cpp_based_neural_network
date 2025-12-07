#include "include/iris_model.hpp"
#include "include/data_loader.hpp"
#include <iostream>
#include <iomanip>
#include <vector>
#include <fstream>

int main() {
    std::cout << "=== Iris Classification Model ===" << std::endl;
    std::cout << "=== 鸢尾花分类模型 ===" << std::endl << std::endl;
    
    // Load data 加载数据
    std::cout << "Loading data..." << std::endl;
    // Attempt to open file at the path from project root 尝试从项目根目录的路径打开文件
    std::string dataPath = "data/data.txt";  
    std::ifstream fileChecker(dataPath);
    if (fileChecker.good()) {
        fileChecker.close(); // File found successfully 成功找到文件
    } else {
        // Attempt to open file at the path from build/Debug directory 尝试从build/Debug目录的路径打开文件
        dataPath = "../../data/data.txt";
        fileChecker.open(dataPath);
        // Failed to open file 打开文件失败
        if (!fileChecker.good()) {
            std::cerr << "Error: Cannot find data file. Tried: data/data.txt and ../../data/data.txt" << std::endl;
            return 1;
        }
        // File found successfully 成功找到文件
        fileChecker.close();
    }
    // Load data from file 从文件加载数据
    auto [inputs, targets] = iris::DataLoader::loadData(dataPath);
    // Throw an error if failed to load data 如果加载数据失败，抛出错误
    if (inputs.empty() || targets.empty()) {
        std::cerr << "Error: Failed to load data" << std::endl;
        return 1;
    }

    std::cout << "已加载 " << inputs.size() << " 个样本 ==> 分割为训练集和测试集：" << std::endl;
    
    // Split data into training and testing sets 将数据分割为训练集和测试集
    auto [trainData, testData] = iris::DataLoader::splitData(inputs, targets, 0.8);
    auto [trainInputs, trainTargets] = trainData;
    auto [testInputs, testTargets] = testData;
    
    std::cout << "1. 训练样本数: " << trainInputs.size() << std::endl;
    std::cout << "2. 测试样本数: " << testInputs.size() << std::endl << std::endl;
    
    // Create model 创建模型
    iris::IrisModel model;
    std::cout << "模型创建成功: " << model.getName() << std::endl << std::endl;
    
    // Train model 训练模型
    std::cout << "训练模型..." << std::endl;
    const int epochs = 1000; // Number of training epochs 训练轮数
    const int printInterval = 100; // Print progress every N epochs 每N轮打印一次进度
    
    // Train model for N epochs 训练模型N轮
    for (int epoch = 1; epoch <= epochs; ++epoch) {
        // Train model on training set 在训练集上训练模型
        model.train(trainInputs, trainTargets);
        
        // Print progress 打印进度
        if (epoch % printInterval == 0 || epoch == 1) {
            std::cout << "Epoch " << epoch << "/" << epochs << std::endl;
        }
    }
    std::cout << "训练完成！" << std::endl << std::endl;
    

    // Test model 测试模型
    std::cout << "测试模型..." << std::endl;
    model.test(testInputs, testTargets);
    
    // Test on training set to see whether there is overfitting 在训练集上测试以查看是否过拟合
    std::cout << std::endl << "在训练集上测试..." << std::endl;
    model.test(trainInputs, trainTargets);
    
    return 0;
}

