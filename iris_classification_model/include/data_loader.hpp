#ifndef DATA_LOADER_HPP
#define DATA_LOADER_HPP

#include <vector>
#include <string>

namespace iris {
// DataSet = (inputs, targets) 数据集 = (输入, 目标)
// Structure 数据结构:
//   inputs: 外层vector存储多个样本，内层vector存储单个样本的4个特征值
//           inputs[0] = [5.1, 3.5, 1.4, 0.2]  // 样本1的4个特征
//           inputs[1] = [4.9, 3.0, 1.4, 0.2]  // 样本2的4个特征
//           ...
//   targets: 外层vector存储多个标签，内层vector存储单个样本的one-hot编码
//            targets[0] = [1.0, 0.0, 0.0]  // 样本1的标签
//            targets[1] = [0.0, 1.0, 0.0]  // 样本2的标签
//            ...
using DataSet = std::pair<std::vector<std::vector<double>>, std::vector<std::vector<double>>>;

// Data loader for Iris dataset 鸢尾花数据集加载器
class DataLoader {
public:
    // Load data from file 从文件加载数据
    // Returns: pair of (inputs, targets)
    // 返回：输入和目标的对
    static DataSet loadData(const std::string& filename);
    
    // Split data into training and testing sets 将数据分割为训练集和测试集
    // Returns: pair of (trainSet, testSet)
    // 返回：(训练集, 测试集) 
    // trainRatio: ratio of training data (default 0.8 = 80%) 训练数据比例（默认0.8 = 80%）
    static std::pair<DataSet, DataSet> splitData(
        const std::vector<std::vector<double>>& inputs,
        const std::vector<std::vector<double>>& targets,
        double trainRatio = 0.8
    );
};

} // namespace iris

#endif // DATA_LOADER_HPP

