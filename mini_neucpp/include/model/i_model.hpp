#ifndef I_MODEL_HPP
#define I_MODEL_HPP

#include <vector>
#include <memory>
#include <string>

namespace model {

// Model interface (pure virtual base class) 模型接口 (纯虚基类)
class IModel {
public:
    virtual ~IModel() = default;

    // Train the model 训练模型
    virtual void train(const std::vector<std::vector<double>>& inputs, const std::vector<std::vector<double>>& targets) = 0;

    // Predict the output of the model 预测模型输出
    virtual std::vector<double> predict(const std::vector<double>& input) = 0;

    // Predict the output of the model for multiple inputs 预测模型输出多个输入
    virtual std::vector<std::vector<double>> predictBatch(const std::vector<std::vector<double>>& inputs) = 0;

    // Test the model 测试模型
    virtual void test(const std::vector<std::vector<double>>& inputs, const std::vector<std::vector<double>>& targets) = 0;

    // Get the model name 获取模型名称
    virtual std::string getName() const = 0;
    
    // Save model to file 保存模型到文件
    virtual bool save(const std::string& filepath) const = 0;
    
    // Load model from file 从文件加载模型
    // Attention:
    // - Network structure (topology) must be defined in model constructor before calling this
    // - 必须预先在模型构造函数中定义网络结构（拓扑结构）后，才能调用此方法加载参数
    virtual bool load(const std::string& filepath) = 0;
};

} // namespace model

#endif // I_MODEL_HPP