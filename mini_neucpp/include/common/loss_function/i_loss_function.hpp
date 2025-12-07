#ifndef LOSS_INTERFACE_HPP
#define LOSS_INTERFACE_HPP

#include <vector>
#include <string>

namespace common {
namespace loss {

// Loss function interface (pure virtual base class) 损失函数接口 (纯虚基类)
class ILossFunction {
public:
    virtual ~ILossFunction() = default;
    
    // Calculate loss value 计算损失值
    virtual double calculate(const std::vector<double>& predicted, const std::vector<double>& target) const = 0;
    
    // Calculate derivative of loss function with respect to predicted values 计算损失函数对预测值的导数
    virtual std::vector<double> derivative(const std::vector<double>& predicted, const std::vector<double>& target) const = 0;
    
    // Get loss function name 获取损失函数名称
    virtual std::string getName() const = 0;
};

} // namespace loss
} // namespace common    

#endif // LOSS_INTERFACE_HPP