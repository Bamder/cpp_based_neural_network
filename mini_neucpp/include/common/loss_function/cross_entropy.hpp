#ifndef CROSS_ENTROPY_HPP
#define CROSS_ENTROPY_HPP

#include "i_loss_function.hpp"

namespace common {
namespace loss {

// Cross entropy loss function implementation 交叉熵损失函数实现
class CrossEntropy : public ILossFunction {
public:
    double calculate(const std::vector<double>& predicted, const std::vector<double>& target) const override;
    
    std::vector<double> derivative(const std::vector<double>& predicted, const std::vector<double>& target) const override;
    
    std::string getName() const override { return "Cross Entropy"; }
};

} // namespace loss
} // namespace common    

#endif // CROSS_ENTROPY_HPP