#ifndef MSE_HPP
#define MSE_HPP

#include "i_loss_function.hpp"

namespace common {
namespace loss {

// MSE loss function implementation MSE损失函数实现
class MSE : public ILossFunction {
public:
    double calculate(const std::vector<double>& predicted, const std::vector<double>& target) const override;

    std::vector<double> derivative(const std::vector<double>& predicted, const std::vector<double>& target) const override;
   
    std::string getName() const override { return "Mean Squared Error"; }
};

} // namespace loss
} // namespace common    

#endif // MSE_HPP