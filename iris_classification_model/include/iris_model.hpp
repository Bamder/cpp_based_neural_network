#ifndef IRIS_MODEL_HPP
#define IRIS_MODEL_HPP

#include "../../mini_neucpp/include/model/sub_model_base.hpp"
#include "../../mini_neucpp/include/fnn/network.hpp"
#include "../../mini_neucpp/include/common/loss_function/cross_entropy.hpp"
#include "../../mini_neucpp/include/fnn/optimizer/adam.hpp"
#include "../../mini_neucpp/include/common/activation/activation.hpp"
#include <memory>

namespace iris {


class IrisModel : public model::SubModelBase {
private:
    common::activation::ActivationFunction activation1_ = common::activation::sigmoid;
    common::activation::ActivationDerivative deriv1_ = nullptr; // Use default derivative 使用默认导数

public:
    IrisModel() {
        auto lossFunc = std::make_shared<common::loss::CrossEntropy>();
        auto optimizer = std::make_shared<fnn::optimizer::Adam>(0.001);
        
        auto network = fnn::createNetwork(
            {4, 4, 4, 3},
            activation1_,
            deriv1_,  
            lossFunc,
            optimizer
        );
        addNetwork(network);
        // Structure of the network:
        // input layer: 4 neurons
        // the first hidden layer: 4 neurons
        // the second hidden layer: 4 neurons
        // output layer: 3 neurons

        // 网络结构：
        // 输入层：4神经元
        // 第一隐藏层：4神经元
        // 第二隐藏层：4神经元
        // 输出层：3神经元
    }
    
    // Get model name 获取模型名称
    std::string getName() const override {
        return "IrisClassificationModel";
    }
};

} // namespace iris

#endif // IRIS_MODEL_HPP

