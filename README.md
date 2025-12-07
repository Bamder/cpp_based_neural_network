# mini_neucpp

以学习与研究为目的的轻量级 C++ 神经网络框架。

## 目录

- [模型创建](#模型创建)
- [基本操作](#基本操作)
- [复杂模型](#复杂模型)
- [工厂模式](#工厂模式)
- [训练与使用](#训练与使用)
- [自定义评估](#自定义评估)

---

## 模型创建

### 标准流程

```cpp
#include "mini_neucpp/include/model/sub_model_base.hpp"
#include "mini_neucpp/include/fnn/network.hpp"

class MyModel : public model::SubModelBase {
private:
    // 方式1：使用标准激活函数（推荐）
    common::activation::ActivationFunction activation1_ = common::activation::sigmoid;
    // 注意：derivFunc 参数可以缺省（默认 nullptr），系统会自动从映射表查找
    
    // 方式2：自定义激活函数和导数
    static double customActivation(double x) {
        return x > 0 ? x : 0.1 * x;  // Leaky ReLU 示例
    }
    static double customDerivative(double output, double input) {
        (void)output;  // 未使用
        return input > 0.0 ? 1.0 : 0.1;
    }
    common::activation::ActivationFunction customAct_ = customActivation;
    common::activation::ActivationDerivative customDeriv_ = customDerivative;

public:
    MyModel() {
        // 1. 创建损失函数和优化器
        auto lossFunc = std::make_shared<common::loss::CrossEntropy>();
        auto optimizer = std::make_shared<fnn::optimizer::Adam>(0.001);
        
        // 2. 使用工厂函数创建网络
        // 方式1：使用标准激活函数（导数参数可缺省（输入nullptr），即自动查找）
        auto networkA = fnn::createNetwork(
            {4, 8, 8, 3},     // 参数1：拓扑结构（必需）
            activation1_,     // 参数2：激活函数
            nullptr,          // 参数3：导数函数（nullptr 表示自动查找）
            lossFunc,         // 参数4：损失函数
            optimizer         // 参数5：优化器
        );
        
        // 方式2：使用自定义激活函数（必须提供导数）
        auto networkB = fnn::createNetwork(
            {4, 6, 8, 3},
            customAct_,   // 自定义激活函数
            customDeriv_, // 必须提供自定义导数
            lossFunc,
            optimizer
        );
        
        // 3. 添加网络到模型
        addNetwork(networkA);
        addNetwork(networkB);
    }
    
    std::string getName() const override {
        return "MyModel";
    }
};
```

**激活函数设置说明：**
- **标准激活函数**：传入 `nullptr` 作为导数函数，系统会自动从映射表查找（如 `sigmoid`、`relu`、`tanhAct`）
- **自定义激活函数**：必须同时提供激活函数和导数函数，系统不会自动查找
- **导数函数签名**：`double deriv(double output, double input)`，其中 `output` 是激活后的值，`input` 是激活前的值

**要点：**
- 必须在构造函数中定义网络结构
- 推荐使用 `fnn::createNetwork()` 工厂函数
- 必须调用 `addNetwork()` 和实现 `getName()`

---

## 基本操作

`SubModelBase` 提供三个核心方法：

### `predict()` - 预测
```cpp
std::vector<double> output = model.predict(input);
```

### `train()` - 训练
```cpp
for (int epoch = 0; epoch < 1000; ++epoch) {
    model.train(inputs, targets);
}
```

### `test()` - 测试
```cpp
model.test(testInputs, testTargets);  // 自动计算平均误差和准确率
```

---

## 复杂模型

### 设计理念：Multiple SubModels = A Complex Model

`SubModelBase` 是串联模型，仅处理顺序连接。复杂逻辑（分支、跳转）通过**模型组合**实现。

### 实现方式

```cpp
class ComplexModel {
private:
    SubModelA modelA;
    SubModelB modelB;
    SubModelC modelC;
    
public:
    std::vector<double> predict(const std::vector<double>& input) {
        auto outputA = modelA.predict(input);
        auto outputB = modelB.predict(input);
        return modelC.predict(merge(outputA, outputB));
    }
};
```

**应用场景：** 多任务学习、注意力机制、残差连接、条件分支

---

## 工厂模式

**所有网络类型必须使用工厂函数模式创建**，这是框架标准。

### 使用示例

```cpp
// 使用默认值
auto network = fnn::createNetwork({4, 16, 8, 3});

// 指定参数
auto network = fnn::createNetwork(
    {4, 16, 8, 3},
    common::activation::relu,
    nullptr,  // 导数函数（nullptr 自动查找）
    lossFunc,
    optimizer
);
```

### 新网络类型规范

添加新网络类型（CNN、RNN 等）时需遵循：

1. 在对应命名空间创建 `createNetwork()` 工厂函数
2. 工厂函数处理默认值（lossFunc、optimizer 等）
3. 构造函数不接受 `nullptr`，保持简洁
4. 注释等明确说明使用工厂函数而非直接构造

**优势：** 一致性、安全性、可维护性、易用性

---

## 训练与使用

### 训练流程

```cpp
MyModel model;

// 训练
for (int epoch = 0; epoch < 1000; ++epoch) {
    model.train(trainInputs, trainTargets);
}

// 保存
model.save("model.txt");

// 预测
auto prediction = model.predict(input);

// 测试
model.test(testInputs, testTargets);
```

### 加载模型

```cpp
// 必须先创建模型（在构造函数中定义网络拓扑结构）
MyModel model;  // 构造函数中已定义网络结构，如 FNN {4, 16, 8, 3}
if (model.load("model.txt")) {
    auto output = model.predict(input);
}
```

**注意：** 
- **定义网络结构**：指在模型构造函数中调用 `fnn::createNetwork()` 并指定拓扑结构（如 `{4, 16, 8, 3}`）
- 加载时只恢复参数（权重和偏置），不会改变网络结构
- 如果文件中的网络结构与模型定义不匹配，加载会失败

---

## 自定义评估

基类 `test()` 提供基本功能（平均误差、准确率）。复杂评估需求建议重写：

```cpp
void test(const std::vector<std::vector<double>>& inputs,
          const std::vector<std::vector<double>>& targets) override {
    // 实现自定义评估逻辑
    // 如：混淆矩阵、F1-score、Precision/Recall、每类别准确率等
}
```

---

## 示例项目

完整示例参考 `iris_classification_model` 项目。

---

## 作者

Bamder L.
Github: https://github.com/Bamder

---

（本文档由 Bamder L. 提供框架与核心内容，GAI基于项目代码库自动生成技术细节与示例代码）