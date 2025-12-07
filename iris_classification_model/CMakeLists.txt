cmake_minimum_required(VERSION 3.10)

# 设置项目名称
project(IrisClassification VERSION 1.0)

# 设置C++标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)

# 添加头文件目录
include_directories(include)
include_directories(../mini_neucpp/include)

# 添加源文件
set(SOURCES
    main.cpp
    src/data_loader.cpp
    # mini_neucpp 源文件
    ../mini_neucpp/src/common/activation/activation.cpp
    ../mini_neucpp/src/common/network/network_base.cpp
    ../mini_neucpp/src/fnn/network.cpp
    ../mini_neucpp/src/fnn/layer.cpp
    ../mini_neucpp/src/fnn/neuron.cpp
    ../mini_neucpp/src/common/loss_function/mse.cpp
    ../mini_neucpp/src/common/loss_function/cross_entropy.cpp
    ../mini_neucpp/src/common/optimizer/sgd.cpp
    ../mini_neucpp/src/fnn/optimizer/momentum.cpp
    ../mini_neucpp/src/fnn/optimizer/adam.cpp
)

# 创建可执行文件
add_executable(iris_classification ${SOURCES})

# 设置输出目录
set_target_properties(iris_classification PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)

