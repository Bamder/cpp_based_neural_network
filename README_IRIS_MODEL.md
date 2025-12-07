# 鸢尾花分类模型 (Iris Classification Model)

基于 `mini_neucpp` 神经网络框架实现的鸢尾花分类示例项目。

## 环境要求

- **C++ 编译器**：支持 C++17 标准
  - Windows: Visual Studio 2017 或更高版本（推荐 Visual Studio 2019/2022）
  - Linux: GCC 7+ 或 Clang 5+
  - macOS: Xcode 10+ 或 Clang 5+

- **CMake**：3.10 或更高版本
  - 下载地址：https://cmake.org/download/

- **依赖项**：`mini_neucpp` **从神经元开始手动实现**的神经网络框架（位于项目根目录的 `mini_neucpp` 文件夹）

## 编译

### Windows

**方式1：运行脚本**
```cmd
cd iris_classification_model
script\compile.bat
```

**方式2：手动输入**
```cmd
cd iris_classification_model
mkdir build
cd build
cmake ..
cmake --build . --config Debug
```

### Linux/macOS

```bash
cd iris_classification_model
mkdir -p build && cd build
cmake ..
make
```

## 运行

### Windows

**方式1：运行脚本**
```cmd
cd iris_classification_model
script\run.bat
```

**方式2：手动运行**
```cmd
cd iris_classification_model
build\Debug\iris_classification.exe
```

### Linux/macOS

```bash
cd iris_classification_model
./build/iris_classification
```

## 数据文件

数据文件位于 `iris_classification_model/data/data.txt`，程序会自动查找该文件。

## 项目结构

```
iris_classification_model/
├── CMakeLists.txt          # CMake 配置文件
├── main.cpp                # 主程序入口
├── data/
│   └── data.txt           # 鸢尾花数据集
├── include/
│   ├── iris_model.hpp     # 模型定义
│   └── data_loader.hpp    # 数据加载器
├── src/
│   └── data_loader.cpp    # 数据加载器实现
└── script/
    ├── compile.bat        # Windows 编译脚本
    └── run.bat            # Windows 运行脚本
```

## 注意事项

- 确保 `mini_neucpp` 框架位于项目根目录
- 数据文件路径：程序会尝试从项目根目录或 `build/Debug` 目录查找数据文件
- 编译输出：可执行文件位于 `build/Debug/` 或 `build/` 目录

---

## 作者

Bamder L.
Github: https://github.com/Bamder

---

（本文档由 Bamder L. 提供框架与核心内容，GAI基于项目结构自动生成技术细节与示例代码）