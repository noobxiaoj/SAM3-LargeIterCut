# SAM3 Tree Cut

zh | [en](README_EN.md)

基于 SAM3 (Segment Anything Model 3) 的树木图像分割项目，专注于大规模高分辨率图像的树木实例分割。
## 项目简介
本项目利用 Meta 的 SAM3 模型实现高精度的树木分割，支持处理超大规模图像（测试使用 10000×10000 像素），通过分块处理和多重过滤策略获得高质量的分割结果。项目采用零样本学习方式，无需训练数据即可直接进行树木检测和分割，支持多次迭代处理利用历史结果作为先验知识持续优化精度，可广泛应用于林业资源调查、城市绿化统计、农业作物监测、生态评估分析等场景，为大规模遥感图像标注提供高效的自动化解决方案。
## 技术架构
### 核心模型
- **SAM3**：Meta 最新的分割一切模型，支持文本和视觉提示
- **Transformers**：使用 Hugging Face Transformers 框架（开发版）
## 项目结构
```
sam3_tree_cut/
├── sam3/                    # SAM3 模型文件（需要自己下载）
│   ├── model.safetensors    # 模型权重（3.4GB）
│   ├── sam3.pt              # 备用权重文件
│   └── ...
├── train_code/              # 训练和处理代码
│   └── train_code.py        # 主要处理脚本
├── data/                    # 数据集目录
└── results/                 # 结果输出目录
    ├── work1/               # 自动编号的工作目录
    ├── work2/
    └── ...
```
## 结果输出
每次运行会自动创建 `results/work@` 目录（@为自动递增编号），包含：
- **可视化结果**：叠加 mask 的标注图像
- **分割数据**：big_mask.npy（完整分割结果）
- **质量追踪**：bad_mask.json（失败的 mask 列表）
- **中间数据**：每个小图的 mask 和 scores
## 模型参考
本项目使用的 SAM3 模型由 Facebook Research 开发，详见 [SAM3 官方仓库](https://github.com/facebookresearch/sam3)
