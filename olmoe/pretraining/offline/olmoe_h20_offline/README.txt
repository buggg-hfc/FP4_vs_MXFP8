OLMoE SFT · wgbias 离线依赖 · Linux CPython 3.10

将压缩包传到训练机上的可写目录，执行

  tar -xzf OLMoE_H20_wgbias_offline_py310.tar.gz
  bash olmoe_h20_offline/install.sh

安装默认使用 当前激活环境中的 python，可通过 PYTHON_BIN 显式指定。
如果环境确实在其他位置，先设置 PYTHON_BIN 为对应解释器的绝对路径。

安装会首先检查 SHA256SUMS，从本目录的 wheels/ 安装 DeepSpeed 0.17.6、
Accelerate 1.7.0（与 wgrad-bias-toolkit 0.4.0 的声明一致） 以及缺少的依赖。已有 torch、transformers、numpy、datasets、
openpyxl、safetensors、tokenizers、huggingface-hub 的版本会写入 pip 约束。
各依赖的来源和 SHA256 见 sources.json。包内带 x86_64 与 aarch64 的 Linux
兼容 wheels。DeepSpeed 依照 DS_BUILD_OPS=0 构建，保留 JIT 算子源文件。
单卡选择 CPU 卸载时，需要训练机已有能编译或已缓存的 DeepSpeedCPUAdam。

出现 PASS 后，进入训练包内包含 run_sft_h20.sh 的目录。已获分配 GPU 6 和 7 时执行

  bash run_sft_h20.sh smoke 6,7

此检查使用 tiny 模型验证 GPU 上的 ZeRO-3 训练、存盘和重新启动续训。
