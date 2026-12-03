# Python 3.10 离线依赖

B200 与 H20 各自保留原发布的安装器、PyPI 来源与 SHA-256 校验清单。B200 清单对应 34 个 wheel，H20 对应 22 个，覆盖原目标 Python ABI、CPU 架构和固定版本。DeepSpeed 0.17.6 为带 JIT 源码的纯 Python 构建，详见 sources.json 中的上游源码及构建方式。

若持有原交付包，可从本目录将 wheel 还原到相应安装器旁边。把环境变量改成下载的压缩包绝对路径。

```bash
export B200_ARCHIVE=/path/to/OLMoE_B200_Offline_Repair_py310.tar.gz
tar -xzf "$B200_ARCHIVE" --wildcards 'olmoe_b200_offline/wheels/*.whl'
(cd olmoe_b200_offline && sha256sum -c SHA256SUMS)

export H20_ARCHIVE=/path/to/OLMoE_H20_wgbias_offline_py310.tar.gz
tar -xzf "$H20_ARCHIVE" --wildcards 'olmoe_h20_offline/wheels/*.whl'
(cd olmoe_h20_offline && sha256sum -c SHA256SUMS)
```

选定一种平台、激活配套的 CUDA PyTorch 环境后，按安装脚本说明执行 `PYTHON_BIN="$(command -v python)" bash install.sh`。也可使用预训练工程中的 setup_native.sh 通过网络配置环境。H20 的校验清单包含安装器自身，其校验值对应仓库中使用当前 Python 作为默认解释器的版本。
