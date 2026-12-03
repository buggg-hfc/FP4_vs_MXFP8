# Numerical provenance

The numerical rules originate in the user-provided CCE Tensor Lab v0.8.2 archive.
The accompanying manifest identifies the original source files by SHA-256 and
pins the specialized block primitives used in this package. The report records
independent digests of the benchmark adapters, including compensation and role selection.

- MXFP8 Train uses group 32, E4M3FN elements and the E8M0 scale from section 3.3,
  Algorithm 1 of [Recipes for Pre-training LLMs with MXFP8](https://arxiv.org/pdf/2506.08027).
- The threshold HiF4 variant uses the scale hierarchy derived from the
  [GCC HiFloat4 reference](https://github.com/global-computing-consortium/HiFloat4/blob/6d937b6fcf34f63b8fc563bd72e3aea0f44a46b4/hif4_gpu/quant_cy/base/cusrc/hifxg_quant_cuda.cu),
  repository license Apache-2.0. Local thresholds are 3.75 and 1.875.
- NVINT4 derives its symmetric element grid from the
  [INT_vs_FP research implementation](https://github.com/ChenMnZ/INT_vs_FP/blob/cc9a2d174e495b81c04f72246140eab26ab8a57c/quant/quant_func.py).
  No upstream INT_vs_FP source is bundled.
- NVFP4 uses the E2M1 element grid described in the
  [TensorRT quantization documentation](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/work-quantized-types.html).
  Both NV profiles here are research variants with GS16, UE5M3 block scales
  and a shared FP32 tensor scale for the backward dY operand only.
