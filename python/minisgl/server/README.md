# MiniSGL Server 命令行参数

本文档列出 `args.py` 中 `parse_args()` 支持的全部命令行参数。

运行服务器时可使用：

```bash
minisgl --model-path <模型路径或 Hugging Face repo ID> [参数...]
```

也可以使用 `python -m minisgl`。参数别名可以互换使用。

## 参数列表

| 参数 | 类型 / 可选值 | 默认值 | 说明 |
|---|---|---|---|
| `--model-path`, `--model` | 字符串 | **必填** | 模型权重路径。可以是本地文件夹，也可以是 Hugging Face repo ID。以 `~` 开头的路径会展开为用户主目录。 |
| `--dtype` | `auto`, `float16`, `bfloat16`, `float32` | `auto` | 模型权重和激活值的数据类型。`auto` 会根据模型配置选择：FP32/FP16 模型使用 FP16，BF16 模型使用 BF16。 |
| `--tensor-parallel-size`, `--tp-size` | 整数 | `1` | 张量并行大小，即调度器进程/TP rank 数量。 |
| `--max-running-requests` | 整数 | `256` | 同时运行的最大请求数。 |
| `--max-seq-len-override` | 整数或不指定 | `None` | 手动覆盖模型最大序列长度。未指定时使用模型配置中的最大位置长度。 |
| `--memory-ratio` | 浮点数 | `0.9` | 用于 KV Cache 的可用 GPU 内存比例。 |
| `--dummy-weight` | 开关 | `False` | 使用随机初始化权重，通常用于测试。指定后启用。 |
| `--disable-pynccl` | 开关 | `True`（PyNCCL 默认启用） | 禁用 PyNCCL 张量并行通信。指定后 `use_pynccl` 为 `False`。 |
| `--host` | 字符串 | `127.0.0.1` | API 服务器监听的主机地址。 |
| `--port` | 整数 | `1919` | API 服务器监听的端口。分布式地址使用当前端口加 1。 |
| `--cuda-graph-max-bs`, `--graph` | 整数或不指定 | `None` | CUDA Graph 捕获的最大 batch size。未指定时根据 GPU 内存自动调优。 |
| `--num-tokenizer`, `--tokenizer-count` | 整数 | `0` | 启动的 tokenizer 进程数。`0` 表示 tokenizer 与 detokenizer 共享。 |
| `--max-prefill-length`, `--max-extend-length` | 整数 | `8192` | Chunk Prefill 的最大 chunk 大小（token 数）。同时也是单次 forward 的最大长度。 |
| `--num-pages` | 整数或不指定 | `None` | 手动覆盖 KV Cache 的最大页数。未指定时根据 GPU 内存自动计算。 |
| `--page-size` | 整数 | `1` | KV Cache 系统管理的 page size。 |
| `--attention-backend`, `--attn` | `auto`, `trtllm`, `fi`, `fa`, 或 `A,B` | `auto` | Attention backend。`A,B` 表示混合 backend：`A` 用于 prefill，`B` 用于 decode；两个值相同时会退化为单 backend。 |
| `--model-source` | `huggingface`, `modelscope` | `huggingface` | 模型下载来源。选择 `modelscope` 时，如果本地路径不存在，会通过 ModelScope 下载模型。 |
| `--cache-type` | `naive`, `radix` | `radix` | KV Cache 管理策略。 |
| `--moe-backend` | `auto`, `fused` | `auto` | MoE backend。`auto` 会根据模型是否为 MoE 自动选择；当前可用的显式 backend 为 `fused`。 |
| `--shell-mode` | 开关 | `False` | 以 shell mode 运行服务器。指定后会强制设置 `cuda_graph_max_bs=1`、`max_running_req=1` 和静默输出。 |

## 参数解析细节

- `--model-path` / `--model` 必填；未提供时 argparse 会报错。
- `--dtype auto` 会加载 Hugging Face 配置中的 dtype；如果配置 dtype 无法映射为受支持的类型，解析会失败。
- `--model-source modelscope` 仅在模型路径不是本地目录时调用 `snapshot_download()`。
- `--dummy-weight` 与 `--model-source modelscope` 同时使用时，ModelScope 下载会忽略 `*.bin`、`*.safetensors`、`*.pt` 和 `*.ckpt` 权重文件。
- `--attention-backend` 支持 `auto`、`trtllm`、`fi`、`fa`，以及用英文逗号分隔的两个 backend（例如 `--attn fa,trtllm`）。混合 backend 中第一个用于 prefill，第二个用于 decode。
- `--shell-mode` 还会设置 `silent_output=True`，关闭 INFO 日志输出。若外部调用 `parse_args(..., run_shell=True)`，即使未传 `--shell-mode`，也会进入 shell mode 的这些覆盖逻辑。

## 示例

```bash
# 本地模型，使用 2-way tensor parallel
minisgl --model-path /models/Qwen3-0.6B --tp-size 2 --host 0.0.0.0 --port 30000

# Hugging Face 模型，指定 dtype 和 Attention backend
minisgl --model Qwen/Qwen3-0.6B --dtype bfloat16 --attn fa

# 混合 Attention backend：prefill 使用 fa，decode 使用 trtllm
minisgl --model Qwen/Qwen3-0.6B --attention-backend fa,trtllm

# Shell mode
minisgl --model Qwen/Qwen3-0.6B --shell-mode
```
