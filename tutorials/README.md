学习目录

前置
```
multiprocessing

fastapi: 
pyzmq:
msgpack:

torch.cuda.stream：https://docs.pytorch.org/docs/main/notes/cuda.html#cuda-streams
torch.cuda.graph: https://docs.pytorch.org/docs/main/notes/cuda.html#cuda-graphs
torch.distributed：https://docs.pytorch.org/tutorials/intermediate/dist_tuto.html
```

流程
```
# 启动命令
python -m minisgl --model-path /models/Qwen3-0.6B --tp-size 2 --host 0.0.0.0 --port 30000


1. 启动后的进程有哪些：API Server、Tokenizer、Scheduler、Detokenizer
通信拓扑
消息类型
通信地址
mq实现
tokenizer初始化方法
scheduler初始化方法


2. 各进程组件的抽象和边界
3. 进程间通信：消息类型、通信拓扑
4. 各进程初始化: 加载模型权重、初始化kv_cache物理布局
5. 调度一个Batch
6. 执行一个Batch
7. 处理结果返回

配置类
Radix全局缓存树
执行forward的引擎
TP模型下的分布式通信

组装完整模型的基础组件，layers子包
完整模型结构，models子包
注意力后端抽象，和多种具体执行后端，attention子包
```