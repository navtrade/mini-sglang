各位rank的scheduler状态应该一致
```
对于请求消息，rank 0 和其他 rank 都各自处理广播来的同一份消息；它们不是把本地状态汇报给 rank 0，而是各自维护一份“应当相同”的 Scheduler 状态。

它们各自维护自己的：
    prefill_manager
    decode_manager
    table_manager
    cache_manager
    finished_reqs
    Req 对象
    Scheduler 调度状态

rank 0 不知道 rank 1 的 prefill_manager 内部有什么。rank 1也不需要把自己的状态汇报给 rank 0

因为所有 rank 都应当收到完全相同的消息序列，并且都执行相同的处理代码。
应当始终保持相同的请求集合和相同的队列状态。

```

TP 模型执行为什么需要每个 rank 状态一致？
```
例如 LMHead：output_tensor = self._comm.all_gather(logits)

所有 rank 都必须参与同一个 all-gather。
如果 rank 0 和 rank 1 的 Scheduler 状态不同，就可能出现：
    rank 0 认为当前 batch 有 4 个请求
    rank 1 认为当前 batch 有 3 个请求
那么：
    rank 0 进入一次 forward
    rank 1 进入不同形状的 forward
    collective communication 的 shape 或调用顺序不匹配
    可能 deadlock、报错，或者计算错误

所以当前设计要求：每个 rank 的 Scheduler 调度出相同的 batch

这也是为什么每个 rank 都要独立处理广播来的相同消息。
```

rank 0 和 rank 1+ 的同步关系

```
rank 0 接收流程：

blocking:
    等待 tokenizer 第一条消息
    PUB 广播第一条
    自己 decode

nonblocking/继续:
    drain tokenizer 当前已有消息
    CPU broadcast 消息数量
    PUB 广播每条消息
    自己 decode


rank 1+ 接收流程：

blocking:
    等待 rank 0 PUB 第一条
    自己 decode

之后:
    CPU broadcast 接收数量
    从 SUB 接收数量条消息
    自己 decode
```

rank 0 的 token 从哪里来？


```
TP下，模型 forward 必须进行 all-gather/all-reduce，因为每个 rank 只有部分权重或部分 logits

rank 0 的 logits 不是只来自 rank 0 GPU
LMHead 会： output_tensor = self._comm.all_gather(logits)
把所有 rank 的局部 logits 聚合成完整 vocab logits

rank 0 的 _process_last_data() 得到本地 Engine 的采样结果完整logits

流程：

rank 0 GPU 的局部 logits
rank 1 GPU 的局部 logits
rank 2 GPU 的局部 logits
            ↓
       all_gather
            ↓
每个 rank 都得到完整 logits

然后每个 rank 都执行 sampler得到next_token，
对随机 sampling，需要初始化相同随机种子，保证每个rank一致，
否则rank 1 的本地 Scheduler 状态就会和 rank 0 分叉。
但当前代码没有检测或修复这种分叉。

rank 0 只使用自己的 sampled token 来回复 detokenizer。其他rank丢弃
```

