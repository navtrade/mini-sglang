## 总体 ZMQ 通信拓扑

```mermaid
flowchart LR
    U["用户 / OpenAI Client"]
    API["API Server / FrontendManager<br/>HTTP + UID 路由"]

    subgraph TZ["Tokenizer Worker Group"]
        T["Tokenizer Worker(s)<br/>N 个，ZMQ 负载均衡"]
    end

    subgraph TP["TP Scheduler Group"]
        R0["Scheduler Rank 0<br/>唯一外部后端入口"]
        RN["Scheduler Rank 1..N-1"]
    end

    D["Detokenizer Worker<br/>唯一"]

    U -->|"HTTP / SSE"| API

    API -->|"ZMQ PUSH / PULL<br/>TokenizeMsg / AbortMsg"| T

    T -->|"ZMQ PUSH / PULL<br/>UserMsg / AbortBackendMsg<br/>BatchBackendMsg"| R0

    R0 -->|"ZMQ PUB / SUB<br/>UserMsg / AbortBackendMsg<br/>BatchBackendMsg<br/>仅 TP > 1"| RN

    R0 -->|"ZMQ PUSH / PULL<br/>DetokenizeMsg<br/>BatchTokenizerMsg"| D

    D -->|"ZMQ PUSH / PULL<br/>UserReply<br/>BatchFrontendMsg"| API

    API -->|"HTTP / SSE"| U
```

### 图中消息含义

| ZMQ 边 | 消息类型 |
|---|---|
| API → Tokenizer | `TokenizeMsg`、`AbortMsg` |
| Tokenizer → Rank 0 Scheduler | `UserMsg`、`AbortBackendMsg`、`BatchBackendMsg` |
| Rank 0 → 其他 TP Scheduler | `UserMsg`、`AbortBackendMsg`、`BatchBackendMsg` |
| Rank 0 → Detokenizer | `DetokenizeMsg`、`BatchTokenizerMsg` |
| Detokenizer → API | `UserReply`、`BatchFrontendMsg` |

- `BatchBackendMsg`：多个后端消息的批量容器。
- `BatchTokenizerMsg`：多个 Scheduler 输出消息的批量容器。
- `BatchFrontendMsg`：多个前端回复的批量容器。
- `Batch*Msg` 只是容器，业务消息仍是 `UserMsg`、`DetokenizeMsg`、`UserReply` 等。

---

## 默认共享模式：`num_tokenizer = 0`

当前默认配置是 `num_tokenizer = 0`，此时一个 Worker 同时承担 Tokenizer 和 Detokenizer：

```mermaid
flowchart LR
    U["用户 / OpenAI Client"]
    API["API Server / FrontendManager"]

    TD["Tokenizer + Detokenizer<br/>同一个 Worker Process<br/>默认模式"]

    subgraph TP["TP Scheduler Group"]
        R0["Scheduler Rank 0"]
        RN["Scheduler Rank 1..N-1"]
    end

    U -->|"HTTP / SSE"| API

    API -->|"ZMQ PUSH / PULL<br/>TokenizeMsg / AbortMsg"| TD

    TD -->|"ZMQ PUSH / PULL<br/>UserMsg / AbortBackendMsg<br/>BatchBackendMsg"| R0

    R0 -->|"ZMQ PUB / SUB<br/>UserMsg / AbortBackendMsg<br/>BatchBackendMsg<br/>仅 TP > 1"| RN

    R0 -->|"ZMQ PUSH / PULL<br/>DetokenizeMsg<br/>BatchTokenizerMsg"| TD

    TD -->|"ZMQ PUSH / PULL<br/>UserReply<br/>BatchFrontendMsg"| API

    API -->|"HTTP / SSE"| U
```

共享模式的特点：

- Tokenizer 和 Detokenizer 合并为一个进程。
- API→Worker：`TokenizeMsg / AbortMsg`
- Worker→Scheduler：`UserMsg / AbortBackendMsg`
- Scheduler→Worker：`DetokenizeMsg`
- Worker→API：`UserReply`
- 相同 Worker 内部按消息类型分流，不经过额外进程。

---

## 分离模式：`num_tokenizer > 0`

```mermaid
flowchart LR
    API["API Server"]

    subgraph TZ["Tokenizer Group"]
        T["Tokenizer Worker 0..N-1"]
    end

    subgraph TP["Scheduler Group"]
        R0["Scheduler Rank 0"]
        RN["Scheduler Rank 1..N-1"]
    end

    D["Detokenizer Worker 0"]

    API -->|"TokenizeMsg / AbortMsg"| T
    T -->|"UserMsg / AbortBackendMsg<br/>BatchBackendMsg"| R0
    R0 -->|"UserMsg / AbortBackendMsg<br/>BatchBackendMsg<br/>仅 TP > 1"| RN
    R0 -->|"DetokenizeMsg<br/>BatchTokenizerMsg"| D
    D -->|"UserReply<br/>BatchFrontendMsg"| API
```

分离模式的特点：

- 多个 Tokenizer Worker 可并行。
- 只有一个 Detokenizer Worker。
- Scheduler Rank 0 是唯一与 Tokenizer/Detokenizer 直接通信的 Scheduler。
- 其他 TP Scheduler 只通过 Rank 0 的 ZMQ 广播接收后端消息。
- 其他 TP Scheduler 不直接连接 Tokenizer 或 Detokenizer。



```
CUDA Graph 只支持 decode，CUDA Graph replay 时，GPU 内存地址不能改变。
所以不能每次创建新的 metadata tensor；而要：
    动态 batch metadata
    -> copy_ 到 static capture buffer
    -> graph replay
```
- TableManager 管“请求占用哪些逻辑行”
- CacheManager 管“这些逻辑位置对应哪些物理页”
- page_table 是它们共享的连接桥梁：逻辑请求行 <-> 实际 KV Cache 物理位置

```
kv_cache物理布局: 在初始化时一次性分配整块显存，shape如下
    2：K 和 V
    num_layers：模型层数
    num_pages：缓存页数
    page_size：每页包含的 token 数
    local_kv_heads：当前 TP rank 的 KV head 数
    head_dim：每个 head 的维度

page_table: input_ids到KV Cache 物理位置的映射，元信息
    shape: (max_running_req + 1, aligned_max_seq_len)
    page_table[table_idx, position]：第 table_idx 个请求,在序列逻辑位置 position 上使用的 KV Cache 物理位置
    如某个请求的逻辑位置key： 0  1  2  3  4 --> value: [57, 58, 91, 13, 24]

token_pool: 存请求的input_ids
    token_pool[table_idx, position]：第 table_idx 个请求,在序列位置 position 上保存的 Token ID，position可以是个list、slice等
```



```
# 新请求进入
UserMsg
  ↓
PrefillManager
  ↓
match_prefix(input_ids[:-1])
  ↓
获得 cached_len 和 cache handle
  ↓
lock handle
  ↓
分配请求槽位 table_idx
  ↓
复制匹配前缀对应的 page_table
  ↓
只计算未命中的 tail 部分
```
```
# Prefill写入KV
模型计算 K/V
  ↓
AttentionBackend.forward
  ↓
kvcache.store_kv(k, v, batch.out_loc, layer_id)
  ↓
CUDA kernel 写入 page_table 指向的物理 slot
```

```
# 后续Decode
新生成 token
  ↓
append 到请求 input_ids
  ↓
cached_len 更新
  ↓
继续使用 page_table
  ↓
只写入下一个物理 slot
  ↓
Attention 从 KV pool 读取已有内容
```

```
# 请求完成
insert_prefix
  ↓
如果 finished：
    释放尾部未缓存空间
    释放请求 slot
  ↓
否则：
    保留 tail page
    更新并锁定新 handle
```