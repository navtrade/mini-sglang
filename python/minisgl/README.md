
```
python/minisgl/
├── attention/       # Attention 后端与元数据
├── benchmark/       # 基准测试
├── distributed/     # 分布式执行
├── engine/          # 单个 TP Worker 上的模型、缓存、执行与采样
├── kernel/          # 底层计算 kernel
├── kvcache/         # KV Cache 池、句柄和不同缓存实现
├── layers/          # Transformer 层
├── llm/             # 面向 Python 用户的 LLM 接口
├── message/         # worker 之间传递的可序列化消息
├── models/          # 模型结构
├── moe/             # MoE 相关后端
├── scheduler/       # 调度器、请求队列和批次管理
├── server/          # API Server、命令行参数与启动逻辑
├── tokenizer/       # Tokenize 与 Detokenize
├── utils/           # 通用工具
├── core.py          # 跨模块共享的数据结构
└── __main__.py      # python -m minisgl 的入口
```

TableManager 管“请求占用哪些逻辑行”
CacheManager 管“这些逻辑位置对应哪些物理页”
page_table 是它们共享的连接桥梁：
逻辑请求行 <-> 实际 KV Cache 物理位置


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

# Prefill写入KV
模型计算 K/V
  ↓
AttentionBackend.forward
  ↓
kvcache.store_kv(k, v, batch.out_loc, layer_id)
  ↓
CUDA kernel 写入 page_table 指向的物理 slot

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