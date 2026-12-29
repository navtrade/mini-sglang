- TableManager 管“请求占用哪些逻辑行”
- CacheManager 管“这些逻辑位置对应哪些物理页”
- page_table 是它们共享的连接桥梁：逻辑请求行 <-> 实际 KV Cache 物理位置

```
CUDA Graph 只支持 decode，CUDA Graph replay 时，GPU 内存地址不能改变。
所以不能每次创建新的 metadata tensor；而要：
    动态 batch metadata
    -> copy_ 到 static capture buffer
    -> graph replay
```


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