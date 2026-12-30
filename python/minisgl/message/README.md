进程间消息协议层

项目里有多个独立进程/组件：

- API Frontend：FastAPI/OpenAI 接口
- Tokenizer Server：分词和反分词
- Scheduler/Backend：推理调度和模型执行
- Offline LLM：直接在当前进程里运行 scheduler
- 这些组件之间通过 ZeroMQ 传消息。

message 包定义了：

- 消息有哪些字段
- 消息如何批量组合
- 消息如何编码成 JSON/bytes
- 解码时如何恢复成具体 Python 类

目录中 5 个文件分别是：

- init.py：统一导出消息类
- backend.py：Tokenizer → Scheduler 的消息
- frontend.py：Tokenizer → API Frontend 的消息
- tokenizer.py：API Frontend → Tokenizer，以及 Scheduler → Tokenizer 的消息
- utils.py：通用 dataclass/张量序列化和反序列化

序列化格式：
```
{
    "__type__": "UserMsg",
    "uid": 123,
    "input_ids": {
        "__type__": "Tensor",
        "buffer": b"...",
        "dtype": "torch.int32",
    },
    "sampling_params": {
        "__type__": "SamplingParams",
        ...
    },
}
```

普通 API 流式生成
```
HTTP /generate 或 OpenAI completion/chat
    ↓
FrontendManager
    ↓
TokenizeMsg(uid, text, sampling_params)
    ↓ ZeroMQ
Tokenizer Server
    ↓
TokenizeManager.tokenize()
    ↓
UserMsg(uid, input_ids, sampling_params)
    ↓ ZeroMQ
Scheduler
    ↓
模型推理，生成 next_token
    ↓
DetokenizeMsg(uid, next_token, finished)
    ↓ ZeroMQ
Tokenizer Server
    ↓
DetokenizeManager.detokenize()
    ↓
UserReply(uid, incremental_output, finished)
    ↓ ZeroMQ
API Frontend
    ↓
StreamingResponse / HTTP response
```

取消请求流程
```
HTTP 请求取消 / 客户端断开
    ↓
AbortMsg(uid)
    ↓
Tokenizer Server
    ↓
AbortBackendMsg(uid)
    ↓
Scheduler
    ↓
取消该 uid 对应请求
``