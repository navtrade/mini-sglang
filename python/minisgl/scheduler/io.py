from __future__ import annotations

from typing import TYPE_CHECKING, Final, List

import torch
from minisgl.message import BaseBackendMsg, BaseTokenizerMsg, BatchTokenizerMsg, DetokenizeMsg
from minisgl.utils import ZmqPubQueue, ZmqPullQueue, ZmqPushQueue, ZmqSubQueue, init_logger

if TYPE_CHECKING:
    from .config import SchedulerConfig

logger = init_logger(__name__)


class SchedulerIOMixin:
    """
    Mixin class for Scheduler I/O operations.

    This class handles the communication between the scheduler and the tokenizer.

    Public Utilities:
        receive_msg: Function to receive messages from the tokenizer.
        send_result: Function to send results back to the tokenizer.
        sync_all_ranks: Function to synchronize all ranks on CPU side.

    Scheduler 主循环完全不关心：
        单 rank / 多 rank
        rank 0 / rank 1
        online / offline

    TP 运行时，模型被拆分到多个 GPU rank，但 tokenizer 请求只进入 rank0
    每个 rank 都需要处理相同的请求，所以 rank 0 从 tokenizer 接收原始字节，再广播给其他 rank
    """

    def __init__(self, config: SchedulerConfig, tp_cpu_group: torch.distributed.ProcessGroup):
        tp_info = config.tp_info
        self.tp_cpu_group: Final = tp_cpu_group
        if config.offline_mode:
            self.receive_msg = self.offline_receive_msg
            self.send_result = self.offline_send_result
            return  # early exit

        if tp_info.is_primary():
            # rank0 从tokenizer读取消息的queue
            self._recv_from_tokenizer: Final = ZmqPullQueue(
                config.zmq_backend_addr,
                create=True,
                decoder=BaseBackendMsg.decoder,
            )

            # rank0 给detokenizer发送消息的queue
            self._send_into_tokenizer: Final = ZmqPushQueue(
                config.zmq_detokenizer_addr,
                create=config.backend_create_detokenizer_link,
                encoder=BaseTokenizerMsg.encoder,
            )

        recv = self._recv_msg_single_rank
        send = self._reply_tokenizer_rank0

        if tp_info.size > 1:
            if tp_info.is_primary():

                # rank0专用收消息，并广播消息到zmq_scheduler_broadcast_addr
                recv = self._recv_msg_multi_rank0

                # rank0用来广播给其他rank的pub queue
                self._send_into_ranks: Final = ZmqPubQueue(
                    config.zmq_scheduler_broadcast_addr, create=True, encoder=BaseBackendMsg.encoder
                )
            else:

                # 非rank0的 收发消息方法
                recv = self._recv_msg_multi_rank1
                send = self._reply_tokenizer_rank1

                # 非rank0从 rank0 获取广播消息的sub queue
                self._recv_from_rank0: Final = ZmqSubQueue(
                    config.zmq_scheduler_broadcast_addr,
                    create=False,
                    decoder=BaseBackendMsg.decoder,
                )

        # 每个rank的收发消息方法，区分是否rank0有不同的方法
        self.receive_msg = recv
        self.send_result = send

    def run_when_idle(self):
        """
        这是由具体 Scheduler 实现的钩子。
        当 receive_msg(blocking=True) 等待新消息时，当前 Scheduler 是空闲状态。
        
        此时可以执行后台工作。

        Scheduler 的实现会在空闲时检查 cache integrity 等后台工作
        """
        raise NotImplementedError("should be implemented")

    def offline_receive_msg(self, blocking: bool = False) -> List[BaseBackendMsg]:
        raise NotImplementedError("should be implemented")

    def offline_send_result(self, reply: List[DetokenizeMsg]) -> None:
        raise NotImplementedError("should be implemented")

    def sync_all_ranks(self) -> None:
        self.tp_cpu_group.barrier().wait()

    def _recv_msg_single_rank(self, blocking: bool = False) -> List[BaseBackendMsg]:
        """单rank接收消息
        
        blocking=True：至少等待一条消息，然后尽可能多地取出当前已有消息

        blocking=False：只取出当前已有消息，不等待
        """
        pending_msgs: List[BaseBackendMsg] = []
        if blocking:
            self.run_when_idle()
            pending_msgs.append(self._recv_from_tokenizer.get())
        while not self._recv_from_tokenizer.empty():
            pending_msgs.append(self._recv_from_tokenizer.get())
        return pending_msgs

    def _recv_msg_multi_rank0(self, blocking: bool = False) -> List[BaseBackendMsg]:
        """
        rank 0 有两个任务：
            从 tokenizer 接收消息
            把消息广播给其他 TP rank
            
        get_raw()/put_raw(): 
            原因是需要把完全相同的原始 msgpack 字节广播给其他 rank
            同时自己解码原始字节，得到具体消息对象，因为tp下rank0也要处理消息
        
        每条原始消息：
            发布到 PUB 队列
            rank 0 自己解码为消息对象

        _recv_from_tokenizer：只有rank0有这个方法
        """

        # blocking 模式下获取第一条消息
        pending_msgs: List[BaseBackendMsg] = []
        if blocking:
            self.run_when_idle()
            raw = self._recv_from_tokenizer.get_raw()
            self._send_into_ranks.put_raw(raw)
            pending_msgs.append(self._recv_from_tokenizer.decode(raw))

        # 非阻塞将当前队列中已有的消息全部取出
        pending_raw_msgs: List[bytes] = []
        while not self._recv_from_tokenizer.empty():
            pending_raw_msgs.append(self._recv_from_tokenizer.get_raw())

        # broadcast the number of raw messages to all ranks
        """
        广播消息数量，其他 rank 会收到这个长度，然后准确地从 SUB 队列读取相同数量的消息
        因为其他 rank 不知道 rank 0 当前队列中有多少条消息。广播数量可以保证：
            rank 0 和其他 rank 收到相同数量的消息
            不会因为队列为空而永久阻塞
            不会多取或少取消息
        """
        src_tensor = torch.tensor(len(pending_raw_msgs))
        self.tp_cpu_group.broadcast(src_tensor, root=0).wait()

        # rank0 广播到pub queue
        for raw in pending_raw_msgs:
            self._send_into_ranks.put_raw(raw)
            pending_msgs.append(self._recv_from_tokenizer.decode(raw))
        return pending_msgs

    def _recv_msg_multi_rank1(self, blocking: bool = False) -> List[BaseBackendMsg]:
        """
        非 rank 0 的 TP rank 不直接连接 tokenizer。
        它们通过 SUB 队列接收 rank 0 广播的消息

        _recv_from_rank0.get(): 获取的解码后的消息，区别get_raw()
        """
        pending_msgs: List[BaseBackendMsg] = []
        if blocking:
            self.run_when_idle()
            pending_msgs.append(self._recv_from_rank0.get())

        # ensure all ranks have the same number of raw messages
        dst_tensor = torch.tensor(-1)
        self.tp_cpu_group.broadcast(dst_tensor, root=0).wait()
        dst_length = int(dst_tensor.item())

        for _ in range(dst_length):
            pending_msgs.append(self._recv_from_rank0.get())
        return pending_msgs

    def _reply_tokenizer_rank0(self, reply: List[DetokenizeMsg]) -> None:
        """rank 0 回复 tokenizer"""

        num_reply = len(reply)
        logger.debug_rank0(f"Replying to tokenizer: {num_reply} messages")
        if num_reply == 1:
            self._send_into_tokenizer.put(reply[0])
        elif num_reply > 1:
            self._send_into_tokenizer.put(BatchTokenizerMsg(data=reply))  # type: ignore

    def _reply_tokenizer_rank1(self, reply: List[DetokenizeMsg]) -> None:
        """非 rank 0 不发送结果。"""

        _ = reply  # do nothing for non-primary ranks
