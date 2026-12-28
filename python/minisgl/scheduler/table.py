import torch


class TableManager:
    """
    管理请求槽位和逻辑数据：
        为请求分配 table_idx
        管理空闲请求槽位
        保存请求的 token_pool
    
    请求层：table_idx -> 请求   
    """
    def __init__(self, max_running_reqs: int, page_table: torch.Tensor) -> None:
        self._max_running_reqs = max_running_reqs

        # 请求槽位，即每个请求占一个slot
        self._free_slots = list(range(max_running_reqs))

        # 逻辑位置： 0  1  2  3  4 --> page_table: [57, 58, 91, 13, 24]
        # 建立逻辑位置到 KV Cache 的映射，第 0 个 token 的 KV 存在物理槽位 57
        # shape: (max_running_req + 1, aligned_max_seq_len)
        # page_table[table_idx, position]：第 table_idx 个请求
        # 在序列位置 position 上使用的 KV Cache 物理位置
        self.page_table = page_table

        # NOTE: dummy request also use this pool to get the input ids, so we need to
        # make sure the token pool is initialized with valid values (token_id = 0).

        # token_pool[table_idx, position]：第 table_idx 个请求
        # 在序列位置 position 上保存的 Token ID
        # position可以是个list、slice等
        self.token_pool = torch.zeros_like(page_table, dtype=torch.int32)

    @property
    def available_size(self) -> int:
        return len(self._free_slots)

    def allocate(self) -> int:
        return self._free_slots.pop()

    def free(self, slot: int) -> None:
        self._free_slots.append(slot)
