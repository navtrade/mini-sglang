from multiprocessing import Process, Queue


def worker(q):
    data = q.get()  # 从队列取数据
    result = data * 2
    q.put(result)  # 把结果放回去

def demo_mp():
    q = Queue()
    q.put(42)  # 主进程先放入数据
    p = Process(target=worker, args=(q,))
    p.start()
    p.join()  # 等子进程结束
    print(f"收到结果: {q.get()}")  # 输出: 收到结果: 84

if __name__ == "__main__":
    demo_mp()    
