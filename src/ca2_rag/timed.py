import time
from functools import wraps

#ref: https://github.com/ancestor-mithril/timed-decorator/tree/master
#ref: https://www.learndatasci.com/solutions/python-timer/
def timed(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            print(f"{func.__qualname__}: {time.perf_counter() - start}s")
    return wrapper