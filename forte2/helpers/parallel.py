from concurrent.futures import ThreadPoolExecutor
from threading import local

try:
    from threadpoolctl import threadpool_limits
except ImportError:
    threadpool_limits = None

from forte2.lib import cpp_helpers

_this_thread = local()


def num_workers(nitems):
    """
    The number of items that `run_parallel` works on at a time.

    This is one without the optional package threadpoolctl, which limits the threads of
    BLAS, and inside an item of `run_parallel`.
    """
    if threadpool_limits is None or getattr(_this_thread, "is_worker", False):
        return 1
    return max(1, min(cpp_helpers.get_num_threads(), nitems))


def run_parallel(function, items, cost=None):
    """
    Call a function for each item in several threads, and yield the results in order.

    There are `num_workers` threads, and BLAS threads share what is left of the threads
    that Forte2 uses.

    Parameters
    ----------
    function : callable
        The function of one item. It should spend its time outside of the Python
        interpreter, for example in BLAS.
    items : Sequence
        The items.
    cost : callable, optional
        The estimated cost of an item. The most expensive items start first, so that
        none of them is left to run alone at the end.
    """
    order = range(len(items))
    if cost is not None:
        order = sorted(order, key=lambda i: cost(items[i]), reverse=True)

    def call(item):
        _this_thread.is_worker = True
        return function(item)

    nworkers = num_workers(len(items))
    if nworkers == 1:
        for item in items:
            yield function(item)
        return
    # This sets the limit right away, and restores it on leaving the context.
    blas_limits = threadpool_limits(
        cpp_helpers.get_num_threads() // nworkers, user_api="blas"
    )
    with blas_limits, ThreadPoolExecutor(nworkers) as pool:
        futures = {i: pool.submit(call, items[i]) for i in order}
        try:
            for i in range(len(items)):
                yield futures[i].result()
        except BaseException:
            # don't work on the remaining items before raising
            pool.shutdown(wait=False, cancel_futures=True)
            raise
