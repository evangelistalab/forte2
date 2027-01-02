from concurrent.futures import ThreadPoolExecutor
from functools import cache
from threading import local

try:
    from threadpoolctl import ThreadpoolController
except ImportError:
    ThreadpoolController = None

from forte2.lib import cpp_helpers

_this_thread = local()


@cache
def _blas_controller():
    """What limits the threads of BLAS, or None if nothing can."""
    if ThreadpoolController is None:
        return None
    controller = ThreadpoolController().select(user_api="blas")
    # threadpoolctl does not know every library, for example not Accelerate
    return controller if len(controller) > 0 else None


def can_limit_blas():
    """
    Whether the threads of BLAS can be limited, which `run_parallel` relies on.

    This needs the optional package threadpoolctl and a library that it supports, such
    as OpenBLAS or MKL.
    """
    return _blas_controller() is not None


def num_workers(nitems):
    """
    The number of items that `run_parallel` works on at a time.

    This is one if `can_limit_blas` is false, and inside an item of `run_parallel`.
    """
    if getattr(_this_thread, "is_worker", False) or not can_limit_blas():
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
    nworkers = num_workers(len(items))
    if nworkers == 1:
        yield from map(function, items)
        return

    order = range(len(items))
    if cost is not None:
        order = sorted(order, key=lambda i: cost(items[i]), reverse=True)
    blas_threads = cpp_helpers.get_num_threads() // nworkers

    def start_worker():
        _this_thread.is_worker = True
        # MKL and libraries that use OpenMP have a separate limit for each thread
        _blas_controller().limit(limits=blas_threads)

    # The other libraries have a single limit, which this context restores.
    with (
        _blas_controller().limit(limits=blas_threads),
        ThreadPoolExecutor(nworkers, initializer=start_worker) as pool,
    ):
        futures = {i: pool.submit(function, items[i]) for i in order}
        try:
            for i in range(len(items)):
                yield futures[i].result()
        except BaseException:
            # don't work on the remaining items before raising
            pool.shutdown(wait=False, cancel_futures=True)
            raise
