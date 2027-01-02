import threading

import pytest

from forte2.helpers import parallel


@pytest.fixture
def four_threads(monkeypatch):
    if not parallel.can_limit_blas():
        pytest.skip("The threads of BLAS cannot be limited")
    monkeypatch.setenv("FORTE_NUM_THREADS_OVERRIDE", "4")


def test_run_parallel(four_threads):
    """Items start in the order of their cost, and results keep the original order."""
    barrier = threading.Barrier(4, timeout=30)
    started = []

    def work(x):
        started.append(x)
        if x >= 4:
            barrier.wait()  # passes only if four items run at the same time
        return x**2

    items = list(range(8))
    assert list(parallel.run_parallel(work, items, cost=lambda x: x)) == [
        x**2 for x in items
    ]
    assert set(started[:4]) == {4, 5, 6, 7}


def test_run_parallel_nested(four_threads):
    """An item runs its own items one by one."""

    def work(x):
        return parallel.num_workers(4), list(parallel.run_parallel(abs, [x, -x]))

    assert parallel.num_workers(4) == 4
    assert list(parallel.run_parallel(work, [1, 2])) == [(1, [1, 1]), (1, [2, 2])]


def test_run_parallel_restores_blas(four_threads):
    from threadpoolctl import threadpool_info, threadpool_limits

    def blas_threads(_=None):
        return {x["num_threads"] for x in threadpool_info() if x["user_api"] == "blas"}

    with threadpool_limits(3, user_api="blas"):
        before = blas_threads()
        parallel.num_workers(4)
        assert blas_threads() == before
        assert list(parallel.run_parallel(blas_threads, range(4))) == [{1}] * 4
        assert blas_threads() == before

        def fail(x):
            raise RuntimeError("failed")

        with pytest.raises(RuntimeError, match="failed"):
            list(parallel.run_parallel(fail, range(4)))
        assert blas_threads() == before


def test_run_parallel_without_control_of_blas(monkeypatch):
    """Items run one by one if BLAS would use all threads for each of them."""
    monkeypatch.setenv("FORTE_NUM_THREADS_OVERRIDE", "4")
    monkeypatch.setattr(parallel, "_blas_controller", lambda: None)
    assert parallel.num_workers(4) == 1
    threads = list(parallel.run_parallel(lambda _: threading.get_ident(), range(4)))
    assert threads == [threading.get_ident()] * 4
