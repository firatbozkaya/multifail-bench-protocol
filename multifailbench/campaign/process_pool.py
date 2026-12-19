"""Owned Python3.11 process pools that do not drain work after a lease failure."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import multiprocessing
from multiprocessing.connection import wait
import time


@contextmanager
def terminating_process_pool(max_workers,**kwargs):
    kwargs.setdefault('mp_context',multiprocessing.get_context('spawn'))
    pool=ProcessPoolExecutor(max_workers=max_workers,**kwargs)
    try:
        yield pool
    except BaseException:
        # Python3.11 has no public terminate_workers(). These are exclusively
        # this pool's owned children; never signal unrelated user processes.
        children=list((getattr(pool,'_processes',None) or {}).values())
        # The executor's manager thread also joins these Process objects.
        # Concurrent waitpid calls can reap a child before its returncode is
        # stored, leaving is_alive() transiently true for a dead process.
        # Observe exit through sentinels, then let the manager own reaping.
        for child in children:
            child.terminate()
        pending={child.sentinel:child for child in children}
        deadline=time.monotonic()+2
        while pending:
            ready=wait(list(pending),timeout=max(0,deadline-time.monotonic()))
            if not ready:break
            for sentinel in ready:pending.pop(sentinel)
        for child in pending.values():child.kill()
        # All owned workers have exited or received SIGKILL, so this joins
        # the manager without waiting for queued work to run.
        pool.shutdown(wait=True,cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)
