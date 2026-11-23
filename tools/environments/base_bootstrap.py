"""Bound shell initialization before it can hold the shared environment's creation lock."""

import threading

from agent.deadline import DeadlineExpired, run_bounded_sync
from agent.memory_provider import spawn_context_thread


def run_session_bootstrap(env, command: str, *, login: bool, timeout: float) -> dict:
    """Bound both spawning and waiting; retire a process that appears after its caller timed out."""
    cancelled = threading.Event()
    process_lock = threading.Lock()
    processes = []
    caller_tid = threading.get_ident()

    def cancel():
        cancelled.set()
        with process_lock:
            process = processes.pop() if processes else None
        if process is not None:
            # Backend teardown can itself block. It must not hold the environment creation lock.
            spawn_context_thread(
                env._kill_spawned_tree, args=(process,), name="shell-bootstrap-cleanup").start()

    def run():
        process = env._run_bash(command, login=login, timeout=timeout)
        with process_lock:
            processes.append(process)
        if cancelled.is_set():
            cancel()
            raise DeadlineExpired("shell bootstrap", timeout)
        return env._wait_for_process(process, timeout=timeout, watch_interrupt_tid=caller_tid)

    # Allow the normal wait loop to return its timeout result before abandoning a stuck worker.
    from tools.environments.base import _EXECUTE_WAIT_BOUND_GRACE_S
    label = f"terminal.bootstrap:{type(env).__name__}"
    try:
        result = run_bounded_sync(
            run, timeout + _EXECUTE_WAIT_BOUND_GRACE_S, label=label, on_timeout=cancel)
    except (KeyboardInterrupt, SystemExit):
        cancel()
        raise
    if result.timed_out:
        raise DeadlineExpired(label, result.timeout_s)
    return result.value
