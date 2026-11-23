"""A stalled shell bootstrap must release the shared terminal environment's creation lock."""

import threading
from types import SimpleNamespace

import pytest

from tools.environments.base import BaseEnvironment


@pytest.mark.parametrize("login", [True, False])
@pytest.mark.parametrize("stage", ["spawn", "wait"])
def test_stalled_bootstrap_and_fallback_return_without_publishing_late_success(tmp_path, login, stage):
    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    killed = threading.Event()
    errors = []

    class Environment(BaseEnvironment):
        _snapshot_timeout = 0.05

        def get_temp_dir(self):
            return str(tmp_path)

        def _run_bash(self, command, *, login=False, **kwargs):
            if login == target_login and stage == "spawn":
                entered.set()
                release.wait()
            return SimpleNamespace(login=login, kill=killed.set)

        def _wait_for_process(self, proc, **kwargs):
            if proc.login == target_login and stage == "wait":
                entered.set()
                release.wait()
            return {"returncode": 0 if proc.login == target_login else 1, "output": ""}

        def cleanup(self):
            pass

    target_login = login
    env = Environment(cwd=str(tmp_path), timeout=5)

    def initialize():
        try:
            env.init_session()
        except BaseException as exc:
            errors.append(exc)
        finally:
            finished.set()

    worker = threading.Thread(target=initialize, daemon=True)
    worker.start()
    try:
        assert entered.wait(4), "did not reach the stalled bootstrap stage"
        returned_on_deadline = finished.wait(4)
    finally:
        release.set()
        worker.join(4)

    assert returned_on_deadline, "bootstrap ignored its timeout, blocking terminal and file tools"
    assert not errors
    assert killed.wait(4), "a bootstrap spawned after timeout must also be cleaned up"
    assert env._snapshot_ready is False
    assert env._prefer_nonlogin is False
