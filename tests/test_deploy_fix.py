"""deploy_fix: pure helpers and the step order, with SSH/scp faked (nothing touches a node)."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fl_own"))
import deploy_fix as dfx  # noqa: E402


def test_repo_checkout_has_the_fix_and_all_seven_files():
    assert dfx.repo_has_fix()
    assert len(dfx.local_hashes()) == 7


def test_parse_sha256sum_and_mismatch():
    remote = dfx.parse_sha256sum("aa  common.py\nbb *own_data.py\n")
    assert remote == {"common.py": "aa", "own_data.py": "bb"}
    assert dfx.hash_mismatches({"common.py": "aa", "own_data.py": "xx", "client.py": "cc"}, remote) == \
        ["own_data.py", "client.py"]


def test_static_check_fails_when_filter_off_and_warns_when_far_off():
    ok, msg = dfx.static_check("A", {"static_filter": False, "static_source": "none"})
    assert not ok and "OFF" in msg
    ok, msg = dfx.static_check("A", {"static_filter": True, "static_source": "sidecar", "static_dropped": 360})
    assert ok and "WARNING" not in msg
    ok, msg = dfx.static_check("C", {"static_filter": True, "static_source": "sidecar", "static_dropped": 80})
    assert ok and "WARNING" in msg


def test_runner_pids_parses_single_and_list():
    one = json.dumps({"ProcessId": 5, "CommandLine": "python fl_own\\live_runner.py"})
    many = json.dumps([{"ProcessId": 5, "CommandLine": "python fl_own\\live_runner.py"},
                       {"ProcessId": 6, "CommandLine": "python other.py"},
                       {"ProcessId": 7, "CommandLine": None}])
    assert dfx.runner_pids(one) == [5]
    assert dfx.runner_pids(many) == [5]
    assert dfx.runner_pids("") == []


class FakeDeployer(dfx.Deployer):
    """Records every node command; answers like healthy new-code nodes."""

    def __init__(self, busy="", filter_on=True):
        super().__init__([dfx.Target("A", "u@a"), dfx.Target("B", "u@b")], "key", 8080)
        self.log, self.busy, self.filter_on = [], busy, filter_on

    def ssh(self, t, cmd, timeout=dfx.SSH_TIMEOUT):
        self.log.append((t.name, cmd))
        if "pgrep" in cmd:
            return self.busy
        if "sha256sum" in cmd:
            return "\n".join(f"{h}  {f}" for f, h in dfx.local_hashes().items())
        if "--help" in cmd:
            return "usage: client.py ... --train-layers {all,output}"
        if "load_own" in cmd:
            return json.dumps({"static_filter": self.filter_on, "static_source": "sidecar",
                               "static_dropped": dfx.EXPECTED_STATIC[t.name]})
        return '{"static": 1}'

    def scp(self, t, files, dest):
        self.log.append((t.name, f"scp {len(files)} -> {dest}"))

    def restart_runner(self):
        self.log.append(("PC", "restart runner"))
        return 1


def test_deploy_order_backs_up_before_copy_and_restarts_runner_last():
    d = FakeDeployer()
    msgs = dfx.deploy(d, "STAMP")
    cmds = [c for _, c in d.log]
    first_backup = next(i for i, c in enumerate(cmds) if c.startswith("cp -a"))
    first_copy = next(i for i, c in enumerate(cmds) if c.startswith("scp"))
    assert first_backup < first_copy
    assert d.log[-1] == ("PC", "restart runner")
    assert all(n != "PC" for n, _ in d.log[:-1])
    assert any("mark_static.py" in c for c in cmds)
    assert len(msgs) == 2 and all("filter ON" in m for m in msgs)


def test_deploy_stops_before_runner_when_filter_is_off():
    d = FakeDeployer(filter_on=False)
    with pytest.raises(dfx.StepFailed):
        dfx.deploy(d, "STAMP")
    assert ("PC", "restart runner") not in d.log


def test_preflight_refuses_a_busy_node(monkeypatch):
    monkeypatch.setattr(dfx, "port_in_use", lambda p: False)
    with pytest.raises(dfx.StepFailed, match="round client is running"):
        FakeDeployer(busy="123 python client.py own A").preflight()


def test_preflight_refuses_busy_port(monkeypatch):
    monkeypatch.setattr(dfx, "port_in_use", lambda p: True)
    with pytest.raises(dfx.StepFailed, match="port 8080"):
        FakeDeployer().preflight()


def test_plan_lists_every_node_and_never_starts_a_round():
    steps = dfx.plan([dfx.Target("A", "u@a")], "S")
    assert any("code.bak-S" in s for s in steps)
    assert steps[-1].startswith("Then: Gio presses Start round")
