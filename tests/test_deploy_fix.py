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


def test_runner_pids_ignores_tests_and_other_scripts():
    rows = json.dumps([{"ProcessId": 1, "CommandLine": "python -m pytest tests/test_live_runner.py"},
                       {"ProcessId": 2, "CommandLine": "python fl_own/deploy_fix.py  # live_runner.py"},
                       {"ProcessId": 3, "CommandLine": "C:\\venv\\python.exe fl_own\\live_runner.py"},
                       {"ProcessId": 4, "CommandLine": '"C:\\py.exe" "fl_own\\live_runner.py"'}])
    assert dfx.runner_pids(rows) == [3, 4]


def test_ssh_timeout_becomes_step_failed(monkeypatch):
    def boom(*a, **k):
        raise dfx.subprocess.TimeoutExpired("ssh", 1)
    monkeypatch.setattr(dfx.subprocess, "run", boom)
    d = dfx.Deployer([dfx.Target("A", "u@a")], "key", 8080)
    with pytest.raises(dfx.StepFailed, match="did not finish"):
        d.ssh(d.targets[0], "true")
    with pytest.raises(dfx.StepFailed, match="did not finish"):
        d.scp(d.targets[0], [], "x")


def test_rollback_skips_nodes_without_backup_and_swaps_safely():
    class R(FakeDeployer):
        def ssh(self, t, cmd, timeout=dfx.SSH_TIMEOUT):
            self.log.append((t.name, cmd))
            return ("yes" if t.name == "A" else "no") if "echo yes" in cmd else ""
    d = R()
    d.rollback("S")
    restores = [(n, c) for n, c in d.log if "mv" in c]
    assert [n for n, _ in restores] == ["A"]
    c = restores[0][1]
    assert c.index("cp -a") < c.index("rm -rf ~/argus-fl/code &&") < c.index("mv")


def test_runner_failure_says_nodes_are_fine(monkeypatch, capsys):
    class F(FakeDeployer):
        def restart_runner(self):
            raise dfx.StepFailed("the runner did not start")
    monkeypatch.setattr(dfx, "targets_from_config", lambda: ([], "k", 8080))
    monkeypatch.setattr(dfx, "Deployer", lambda *a: F())
    monkeypatch.setattr(dfx, "port_in_use", lambda p: False)
    assert dfx.main(["--go"]) == 1
    out = capsys.readouterr().out
    assert "nodes are deployed and verified" in out and "--rollback" in out


def test_unexpected_error_still_prints_rollback(monkeypatch, capsys):
    class F(FakeDeployer):
        def mark_node(self, t):
            raise ValueError("bad json")
    monkeypatch.setattr(dfx, "targets_from_config", lambda: ([], "k", 8080))
    monkeypatch.setattr(dfx, "Deployer", lambda *a: F())
    monkeypatch.setattr(dfx, "port_in_use", lambda p: False)
    assert dfx.main(["--go"]) == 1
    assert "Rollback for the nodes: python fl_own/deploy_fix.py --rollback" in capsys.readouterr().out


def _ps_rows(pids):
    return json.dumps([{"ProcessId": p, "CommandLine": "python fl_own\\live_runner.py"} for p in pids])


def _restart_with(monkeypatch, listings):
    """Run restart_runner against a scripted sequence of process listings."""
    seq, stops, popens = iter(listings), [], []
    last = [listings[-1]]

    def fake_ps(cmd):
        if cmd.startswith("try { Stop-Process"):
            stops.append(cmd)
            return ""
        last[0] = next(seq, last[0])
        return last[0]
    monkeypatch.setattr(dfx, "powershell", fake_ps)
    monkeypatch.setattr(dfx, "port_in_use", lambda p: False)
    monkeypatch.setattr(dfx.time, "sleep", lambda s: None)
    monkeypatch.setattr(dfx.subprocess, "Popen", lambda *a, **k: popens.append(a))
    pid = dfx.Deployer([], "k", 8080).restart_runner()
    return pid, stops, popens


def test_restart_lets_the_console_relaunch_and_starts_no_second_runner(monkeypatch):
    # old launcher 5 + child 6 -> both gone -> console brings back 9 + 10
    pid, stops, popens = _restart_with(monkeypatch, [_ps_rows([5, 6]), _ps_rows([]), _ps_rows([9, 10]),
                                                     _ps_rows([9, 10])])
    assert pid == 9 and len(stops) == 2 and popens == []


def test_restart_starts_runner_window_when_no_supervisor(monkeypatch):
    monkeypatch.setattr(dfx, "SUPERVISOR_WAIT_S", 0)
    pid, _, popens = _restart_with(monkeypatch, [_ps_rows([5]), _ps_rows([]), _ps_rows([]), _ps_rows([7]),
                                                 _ps_rows([7])])
    assert pid == 7 and len(popens) == 1


def test_plan_lists_every_node_and_never_starts_a_round():
    steps = dfx.plan([dfx.Target("A", "u@a")], "S")
    assert any("code.bak-S" in s for s in steps)
    assert steps[-1].startswith("Then: Gio presses Start round")
