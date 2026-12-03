"""Pure parts of fl_own/find_nodes.py (no network)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fl_own"))

import find_nodes as fn  # noqa: E402

HOME_CFG = {
    "_comment": "keep me",
    "console_url": "http://10.0.0.139:3004/api/fl/live/runner",
    "flower_server": "10.0.0.99:8080",
    "nodes": {"A": "admin@10.0.0.140", "B": "admin@10.0.0.128", "C": "argus3@10.0.0.139"},
}


def test_scan_targets_cover_the_local_24_without_self():
    hosts = fn.scan_targets("172.20.10.4")
    assert "172.20.10.1" in hosts and "172.20.10.254" in hosts
    assert "172.20.10.4" not in hosts
    assert len(hosts) == 253


def test_node_key_from_reported_name():
    assert fn.node_key("Node A") == "A"
    assert fn.node_key("node c") == "C"
    assert fn.node_key("Garage") is None
    assert fn.node_key(None) is None


def test_updated_config_changes_only_addresses_and_does_not_mutate():
    found = {"A": "172.20.10.2", "B": "172.20.10.3", "C": "172.20.10.5"}
    new = fn.updated_config(HOME_CFG, found, "172.20.10.4")
    assert new["console_url"] == "http://172.20.10.5:3004/api/fl/live/runner"
    assert new["flower_server"] == "172.20.10.4:8080"
    assert new["nodes"] == {"A": "admin@172.20.10.2", "B": "admin@172.20.10.3", "C": "argus3@172.20.10.5"}
    assert new["_comment"] == "keep me"
    assert HOME_CFG["nodes"]["A"] == "admin@10.0.0.140"  # original untouched


def test_updated_config_keeps_missing_nodes_as_they_were():
    new = fn.updated_config(HOME_CFG, {"A": "192.168.43.10"}, "192.168.43.20")
    assert new["nodes"]["A"] == "admin@192.168.43.10"
    assert new["nodes"]["B"] == "admin@10.0.0.128"
    assert new["console_url"] == HOME_CFG["console_url"]  # C not found: console left alone


def test_shipped_keys_returns_only_that_nodes_keys(tmp_path):
    f = tmp_path / "keys.txt"
    f.write_text("# header\nA ssh-ed25519 AAAAKA\nB ssh-ed25519 AAAAKB\nA ecdsa-sha2-nistp256 AAAAEA\n")
    assert fn.shipped_keys("A", f) == {("ssh-ed25519", "AAAAKA"), ("ecdsa-sha2-nistp256", "AAAAEA")}
    assert fn.shipped_keys("C", f) == set()
    assert fn.shipped_keys("A", tmp_path / "missing.txt") == set()


def test_shipped_keys_ignores_a_bom(tmp_path):
    f = tmp_path / "keys.txt"
    f.write_bytes("A ssh-ed25519 AAAAKA\n".encode("utf-8-sig"))
    assert fn.shipped_keys("A", f) == {("ssh-ed25519", "AAAAKA")}


def test_node_key_rejects_non_strings():
    assert fn.node_key(["Node A"]) is None
    assert fn.node_key(7) is None


def test_append_known_host_never_glues_lines(tmp_path, monkeypatch):
    kh = tmp_path / ".ssh" / "known_hosts"
    kh.parent.mkdir()
    kh.write_bytes(b"10.0.0.5 ssh-ed25519 OLD")  # no trailing newline
    monkeypatch.setattr(fn, "KNOWN_HOSTS", kh)
    fn.append_known_host("172.20.10.2", {("ssh-ed25519", "NEW")})
    assert kh.read_bytes() == b"10.0.0.5 ssh-ed25519 OLD\n172.20.10.2 ssh-ed25519 NEW\n"


def test_trust_refuses_a_different_key_and_writes_nothing(tmp_path, monkeypatch):
    kh = tmp_path / "known_hosts"
    kh.write_text("")
    keys = tmp_path / "keys.txt"
    keys.write_text("A ssh-ed25519 REAL\n")
    monkeypatch.setattr(fn, "KNOWN_HOSTS", kh)
    monkeypatch.setattr(fn, "HOST_KEYS_FILE", keys)
    monkeypatch.setattr(fn, "known_keys_for", lambda hosts: set())
    monkeypatch.setattr(fn, "run", lambda cmd, timeout=20: fn.subprocess.CompletedProcess(cmd, 0, "1.2.3.4 ssh-ed25519 FAKE\n", ""))
    assert fn.trust_host_key("A", "1.2.3.4", []).startswith("KEY MISMATCH")
    assert kh.read_text() == ""


def test_trust_adds_a_matching_key(tmp_path, monkeypatch):
    kh = tmp_path / "known_hosts"
    keys = tmp_path / "keys.txt"
    keys.write_text("A ssh-ed25519 REAL\n")
    monkeypatch.setattr(fn, "KNOWN_HOSTS", kh)
    monkeypatch.setattr(fn, "HOST_KEYS_FILE", keys)
    monkeypatch.setattr(fn, "known_keys_for", lambda hosts: set())
    monkeypatch.setattr(fn, "run", lambda cmd, timeout=20: fn.subprocess.CompletedProcess(cmd, 0, "1.2.3.4 ssh-ed25519 REAL\n", ""))
    assert fn.trust_host_key("A", "1.2.3.4", []) == fn.ADDED
    assert kh.read_text() == "1.2.3.4 ssh-ed25519 REAL\n"


def test_missing_tool_is_a_failed_result_not_a_crash():
    r = fn.run(["definitely-not-a-real-tool-xyz"])
    assert r.returncode == 255


def test_key_blobs_parses_known_hosts_and_keyscan_lines():
    text = "# comment\n|1|abc=|def= ssh-ed25519 AAAAKEY1\n10.0.0.5 ssh-ed25519 AAAAKEY2 extra\n\n"
    assert fn.key_blobs(text) == {("ssh-ed25519", "AAAAKEY1"), ("ssh-ed25519", "AAAAKEY2")}
