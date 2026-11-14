"""
Seed the lab console for a hands-free demo: create (or sign in to) a demo
account and mint one claim code. Prints JSON {email, password, code} so
the run script can hand the code to the fake node.

The demo password is a fixed lab value, printed on purpose: this console
runs on 127.0.0.1 with its own throwaway database.
"""

from __future__ import annotations

import argparse
import json

import httpx

DEMO_EMAIL = "demo@argus-lab.example"
DEMO_PASSWORD = "argus-lab-demo"
DEMO_ORG = "ARGUS Lab Demo Site"


def main() -> None:
    ap = argparse.ArgumentParser(description="Seed the lab console with a demo account")
    ap.add_argument("--console", default="http://127.0.0.1:8150")
    ap.add_argument("--label", default="lab-node-1")
    args = ap.parse_args()
    with httpx.Client(base_url=args.console, timeout=10) as c:
        r = c.post("/api/signup", json={"org_name": DEMO_ORG, "email": DEMO_EMAIL,
                                        "password": DEMO_PASSWORD})
        if r.status_code == 409:
            r = c.post("/api/login", json={"email": DEMO_EMAIL, "password": DEMO_PASSWORD})
        r.raise_for_status()
        auth = {"Authorization": f"Bearer {r.json()['token']}"}
        code = c.post("/api/nodes/claim-codes", json={"label": args.label}, headers=auth)
        code.raise_for_status()
    print(json.dumps({"email": DEMO_EMAIL, "password": DEMO_PASSWORD,
                      "code": code.json()["code"]}))


if __name__ == "__main__":
    main()
