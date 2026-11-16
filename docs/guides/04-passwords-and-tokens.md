# 04. Passwords, logins and tokens

ARGUS has several separate secrets. Mixing them up is the most common
sign-in problem: **the dashboard login is not the Pi password, and neither
is the node app login.**

This guide says where each one lives and how to set or reset it. It never
contains the values. Keep the values in KeePassXC, never in Dropbox notes,
chat or git. When you type a password into a command, use the prompt the
command gives you rather than putting it on the command line.

## At a glance

| # | Secret | Used for | Lives in |
|---|---|---|---|
| 1 | Dashboard login | Signing in to the console at :3004 | `DASHBOARD_USER` / `DASHBOARD_PASSWORD` in `C:\Users\colab\Documents\argus-dashboard\.env.local` |
| 1b | Dashboard session secret | Signs the console's session cookie | `DASHBOARD_SESSION_SECRET` in the same `.env.local` |
| 2 | Pi user password | Local login and `sudo` on each Pi (users `viccia`, `argus3`) | The Pi's OS |
| 3 | Node app login (ARGUS admin) | The node's own API/dashboard when `AUTH_REQUIRED=true` | Hashed in the node's database `~/argus/data/database.db`. The console's copy: `ARGUS_NODE_USER` / `ARGUS_NODE_PASSWORD` / `ARGUS_NODE_CREDS` in `.env.local` |
| 3b | Node signing key | Signs node login tokens | `SECRET_KEY` in the node's `deploy/node.env` |
| 4 | SSH key | PC to node shell, round script | `C:\Users\colab\.ssh\id_ed25519_argus` (private, PC only); public half in each node's `~/.ssh/authorized_keys` |
| 5 | Cloud Connect token | Nodes uploading clips to the events server | Server: `ARGUS_EVENTS_TOKEN` or `%USERPROFILE%\.argus\events_token`; nodes: `CLOUD_TOKEN` in `deploy/node.env` |
| 6 | Central aggregator token | Only for the docker `central_server` stack | `ARGUS_AUTH_TOKEN` environment variable when starting it |
| 7 | Raspberry Pi Connect account | Remote shell in the browser | Gio's Raspberry Pi ID (connect.raspberrypi.com) |

## 1. Dashboard login

There is **one** dashboard login for the whole console, for every node.

**Where:** `C:\Users\colab\Documents\argus-dashboard\.env.local`, the lines
`DASHBOARD_USER=` and `DASHBOARD_PASSWORD=` (lines 11 and 12 today).

**Set or reset it:**
1. Open `.env.local` in VS Code.
2. Change the value after `DASHBOARD_PASSWORD=` (and `DASHBOARD_USER=` if you
   want a new name). Save.
3. Restart the console ([guide 03](03-dashboard-and-nodes.md#2-start-the-console)).
4. Sign in at http://localhost:3004 with the new login.

**Session secret:** `DASHBOARD_SESSION_SECRET` must be 32 or more random
characters, or sign-in refuses to work. Make a new one with:
```powershell
node -e "console.log(require('crypto').randomBytes(32).toString('hex'))"
```
Changing it signs everyone out.

After a burst of wrong passwords the console says "Too many failed attempts.
Wait a few minutes." Wait, then try again.

`.env.local` is git-ignored. Check before any commit: `git check-ignore .env.local`
must print `.env.local`.

## 2. Pi user password

The login for the Pi itself (users `viccia` on A and B, `argus3` on C). Set
when the card was flashed in Raspberry Pi Imager.

**Change it** (signed in as that user, over SSH or Pi Connect; no sudo needed):
```bash
passwd
```
It asks for the current one, then the new one twice.

**Forgot it:** SSH with the key still works (the nodes allow key login).
`sudo passwd <user>` resets it, but `sudo` itself asks for that same password
unless the user has passwordless sudo, so the real fallback is to reflash
([guide 01](01-node-setup.md)). On **Node B** sudo is broken, so only
`passwd` (own user, knowing the current one) works.

## 3. Node app login (ARGUS admin)

Each node has its own user accounts in its database, used only when
`AUTH_REQUIRED=true` in `deploy/node.env`. **Today all three nodes run with
`AUTH_REQUIRED=false`**, so the node logins are not checked.

**First admin:** on the very first start, ARGUS creates the user `admin`.
If `ARGUS_ADMIN_PASSWORD` is set in `node.env`, that becomes the password.
If not, ARGUS makes a random one and prints it **once** in the app log
(`~/argus-node.log` on B, `/tmp/argus-c310.log` on A,
`journalctl -u argus-node` on C). Remove `ARGUS_ADMIN_PASSWORD` from
`node.env` after the first start.

**Set or reset a node login** (on the node):
```bash
cd ~/argus && source .venv/bin/activate
python scripts/set_password.py                     # admin
python scripts/set_password.py --user <name>       # another user
python scripts/set_password.py --create --user <name> --role admin   # new user
```
It prompts for the password twice and prints `[OK]` or `[FAIL]`. Minimum 8
characters; use **12 or more** before any showcase. No restart needed.

**Tell the console:** if the node has auth on, the console signs in for you
with `ARGUS_NODE_USER` / `ARGUS_NODE_PASSWORD` from `.env.local`. If one node
has a different login, add (one line, comma separated):
```
ARGUS_NODE_CREDS=Node B=<user>:<password>,Node C=<user>:<password>
```
Restart the console after changing it. A wrong value shows "sign-in rejected"
on that node's card.

**Before turning auth on (any tunnel or showcase):**
1. Merge the Gate B security fixes (`fix/gate-b`); they are not in `9d3c92f`.
2. Set a real `SECRET_KEY` in `node.env` (the code default is a placeholder):
   `python3 -c "import secrets; print(secrets.token_urlsafe(48))"`
3. Set `AUTH_REQUIRED=true`, give admin a 12+ character password, restart.
4. Known gap: the thermal routes are not on the auth allowlist yet.

## 4. SSH key

- Private key: `C:\Users\colab\.ssh\id_ed25519_argus` (no passphrase, so the
  round script can run unattended). Keep it on this PC only.
- Use it: `ssh -i /c/Users/colab/.ssh/id_ed25519_argus <user>@<node-ip>`
- **Add the key to a node:** in Imager when flashing (guide 01), or through
  the Pi Connect shell:
  ```bash
  mkdir -p ~/.ssh && echo '<contents of id_ed25519_argus.pub>' >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys
  ```
- **Remove access:** delete that key's line from `~/.ssh/authorized_keys` on
  the node.
- **Lost or leaked:** make a new key
  (`ssh-keygen -t ed25519 -f C:\Users\colab\.ssh\id_ed25519_argus`), add the
  new public key to each node, remove the old line. The round script reads the
  key path from its `K=` line.

## 5. Cloud Connect token

One shared token between the events server and the nodes.

- **Server side:** `ARGUS_EVENTS_TOKEN` environment variable, or the file
  `%USERPROFILE%\.argus\events_token` on the machine running
  `events_server.py` (the laptop).
- **Node side:** `CLOUD_TOKEN=` in each node's `deploy/node.env` (mode 600).
- **Rotate:** make a new value
  (`python -c "import secrets; print(secrets.token_urlsafe(32))"`), write it
  into the server's token file, restart the server, then put the same value in
  `CLOUD_TOKEN` on every node and restart ARGUS on each.

## 6. Central aggregator token (docker stack only)

Only if you run `central_server/docker-compose.yml`: start it with
`ARGUS_AUTH_TOKEN=<value> docker compose up -d`. Not used by today's
rounds. (verify)

## 7. Pi Connect

Gio's Raspberry Pi ID at https://connect.raspberrypi.com. Nodes appear as
`VICCIA` (A), `argus-b` (B), `argusnode3` (C). Reset it through the Raspberry
Pi ID website.

## If it breaks

| Symptom | Fix |
|---|---|
| Console rejects the right password | You may be typing the Pi or node password. Use the one in `DASHBOARD_PASSWORD`. Restart the console after editing `.env.local` |
| "Too many failed attempts" | Wait a few minutes |
| Console says sign-in not set up | `DASHBOARD_PASSWORD` or a 32+ character `DASHBOARD_SESSION_SECRET` is missing |
| Node card "sign-in rejected" | The node has auth on; reset its login with `set_password.py` and match `.env.local` |
| Lost the generated node admin password | Run `set_password.py` on the node |
| SSH asks for a password | The key is not on that node, or you didn't pass `-i` with the full path |
