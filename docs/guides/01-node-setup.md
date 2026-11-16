# 01. Node setup from a fresh card

How to build an ARGUS camera node from a blank microSD card until it streams
in the console. About 1 hour, mostly waiting (Python packages take ~15 min).

Gio's standing rule for broken nodes: don't try to save old node data or keys.
Reflash fresh and move fast.

## What you need

| Part | What the current nodes use |
|---|---|
| Computer | Raspberry Pi 5 |
| Card | 32 GB or bigger. Use a **high-endurance** card (SanDisk High Endurance, Samsung PRO Endurance) from a real store. Node B's no-name card failed twice. A USB SSD is better still (verify). |
| Accelerator | Raspberry Pi AI HAT+ 2 with a **Hailo-10H** (all three nodes) |
| Camera | Camera Module 3 (sensor `imx708`, ribbon cable) on B and C; Logitech C310 USB webcam on A |
| Case | The **V2 enclosure** (final design). The old V01 case runs too hot (Node B hit 82.6 C). |
| Power | Official 27 W USB-C Pi 5 supply |

## 1. Flash the card (on the PC)

1. Install Raspberry Pi Imager if it isn't there (PowerShell as admin):
   ```powershell
   winget install RaspberryPi.RaspberryPiImager
   ```
2. Put the card in the reader and open **Raspberry Pi Imager**.
3. **Choose Device:** Raspberry Pi 5.
4. **Choose OS:** Raspberry Pi OS (other) > **Raspberry Pi OS Lite (64-bit)**.
   It must be **Trixie (Debian 13)**: the Hailo-10H packages only support
   Trixie. A verified Trixie Lite image is also saved at
   `C:\Users\colab\argus-flash\2026-10-06-raspios-trixie-arm64-lite.img`
   (use **Use custom** to pick it).
5. **Choose Storage:** the card. Check the size matches the card, so you
   don't erase the wrong disk.
6. When it asks **Use OS customisation?** click **Edit settings**:
   - Hostname: e.g. `argus-d` (each node needs its own).
   - Username and password: the Pi user. Current nodes use `viccia` (A, B)
     and `argus3` (C). Pick the password yourself and store it in KeePassXC
     ([guide 04](04-passwords-and-tokens.md#2-pi-user-password)).
   - Wireless LAN: the Wi-Fi name and password, country **US**.
   - Locale: America/New_York, keyboard us.
   - **Services** tab: Enable SSH, **Allow public-key authentication only**,
     and paste the contents of `C:\Users\colab\.ssh\id_ed25519_argus.pub`.
7. Click **Save**, **Yes**, then **Yes** to erase. Imager writes and verifies
   (5 to 10 minutes).

You should see "Write Successful". Eject the card.

> Alternative: `C:\Users\colab\argus-flash\kit\Configure-ArgusCard.ps1`
> writes Wi-Fi, hotspot and a first-boot script that installs ARGUS on its
> own. It has never been run on a real Pi. **(verify)** before relying on it.

## 2. First boot

1. Fit the HAT, camera and card, close the case, plug in power.
2. Wait 2 to 3 minutes. The green LED flickers while it boots.
3. Find its IP ([guide 02](02-wifi-and-network.md#3-find-a-nodes-ip)).
4. From Git Bash on the PC:
   ```bash
   ssh -i /c/Users/colab/.ssh/id_ed25519_argus <user>@<new-ip>
   ```
   Use the full key path: in Git Bash on this PC `~` is
   `AppData\Roaming\SPB_Data`, not `C:\Users\colab`.
5. Update the OS:
   ```bash
   sudo apt update && sudo apt full-upgrade -y
   ```

## 3. Hailo driver

First check the HAT is seen on the PCIe bus:
```bash
lspci | grep -i hailo
```
You should see a Hailo line. If it is blank, power off and reseat the HAT and
its PCIe ribbon.

### Hailo-10H (AI HAT+ 2): what all three nodes use
```bash
sudo apt install -y dkms hailo-h10-all
sudo reboot
```
After the reboot, SSH back in and check:
```bash
ls /dev/hailo0                      # must exist
lsmod | grep hailo1x_pci            # driver loaded
dpkg -l | grep hailo-h10-all        # 5.1.1 on the current nodes
hailortcli fw-control identify      # prints Hailo-10H firmware info
python3 -c "import hailo_platform; print('hailo OK')"
```

### Hailo-8 / Hailo-8L (older AI HAT+ / AI Kit): (verify)
These use a different package: `sudo apt install -y hailo-all` (not
`hailo-h10-all`; never install both). ARGUS's Hailo runtime
(`src/detection/hailo_runtime.py`) has only been run on the Hailo-10H, and it
loads models from `models/hailo10h/`. A Hailo-8 node needs an HEF compiled
for Hailo-8 and has not been tested. If unsure, use a Hailo-10H.

## 4. Camera

### Camera Module 3 (ribbon, B and C)
```bash
sudo apt install -y python3-picamera2
rpicam-hello --list-cameras
```
You should see `0 : imx708 [4608x2592 ...]`. If it says no cameras, open the
boot config:
```bash
sudo nano /boot/firmware/config.txt
```
and make sure these lines are there (this is what Node C uses):
```
camera_auto_detect=0
dtoverlay=imx708,cam0
```
Save, `sudo reboot`, and list cameras again. Still nothing: power off and
reseat the ribbon (contacts face the right way, not folded under the HAT).

### USB webcam (A, Logitech C310)
```bash
sudo apt install -y v4l-utils
v4l2-ctl --list-devices
```
You should see the webcam with `/dev/video0`. You will set
`CAMERA_SOURCE=/dev/video0` in step 7. ARGUS asks USB cameras for MJPG, which
is what makes the C310 usable. The C310 tops out around 15 FPS at 640x480.

## 5. ARGUS code and Python packages

```bash
sudo apt install -y git python3-venv python3-pip ffmpeg v4l-utils
git clone -b deploy/demo-2026-11-13 https://github.com/Gvictome/argus.git ~/argus
cd ~/argus && git log -1 --oneline        # expect 9d3c92f fix(camera): request MJPG ...
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements.txt           # ~15 min
python -c "import hailo_platform, cv2, fastapi, torch, flwr, ultralytics; print('imports OK')"
```
`--system-site-packages` is required: it lets the venv see the Hailo and
picamera2 Python packages that apt installed.

**Safer pins:** if imports fail or versions drift, copy Node C's exact
versions (this is how Node B was rebuilt). From Git Bash on the PC:
```bash
K=/c/Users/colab/.ssh/id_ed25519_argus
ssh -i $K argus3@<C-ip> '~/argus/.venv/bin/pip freeze' | grep -v -i nvidia > /tmp/req-from-C.txt
scp -i $K /tmp/req-from-C.txt <user>@<new-ip>:/tmp/
ssh -i $K <user>@<new-ip> 'cd ~/argus && .venv/bin/pip install -r /tmp/req-from-C.txt'
```
(Node C runs torch 2.15.0+cpu, numpy 2.5.4.) If pip can't find the `+cpu`
torch build, add `--extra-index-url https://download.pytorch.org/whl/cpu` (verify).

## 6. Models (not in git)

Copy the Hailo YOLO model and the threat model from Node C (Git Bash on the PC):
```bash
K=/c/Users/colab/.ssh/id_ed25519_argus
ssh -i $K <user>@<new-ip> 'mkdir -p ~/argus/models/hailo10h'
scp -3 -i $K argus3@<C-ip>:argus/models/hailo10h/yolov8m_v1.hef <user>@<new-ip>:argus/models/hailo10h/
scp -3 -i $K argus3@<C-ip>:argus/models/threat-yolo11s.pt     <user>@<new-ip>:argus/models/
ssh -i $K <user>@<new-ip> 'sha256sum ~/argus/models/hailo10h/yolov8m_v1.hef'
```
The checksum must start with `31f21a04`. ARGUS picks the newest
`models/hailo10h/<OBJECT_MODEL>_v*.hef`, so with `OBJECT_MODEL=yolov8m` it
loads `yolov8m_v1.hef`.

## 7. node.env (the node's settings)

```bash
cd ~/argus
cp deploy/node.env.example deploy/node.env
chmod 600 deploy/node.env
nano deploy/node.env
```
Set these (values the live nodes use on 2026-11-15):

| Key | Value | Why |
|---|---|---|
| `NODE_NAME` | `Node D` (unique per node) | The aggregator and console tell nodes apart by it |
| `CAMERA_ZONE` | e.g. `Front door` | Shown on events |
| `CAMERA_SOURCE` | `/dev/video0` for a USB webcam; leave out for Camera Module 3 | Picks the camera |
| `HAILO_ENABLED` | `true` (default) | `false` forces CPU |
| `OBJECT_MODEL` | `yolov8m` | Matches the HEF in step 6 |
| `THREAT_ENABLED` | `true` | Threat stage on (costs FPS when there is motion) |
| `AUTH_REQUIRED` | `false` today (LAN only); `true` before any tunnel | See [guide 04](04-passwords-and-tokens.md) |
| `FL_ENABLED` | `false` | Rounds are started by hand ([guide 06](06-federated-round.md)) |
| `FL_HUMAN_ONLY` | `true` | Train on human labels only |
| `FL_MIN_SAMPLES` | `20` | Minimum labels for the node's own scheduler (the round script sends its own minimum) |
| `RECORD_EVENTS` / `RECORD_P1_ONLY` | `true` / `true` | Keep clips for priority-1 events only |
| `RECORD_MAX_GB` | `1` | Clip cap, protects the card |
| `RECORD_MIN_FREE_GB` | `3` | No new clip below this free space |
| `CLOUD_QUEUE_MAX_MB` | `500` | Upload queue cap |
| `THERMAL_ENCLOSURE` | e.g. `V2 enclosure, fan on` | Written into every thermal log row |
| `CLOUD_URL`, `CLOUD_TOKEN` | only if you use Cloud Connect ([guide 03](03-dashboard-and-nodes.md#6-cloud-connect-optional)) | Leave out otherwise |

The example file also has `FL_SERVER_URL` / `FL_CENTRAL_API` pointing at an
old PC address. They are unused when rounds are run by the script (it passes
the aggregator address itself). Every key is documented in
`docs/reference/08-configuration.md`.

## 8. Autostart

Pick **one** way.

### Option 1: systemd service (Node C does this; needs working sudo)
The unit assumes user `viccia` and `/home/viccia/argus`. For another user,
change `User`, `WorkingDirectory`, `EnvironmentFile` and `ExecStart` together.
```bash
cd ~/argus
sed "s#/home/viccia#$HOME#g; s#User=viccia#User=$USER#" deploy/argus-node.service | sudo tee /etc/systemd/system/argus-node.service >/dev/null
sudo systemctl daemon-reload
sudo systemctl enable --now argus-node
systemctl is-active argus-node          # active
```

### Option 2: user crontab (Nodes A and B do this; no sudo needed)
1. Create `~/start-argus.sh` (this is the script on A and B; it is not in git):
   ```bash
   cat > ~/start-argus.sh <<'EOF'
   #!/usr/bin/env bash
   # Start ARGUS by hand. Reads deploy/node.env like systemd's EnvironmentFile.
   cd ~/argus
   pkill -u "$USER" -f "python main.py"; sleep 5
   while IFS= read -r line; do
     [[ "$line" =~ ^[[:space:]]*# || ! "$line" =~ = ]] && continue
     k="${line%%=*}"; v="${line#*=}"; [[ "$k" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] && export "$k=$v"
   done < deploy/node.env
   setsid nohup bash scripts/run_node.sh > ~/argus-node.log 2>&1 < /dev/null &
   echo started
   EOF
   chmod +x ~/start-argus.sh
   ```
2. Install the boot guard and the daily compaction scripts (they live on
   branch `chore/node-compaction`):
   ```bash
   cd ~/argus && git fetch origin chore/node-compaction
   mkdir -p ~/bin
   for f in argus-boot.sh argus-compact.sh argus-retention.py; do
     git show origin/chore/node-compaction:deploy/compact/$f > ~/bin/$f
   done
   chmod +x ~/bin/*
   ```
3. Add the crontab lines (`crontab -e`, paste at the end):
   ```
   30 3 * * * $HOME/bin/argus-compact.sh >/dev/null 2>&1  # ARGUS daily compaction
   @reboot sleep 90 && $HOME/bin/argus-compact.sh >/dev/null 2>&1  # ARGUS compaction at boot
   @reboot sleep 30 && $HOME/bin/argus-boot.sh >> $HOME/argus-boot.log 2>&1  # ARGUS autostart
   ```
   With Option 1, install only `argus-compact.sh` and `argus-retention.py`
   and add only the first two lines.
4. Start it now: `~/start-argus.sh`

`argus-boot.sh` only starts ARGUS if it is not already running, so it never
starts a second copy.

## 9. Copy the FL training fix (until it is merged)

The class-weighted loss used in the 11-15 round is an uncommitted edit on
A, B and C (`src/federated/head.py`, backup `head.py.bak-20261115`). Copy it
to the new node, then restart ARGUS:
```bash
K=/c/Users/colab/.ssh/id_ed25519_argus
scp -3 -i $K argus3@<C-ip>:argus/src/federated/head.py <user>@<new-ip>:argus/src/federated/head.py
```
Skip this once the fix is committed to the deploy branch.

## 10. Check it streams

On the Pi:
```bash
sleep 20; curl -s localhost:8000/api/status | head -c 300; echo
```
You should see `"accelerator":"Hailo-10H"`, your `"node"` name, and `"fps"`
above 0. Camera Module 3 nodes reach about 30 FPS with nothing moving, the
C310 node about 15. With motion in view and the threat stage on, it can drop
to 2 to 4 FPS; that is expected.

On the PC, open `http://<new-ip>:8000/api/camera/stream` in a browser. You
should see live video. Then add the node to the console
([guide 03](03-dashboard-and-nodes.md#4-add-or-change-a-node)).

## If it breaks

| Symptom | Fix |
|---|---|
| `lspci` shows no Hailo | Power off, reseat the HAT and ribbon |
| `/dev/hailo0` missing after install | Reboot once more; check `dmesg \| grep -i hailo`; make sure it is Trixie (`grep PRETTY /etc/os-release`) |
| `"accelerator"` is not Hailo-10H | `HAILO_ENABLED` is false, `models/hailo10h/yolov8m_v1.hef` is missing, or the venv was made without `--system-site-packages` |
| `rpicam-hello` finds no camera | Step 4 config lines; reseat the ribbon. `sudo dmesg \| grep -i imx` showing nothing = hardware |
| `Illegal instruction` or `IndentationError` inside `.venv` | The card is corrupting files. Replace the card (this is what happened to Node B) |
| Port 8000 already in use | An old copy is still running: `pkill -u $USER -f "python main.py"`, then start again |
| Where is the app log? | `~/argus-node.log` (Option 2) or `journalctl -u argus-node -n 50` (Option 1) |
