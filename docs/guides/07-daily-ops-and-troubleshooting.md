# 07. Daily ops and troubleshooting

## How each node is run (checked 2026-11-16)

| | Node A | Node B | Node C |
|---|---|---|---|
| Pi Connect name / user | `VICCIA` / `viccia` | `argus-b` / `viccia` | `argusnode3` / `argus3` |
| Network | Ethernet | Wi-Fi | Wi-Fi |
| Camera | USB C310 (`/dev/video0`) | Camera Module 3 | Camera Module 3 |
| Accelerator | Hailo-10H, ~15 FPS idle (webcam limit) | Hailo-10H, ~30 FPS idle | Hailo-10H, ~30 FPS idle |
| Autostart | crontab `@reboot` > `~/bin/argus-boot.sh` > `~/start-argus.sh` (worked after the 11-15 reboot) | Same crontab, but **unreliable** (failing card) | systemd `argus-node.service` (enabled) |
| Start / restart by hand | `~/start-argus.sh` | `~/start-argus.sh` | `sudo systemctl restart argus-node` |
| App log | `/tmp/argus-c310.log` (lost on reboot) | `~/argus-node.log` | `journalctl -u argus-node` |
| sudo | asks for the Pi password | **broken** | asks for the Pi password |
| Enclosure | moving to V2 on 11-16 | V01 (runs hot), moving to V2 on 11-16 | V2 |

FPS drops to about 2 to 4 while there is motion in view and the threat stage
is on. That is expected; idle FPS is the number to compare.

SSH from Git Bash on the PC (full key path, every time):
```bash
K=/c/Users/colab/.ssh/id_ed25519_argus
ssh -i $K viccia@<A-ip>      # A
ssh -i $K viccia@<B-ip>      # B
ssh -i $K argus3@<C-ip>      # C
```

## 1. Health check (read-only, any time)

On the PC, for all three:
```bash
for ip in <A-ip> <B-ip> <C-ip>; do echo "$ip $(curl -s -m 5 http://$ip:8000/api/status | head -c 160)"; done
```
On a node:
```bash
vcgencmd measure_temp; vcgencmd get_throttled    # want under 80 C, throttled=0x0
df -h /                                           # disk use
tail -3 ~/argus-compact.log                       # last clean-ups
pgrep -af "python main.py"                        # ARGUS running?
cd ~/argus && ./scripts/node_status.sh --once     # one line: fps, tracks, events
```

## 2. Clean shutdown (protects the SD card)

Never pull the power while a node is running. That, plus a nearly full card,
is what killed Node B's first card.

**A and C:**
```bash
sudo shutdown -h now
```
Wait until the green LED stops flickering (10 to 20 s), **then** unplug.
Restart instead: `sudo reboot`.

**B (no sudo):**
1. Stop ARGUS first: `pkill -u viccia -f "python main.py"`, wait 10 s.
2. Press the Pi 5's **power button once** (a short press asks for a clean
   shutdown).
3. Wait for the green LED to stop, then unplug.

Frozen node, SSH not answering: short-press the power button. Hold it about
5 s only as a last resort.

## 3. Restart ARGUS on a node

Needed after editing `deploy/node.env` or `head.py`, or if the app hangs.

**A and B:**
```bash
~/start-argus.sh       # stops the running copy, waits 5 s, starts a new one
```
**C:**
```bash
sudo systemctl restart argus-node
```
Without the sudo password on C: `pkill -9 -u argus3 -f "python main.py"`.
systemd sees the crash and starts it again in about 10 s (this is how C was
restarted on 11-14).

Check it came back (about 20 s): `curl -s localhost:8000/api/status | head -c 200`

## 4. SD card care and disk space

What protects the cards now:
- **Daily compaction** at 03:30 and 90 s after boot (user crontab on A, B, C):
  `~/bin/argus-compact.sh`. It clears the pip cache, runs
  `~/bin/argus-retention.py`, VACUUMs the database when useful, and writes one
  line to `~/argus-compact.log`.
- **Retention:** deletes event clips, upload-queue items and **unlabelled**
  snapshots older than 2 days. At 50% disk or more it deletes oldest first
  down to 40%. It never touches `data/training`, database rows, labelled
  files or 11-09 files.
- `RECORD_MAX_GB=1` and `CLOUD_QUEUE_MAX_MB=500` in node.env cap clips and the
  upload queue.

Do by hand:
```bash
df -h /                                     # keep it under ~60%
python3 ~/bin/argus-retention.py --dry-run  # shows what it would delete
~/bin/argus-compact.sh                      # run a clean-up now
```
Disk on 11-16: A 31%, B 46%, C 59%. C's log line "WARNING disk still 54.8%
after retention" only means it is above the 50% target.

Buy **high-endurance** cards (SanDisk High Endurance, Samsung PRO Endurance)
from a real store. Unlabelled snapshots older than 2 days are deleted, so
label new events within 2 days.

## 5. Node B workaround

Node B's SD card is failing: ext4 checksum errors, a corrupted
`/etc/sudoers` (so **no sudo, no systemd**), and it silently corrupted its
first Python venv. It runs on a rebuilt venv.

Until the card is replaced:
- **Avoid reboots.** If it does reboot, wait 3 minutes, then check it
  answers. If not, start it by hand:
  ```bash
  ssh -i /c/Users/colab/.ssh/id_ed25519_argus viccia@<B-ip> '~/start-argus.sh'
  ```
  Check: `tail -20 ~/argus-node.log` and `tail ~/argus-boot.log` on B.
- Shut it down with the power button (section 2), never by pulling power.
- Don't copy files *from* B to other nodes (they may be corrupt).
- It can't change Wi-Fi or install packages (no sudo).

**The real fix (after the V2 move):** a new high-endurance card, then
[guide 01](01-node-setup.md) from scratch. Node B's labels live only on its
card; ask Gio whether to copy `~/argus/data/training/samples.jsonl` off first
or label again after the rebuild.

## 6. Thermals and enclosures

- Pi 5 limits: the clock drops at **80 C**, hard throttle at **85 C**.
- Console **Thermal** page (`/dashboard/thermal`) shows each node's
  temperature and throttle flags over time. The node also logs to
  `~/argus/data/thermal/thermal-YYYY-MM-DD.csv`.
- On the node: `vcgencmd measure_temp` and `vcgencmd get_throttled`.
  `0x0` = fine. Anything else (e.g. B's `0xe0000` on 11-16) means it hit a
  temperature or throttle limit since boot.
- 11-15 results (2-hour window): **C in the V2 enclosure max 70 C, pass.
  A max 53.5 C, pass. B in the V01 case max 82.6 C, throttled 3 times,
  fail.** B read 79.6 C on 11-16.
- **V2 enclosure** is the final design. A and B move into V2 on 11-16. After
  moving a node:
  1. Update `THERMAL_ENCLOSURE=` in its `deploy/node.env` (e.g.
     `V2 enclosure, fan on`) and restart ARGUS (section 3). C's current label
     ("HighPi Pro 5S, closed, fan on") is wrong; C is in V2.
  2. Let it run for 2 hours with the camera on, then check the Thermal page:
     max under 80 C and no throttling = pass.
  3. Check detection still works (All nodes card, FPS back to idle numbers).

## 7. Logs, all in one place

| Log | Where |
|---|---|
| Node app | A `/tmp/argus-c310.log`; B `~/argus-node.log`; C `journalctl -u argus-node -f` |
| Autostart (A, B) | `~/argus-boot.log` |
| Compaction | `~/argus-compact.log` |
| Thermal data | `~/argus/data/thermal/thermal-YYYY-MM-DD.csv` |
| FL round (PC) | `C:\Users\colab\ARGUS\logs\round-*.log`, `round-last.json` |
| FL aggregator (C) | `/tmp/argus_fl_server.log` |
| Console | its PowerShell window, or `%TEMP%\argus-console-3004.log` if started with a log file |
| Card errors | `dmesg \| grep -i -E "mmc\|ext4"` on the node |

## If it breaks

| Symptom | First thing to try |
|---|---|
| Node card offline in the console | `curl http://<ip>:8000/api/status`. No answer: is it powered and on the network ([guide 02](02-wifi-and-network.md#3-find-a-nodes-ip))? Answers: fix the IP in `ARGUS_NODES` |
| Node on the network but ARGUS not running | Start it (section 3). For A/B check `~/argus-boot.log` |
| FPS 0 or no picture | Camera unplugged or in use. Restart ARGUS. For Camera Module 3: stop ARGUS first (it holds the camera), then `rpicam-hello --list-cameras` |
| Accelerator not Hailo-10H | Check `ls /dev/hailo0`; if missing, do a clean reboot. See [guide 01, step 3](01-node-setup.md#3-hailo-driver) |
| Port 8000 already in use | A second copy is running: `pkill -u $USER -f "python main.py"`, then start once |
| Disk above 70% | `~/bin/argus-compact.sh`, then `df -h /`. Still high: `du -sh ~/argus/media/* ~/argus/data/*` and ask Gio before deleting labelled data |
| `EXT4-fs error` in dmesg, `Illegal instruction`, garbage in files | The card is failing. Stop writing to it and plan a new card plus a rebuild |
| Node hot (80 C+) | Check the fan, close the case properly, move it to the V2 enclosure |
