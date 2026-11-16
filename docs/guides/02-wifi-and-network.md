# 02. Wi-Fi, changing networks, and finding a node's IP

The nodes run Raspberry Pi OS Trixie, which manages Wi-Fi with
NetworkManager (`nmcli`). Wi-Fi set in Raspberry Pi Imager shows up as a
connection named like `netplan-wlan0-<WiFiName>`.

Current state (checked 2026-11-16): B and C are on home Wi-Fi; **A is on
Ethernet** (`Wired connection 1`). Ethernet always works without any setup:
plug a cable into the router and the node gets an address by DHCP.

## 1. Set Wi-Fi on a fresh card

Do it in Raspberry Pi Imager, OS customisation, **Wireless LAN**
([guide 01, step 1](01-node-setup.md#1-flash-the-card-on-the-pc)). Country
must be **US** or Wi-Fi stays off.

## 2. Change or add a network later

You need a shell on the node: SSH, or [section 4](#4-ways-in-when-you-have-no-network)
if the node is not on your network yet.

See what is saved and what is active:
```bash
nmcli -t -f NAME,TYPE,DEVICE connection show
nmcli -t -f NAME,TYPE,DEVICE connection show --active
```

Join a new network (it is saved and used again automatically). `--ask`
prompts for the password, so it never lands in the shell history:
```bash
sudo nmcli --ask device wifi connect "<WiFiName>"
```
You should see `Device 'wlan0' successfully activated`. **Your SSH session
drops** if you switch away from the network you are connected over. Find the
node again on the new network ([section 3](#3-find-a-nodes-ip)).

Add a network **without** switching to it now (e.g. a phone hotspot for a
demo day):
```bash
sudo nmcli connection add type wifi ifname wlan0 con-name hotspot ssid "<HotspotName>" \
  wifi-sec.key-mgmt wpa-psk wifi-sec.psk "<password>"
history -d $(history 1)        # removes that line, it holds the password
```
Choose which network wins when both are in range (higher number wins):
```bash
sudo nmcli connection modify hotspot connection.autoconnect-priority 10
sudo nmcli connection modify "netplan-wlan0-<HomeWiFi>" connection.autoconnect-priority 5
```
Forget a network:
```bash
sudo nmcli connection delete "<name>"
```

**Node B:** sudo is broken on its card, so these commands fail there.
Use Ethernet, or replace the card ([guide 07](07-daily-ops-and-troubleshooting.md#5-node-b-workaround)).

### Changing networks changes the IPs

On a new network every node gets a new address (phone hotspots use
`172.20.10.x`; the hotspot laptop was `172.20.10.6`). After a move, update
the IPs in **three** places ([guide 03](03-dashboard-and-nodes.md#4-add-or-change-a-node)):
1. `ARGUS_NODES` in `C:\Users\colab\Documents\argus-dashboard\.env.local`
2. the `A=` / `B=` / `C=` line at the top of `C:\Users\colab\ARGUS\run-round.sh`
3. `ARGUS_FL_AGGREGATOR` in `.env.local` if Node C's IP changed (default `10.0.0.139:8080`)

Also, `CLOUD_URL` in each node's `node.env` names the events server by IP
([guide 03, Cloud Connect](03-dashboard-and-nodes.md#6-cloud-connect-optional)).

Tip: reserve a fixed IP for each node in the home router (DHCP reservation by
MAC address) so the addresses stop moving.

## 3. Find a node's IP

Try these in order.

**a. Scan for ARGUS itself (Git Bash on the PC, about 2 minutes; tested 11-16, found all three).** Change
`10.0.0` to your network's first three numbers (`ipconfig` shows the PC's).
```bash
for i in $(seq 1 254); do (curl -s -m 2 http://10.0.0.$i:8000/api/status | grep -o '"node":"[^"]*"' | sed "s/^/10.0.0.$i /") & done; wait
```
You should see lines like `10.0.0.139 "node":"Node C"`. A node that is on the
network but not running ARGUS will not show; use b to e.

**b. The hostname.** `ping argus-b.local` may work (mDNS). It did not resolve
for Node A in testing, so don't rely on it.

**c. Raspberry Pi Connect.** Open https://connect.raspberrypi.com and sign in.
Devices: `VICCIA` (Node A), `argus-b` (B), `argusnode3` (C). If a device is
online, open its **Remote shell** and run:
```bash
hostname -I
```

**d. The router.** Open the router's admin page and look at connected
devices for the hostnames above.

**e. Screen and keyboard.** Plug a micro-HDMI screen and a keyboard into the
Pi, log in as the Pi user, run `hostname -I`.

## 4. Ways in when you have no network

| Way | When | How |
|---|---|---|
| Ethernet | Always the fastest fix | Cable from the Pi to the router, then section 3 |
| Pi Connect shell | The node is online anywhere (e.g. on eduroam) | connect.raspberrypi.com > device > Remote shell. Not on a fresh image: `sudo apt install -y rpi-connect-lite && rpi-connect signin` |
| Screen + keyboard | Nothing else works | Log in locally and use the `nmcli` commands above |
| Reflash | The card is suspect anyway | [Guide 01](01-node-setup.md), set Wi-Fi in Imager |

Changing Wi-Fi by editing the card from Windows is only reliable **before the
first boot** (Imager settings). After the first boot the Wi-Fi settings live
on the Linux partition, which Windows can't edit. **(verify)**

## If it breaks

| Symptom | Fix |
|---|---|
| Node never shows on the network | Check power (red LED), then try Ethernet. Last time (Node A, 11-09 to 11-14) its only saved Wi-Fi was eduroam, so it could not join at home |
| `nmcli` says "Secrets were required" | Wrong password; run the connect command again |
| SSH says "REMOTE HOST IDENTIFICATION HAS CHANGED" | The node was reflashed. Remove the old key: `ssh-keygen -R <ip>` (both in `C:\Users\colab\.ssh` and in Git Bash's `SPB_Data\.ssh`) |
| SSH says "Permission denied (publickey)" | Use the full key path `-i /c/Users/colab/.ssh/id_ed25519_argus`. On a fresh node the public key must be pasted in Imager, or added through the Pi Connect shell to `~/.ssh/authorized_keys` |
| Console shows a node offline after a network move | Update the three IP places in section 2 and restart the console |
