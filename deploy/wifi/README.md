# Node Wi-Fi switch

Lets an admin move a node to another Wi-Fi network from the console, with an
automatic return to the old network if the new one does not work.

## Install (once per node, as the owner)

    sudo deploy/wifi/install.sh [node-user]

Installs `/usr/local/sbin/argus-wifi-switch` (root:root 755), creates
`/var/lib/argus`, and writes `/etc/sudoers.d/030-argus-wifi` with exactly
`<user> ALL=(root) NOPASSWD: /usr/local/sbin/argus-wifi-switch` (checked with
`visudo -cf`). Re-running is safe.

## How it works

1. `POST /api/node/wifi` (admin token required, even with `AUTH_REQUIRED=false`)
   validates ssid/password, writes `DATA_DIR/wifi/req-<job>.json` (mode 600, in a
   700 directory) and runs `sudo -n /usr/local/sbin/argus-wifi-switch <path>`
   with an argument list (no shell). The API never sees or logs the password again.
2. The helper (root) checks the path and ownership, reads and deletes the
   request, records the active Wi-Fi profile (e.g. `netplan-wlan0-<SSID>`) and
   arms a systemd dead-man timer (`argus-wifi-fallback-<job>`, 240 s) that
   re-activates that profile even if the helper dies.
3. It writes the new profile `argus-wifi-<ssid>` as a root-only NetworkManager
   keyfile (priority just below the old profile) and brings it up on wlan0. The
   password is never in argv, so it is not visible in `ps`; nmcli `psk "$PSK"`
   would expose it.
4. It waits up to 90 s for an IPv4 address, a default route, a gateway ping and
   internet reachability.
   - Success: new profile priority is raised above the old one, timer cancelled,
     status `connected-new`. The old profile stays saved.
   - Failure: old profile is re-activated and verified, new profile set to
     autoconnect=no (kept for retry or deletion), timer cancelled, status
     `fell-back` with a reason (`auth failed`, `no IP`, `no default route`,
     `no gateway`, `no internet`).
5. Status lives in `/var/lib/argus/wifi-status.json` (world-readable, no
   secrets); `GET /api/node/wifi` reads it. Logs go to journald:
   `journalctl -t argus-wifi`.

## Offline fallback (node unreachable anyway)

Try in this order: Pi Connect remote shell, plug in Ethernet, or re-add a Wi-Fi
profile from the SD card (mount the rootfs partition on another computer).

Raspberry Pi OS / Debian 13 (trixie) uses netplan, so either of these works.

Option 1, netplan YAML at `<rootfs>/etc/netplan/90-recover-wifi.yaml`
(`chmod 600`, owner root):

    network:
      version: 2
      wifis:
        wlan0:
          dhcp4: true
          access-points:
            "YOUR_SSID":
              password: "YOUR_PASSWORD"

Option 2, NetworkManager keyfile at
`<rootfs>/etc/NetworkManager/system-connections/recover-wifi.nmconnection`
(`chmod 600`, owner root):

    [connection]
    id=recover-wifi
    uuid=00000000-0000-4000-8000-000000000001
    type=wifi
    interface-name=wlan0
    autoconnect=true

    [wifi]
    mode=infrastructure
    ssid=YOUR_SSID

    [wifi-security]
    key-mgmt=wpa-psk
    psk=YOUR_PASSWORD

    [ipv4]
    method=auto

    [ipv6]
    method=auto

Boot the node; it joins that network. Change the uuid if you add several.
Delete the profile afterwards if it was only for recovery.

## Moving a node to another site (staging the next network)

Before a move, the next site's Wi-Fi is usually out of range, so a switch
attempt falls back to the current network. That is expected and safe: the new
profile is KEPT with autoconnect on and a priority just below the current
profile. The current network still wins wherever it is in range; at the new
site the current network is gone and NetworkManager joins the new one by
itself. Only an "auth failed" result (the network was in range and refused the
password) disables the new profile. A wrong password for an out-of-range
network cannot be detected before the move, so double-check it, and keep the
offline fallbacks below in mind.
