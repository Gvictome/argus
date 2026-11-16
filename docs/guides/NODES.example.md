# Node table (template)

Copy this to a private place (not this public repo) and fill it in. The
guides use `<A-ip>`, `<B-ip>`, `<C-ip>` and `<user>` for these values.
IPs change when the network changes ([guide 02](02-wifi-and-network.md)).

| Node | Console label | Hostname / Pi Connect name | Pi user | IP (home) | IP (hotspot) | Camera | Start method |
|---|---|---|---|---|---|---|---|
| A | Camera 1 | | | | | USB webcam | crontab + `~/start-argus.sh` |
| B | Camera 2 | | | | | Camera Module 3 | crontab + `~/start-argus.sh` |
| C | Camera 3 | | | | | Camera Module 3 | systemd `argus-node` |

Passwords do not go in this table. They go in KeePassXC
([guide 04](04-passwords-and-tokens.md)).
