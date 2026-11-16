# 05. Labeling: swipe labels, human vs auto labels, how many you need

Federated training learns from **labels**: a person (or the model) saying
what an event really was. ARGUS uses five classes:

| Class | Meaning |
|---|---|
| `routine_person` | A person doing something normal |
| `routine_vehicle` | A normal vehicle |
| `routine_animal` | A normal animal |
| `routine_package` | A normal package |
| `anomaly` | Something suspicious (the class that matters most) |

Labels are saved **on the node** that saw the event
(`~/argus/data/training/samples.jsonl`), never on the PC. Each label records
who made it (its *provenance*).

## 1. Human labels vs auto labels

| Kind | Made by | Counts as reviewed? | Used when `FL_HUMAN_ONLY=true`? |
|---|---|---|---|
| Swipe or Label page, your own call ("blind") | You | Yes | **Yes** |
| You changed the model's suggestion ("corrected") | You | Yes | **Yes** |
| You accepted the model's suggestion ("accepted") | Model, approved by you | Yes | **Yes** |
| Staging mode (team acts out anomalies) | Console, marked `staged` | Yes | **Yes** |
| Auto label (model at 95%+ confidence) | Model only | **No** | **No** |

Rules built into the node:
- An auto label is stored as `origin=machine, reviewed=false`. It never
  replaces a person's label, and human-only training never sees it.
- The console's frozen **test set** (events held back on the Label page) is
  never auto-labelled. The console uses it to score each new model.
- All three nodes run with `FL_HUMAN_ONLY=true`, and the round script asks for
  human-only training. **So only human labels count right now.**

## 2. Swipe labeling (fastest)

1. Sign in to the console ([guide 03](03-dashboard-and-nodes.md)).
2. Pick the node in the tab bar, then open **Swipe** (`/dashboard/swipe`).
   It works on a phone too, if the phone can reach the console.
3. First time on a browser: **type your own name** as the reviewer. It is
   remembered per browser, so on a shared browser check the name chip at the
   top right (click it to change). Some 11-13 labels went in under the wrong
   name because of this.
4. Each card is one event (or a group of near-duplicates). Decide:

| Action | Mouse/touch | Keyboard | Saved as |
|---|---|---|---|
| Routine | swipe **left** | Left arrow | the routine class for what was detected |
| Anomaly | swipe **right** | Right arrow | `anomaly` |
| Unsure / skip | swipe **up** or **Unsure** | Up arrow | **nothing** (no label written) |
| Undo | Undo button | `Z` or Backspace | removes your last label |
| Open a group | | Space | shows every event in the group |

5. Cards marked **"Model unsure"** come first (active learning): those teach
   the model the most.

You should see your score and streak go up. To confirm the labels landed,
open **Federated** and check the node's human-label count, or from Git Bash:
```bash
curl -s http://<node-ip>:8000/api/status | grep -o '"provenance":{[^}]*}'
```
`reviewed` is the number of human-reviewed labels.

Known bugs: keyboard `Z` undo did not undo in the 11-13 test (use the Undo
button, and check). Two people labeling the same card: the last one wins.

## 3. Label page and review queue

**Label** (`/dashboard/label`) shows one event at a time with Confirm /
Correct. Correct takes free text ("false alarm", "delivery driver"); the node
maps it to a class by keywords. It also has the **review queue** of machine
suggestions: accept or change each one; both count as reviewed.

## 4. Staging mode (acted-out anomalies)

When the team acts out suspicious behaviour in front of one camera, turn on
**staging mode** for that node (buttons on `/dashboard` and the swipe page).
Everything that node records while it is on is labelled `anomaly` with
provenance `staged`. Turn it off when done; a session left on by accident
stops counting after 30 minutes. Use it to get anomaly examples; real life
rarely gives you enough.

## 5. Auto labels (optional, off by default)

The swipe page has an auto-label **preview**. It shows what the model would
label at 95%+ confidence. Applying it writes machine labels, which do **not**
count for human-only rounds. Gio's rule so far: don't apply auto labels to
new-location data.

## 6. How many labels each node needs

| Setting | Value | Where |
|---|---|---|
| Round script minimum | **20 human labels per node** (`MIN=20`) | `C:\Users\colab\ARGUS\run-round.sh` |
| Node API default if a request gives none | 200 | `src/api/trial_routes.py` (`min_samples`) |
| Node's own scheduler minimum | 20 (`FL_MIN_SAMPLES` in node.env; code default 50) | `deploy/node.env` |

So the hard floor for today's rounds is 20 human labels per node. That is
the floor, not a target. What actually decides whether a node **accepts**
the new model ([guide 06](06-federated-round.md#5-read-the-result)):
- **Anomalies:** the new model must reach anomaly recall 0.5 on the node's
  held-out labels. Every node needs real anomaly labels; aim for **at least
  20 anomalies per node** (a rule of thumb, not a code limit).
- **Balance across nodes:** if one node's labels look very different from the
  others (Node C on 11-15: 89 of 116 labels were vehicles, while A and B were
  mostly people), the shared model does worse there and that node rejects it.
  Label some of every class each node sees.

Counts on 2026-11-16 (human-reviewed / anomalies): A 301 / 37, B 205 / 36,
C 116 / 21.

Check counts any time:
- Console: **Federated** page, top panel (labels vs the 20 minimum), or
  click **Check labels**.
- Git Bash: `bash /c/Users/colab/ARGUS/run-round.sh --check`. It prints
  lines like `10.0.0.140 only 239 human-reviewed labels`. ("only" is just
  how the node phrases it; any number at or above 20 is enough.)

## If it breaks

| Symptom | Fix |
|---|---|
| Swipe deck is empty | No unlabelled events on that node yet, or the node is offline. Check All nodes |
| Card image failed to load | The snapshot is gone (compaction deletes unlabelled snapshots after 2 days). Skip it (up) |
| Labels went in under the wrong name | Change the reviewer chip; the label itself still counts as human |
| Count doesn't go up | Make sure you swiped left or right, not up. Up writes nothing |
| An error on a label | Reload the deck and try once more; check the node is online (verify) |
