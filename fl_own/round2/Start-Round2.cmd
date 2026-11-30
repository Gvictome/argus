@echo off
rem ARGUS round 2: opens one Windows Terminal window with the Flower server, the three node clients and a disk monitor.
set B="C:\Program Files\Git\bin\bash.exe"
set D=/c/Users/colab/ARGUS/round2
wt -w new --title "R2 server (PC)" %B% -l %D%/server-pane.sh ; split-pane -V --title "R2 Node A" %B% -l %D%/client-pane.sh A admin@10.0.0.140 ; split-pane -H --title "R2 Node B" %B% -l %D%/client-pane.sh B admin@10.0.0.128 ; split-pane -H --title "R2 Node C" %B% -l %D%/client-pane.sh C argus3@10.0.0.139 ; move-focus left ; split-pane -H --size 0.35 --title "R2 disk" %B% -l %D%/disk-pane.sh
