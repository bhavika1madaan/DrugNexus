#!/usr/bin/env bash
# Every 2 minutes, mirror all Colab results, checkpoints and logs to Google Drive.
# Resume after a lost session: copy DrugNexus_colab_backup/dn back to /content/dn,
# tune/ and full_s*/ back to /content/, and rerun the same command -- every
# experiment script skips (arm, fold, seed, K) cells already in its raw_results.csv.
DEST=/content/drive/MyDrive/DrugNexus_colab_backup
mkdir -p "$DEST"
while true; do
  rsync -a --exclude '__pycache__' /content/dn "$DEST/" 2>/dev/null
  for d in /content/tune /content/full_s17 /content/full_s29 /content/full_s41 /content/smoke; do
    [ -d "$d" ] && rsync -a "$d" "$DEST/" 2>/dev/null
  done
  cp /content/*.log "$DEST/" 2>/dev/null
  date -u +"%Y-%m-%dT%H:%M:%SZ last backup" > "$DEST/LAST_BACKUP.txt"
  sleep 120
done
