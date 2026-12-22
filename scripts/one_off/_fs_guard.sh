#!/usr/bin/env bash
# Filesystem guard for bulk stores (2026-09-21, after the EXTERNAL_3 wedge, audit F27).
# exFAT keeps each directory as an unindexed list, so creating a file costs a scan of the whole directory. At about
# 160,000 files in one directory on EXTERNAL_3 the extraction workers stopped inside exfat_get_block /
# open_last_lookups, never returned, and could not be killed; the device itself reported nothing in flight.
# Rule: any store that will hold more than a few thousand files in ONE directory goes on ext4. Source this file and
# call `require_ext4 <path> <label>` before writing to such a store; it resolves symlinks first and refuses exfat,
# vfat and msdos outright. It never lists or stats the directory contents, so it cannot hang on a wedged mount beyond
# the single stat df needs on the mount root.
fs_type(){ df --output=fstype "$(readlink -f "$1")" 2>/dev/null | tail -1 | tr -d ' '; }
require_ext4(){
  local p=$1 label=${2:-store} t r
  r=$(readlink -f "$p"); t=$(fs_type "$p")
  case "$t" in
    ext4|ext3|xfs|btrfs) echo "[fs-guard] $label -> $r ($t) OK"; return 0;;
    exfat|vfat|msdos) echo "[fs-guard] REFUSE: $label -> $r is $t; exFAT/FAT cannot hold a large directory (F27). Use an ext4 path."; return 1;;
    *) echo "[fs-guard] REFUSE: $label -> $r has filesystem '${t:-unknown}', not on the ext4 allow-list; decide explicitly."; return 1;;
  esac; }
