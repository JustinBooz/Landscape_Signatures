#!/usr/bin/env bash
# The arms driver (unit biel-native33-arms2) was paused with SIGSTOP on 2026-10-01 10:27 so that its arm-B step cannot start
# while the separate arm-B unit (biel-exp2-armB4) is still running hold-outs in the same output directory. When that unit ends,
# resume the driver: its arm-B call then finds every summary present and skips, waits for the dictionary's COOLED marker and
# runs arm C (tokens + evaluation on card 0).
until ! systemctl --user is-active --quiet biel-exp2-armB4; do sleep 120; done
for p in 1543035 1741433; do kill -CONT $p 2>/dev/null; done
echo "[native33-arms $(date '+%m-%d %H:%M:%S')] arms driver resumed after the arm-B unit ended" >> /home/jubooz/landscape_signatures/v2_data/logs/biel_native33_arms.log
