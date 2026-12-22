#!/usr/bin/env bash
# The public upload encoder reads its frozen ViT-L weights from DISK_2.
# Desktop automount may not have mounted that disk when the user service starts.
set -euo pipefail

mount_path=/media/jubooz/DISK_2
device=/dev/disk/by-uuid/eb7afe2c-0ad7-492c-9525-c0265fa3d1d0
weights="$mount_path/hf_cache/hub/models--PIA-SPACE-LAB--dinov3_vitl16_dinotxt_vision_head_and_text_encoder/snapshots/182463bf05a7b7ecb3bd9b4bf2a026ccb4054931/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
head="$mount_path/hf_cache/hub/models--PIA-SPACE-LAB--dinov3_vitl16_dinotxt_vision_head_and_text_encoder/snapshots/182463bf05a7b7ecb3bd9b4bf2a026ccb4054931/dinov3_vitl16_dinotxt_vision_head_and_text_encoder-a442d8f5.pth"
polygon=/media/jubooz/DISK_4/plonk_localizability_20261012/swiss_support.geojson

if ! /usr/bin/mountpoint -q "$mount_path"; then
  /usr/bin/udisksctl mount --block-device "$device"
fi
/usr/bin/mountpoint -q "$mount_path"
/usr/bin/test -r "$weights"
/usr/bin/test -r "$head"

if ! /usr/bin/mountpoint -q /media/jubooz/DISK_4; then
  /usr/bin/udisksctl mount --block-device /dev/disk/by-uuid/7405436b-0f64-472e-ab0c-8fc7497ae8ac
fi
/usr/bin/mountpoint -q /media/jubooz/DISK_4
/usr/bin/test -r "$polygon"
