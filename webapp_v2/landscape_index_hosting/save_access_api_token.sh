#!/usr/bin/env bash
# Store a Cloudflare Access API token locally without echoing it or putting it
# in shell history, a command argument, or a log. Run from an interactive shell.
set +x
set -euo pipefail
umask 077

if [[ ! -t 0 ]]; then
  printf 'Run this helper in an interactive terminal.\n' >&2
  exit 1
fi

token_dir="${XDG_CONFIG_HOME:-$HOME/.config}/landscape-index"
token_path="$token_dir/access_api_token"
mkdir -p -- "$token_dir"
chmod 700 -- "$token_dir"
if [[ -e "$token_path" || -L "$token_path" ]]; then
  if [[ -L "$token_path" || ! -f "$token_path" || ! -O "$token_path" ]]; then
    printf 'Existing token path is not a regular file owned by you.\n' >&2
    exit 1
  fi
fi

printf 'Cloudflare Access API token (input hidden): ' >&2
IFS= read -r -s token
printf '\n' >&2
if [[ -z "$token" || "$token" =~ [[:space:]] ]]; then
  unset token
  printf 'Token must be a single nonempty line without whitespace.\n' >&2
  exit 1
fi

tmp_path=""
trap 'if [[ -n "$tmp_path" ]]; then rm -f -- "$tmp_path"; fi; unset token' EXIT
tmp_path="$(mktemp "$token_dir/.access_api_token.XXXXXXXX")"
printf '%s' "$token" > "$tmp_path"
unset token
chmod 600 -- "$tmp_path"
mv -fT -- "$tmp_path" "$token_path"
tmp_path=""
printf 'Token saved locally with mode 0600.\n' >&2
