# Scientific agent routing

The project defaults select Astra Ultra for coordination and Sol Medium for
subagents, with three concurrent subagent slots and Standard service. Explicit
spawn settings override defaults. Select Luna High explicitly for inventories,
documentation, metric extraction and bounded log checks; see `../AGENTS.md`.

On this workstation the desktop runtime is
`/usr/lib/chatgpt/resources/codex` (0.155.0-alpha.9.2). Its model catalog exposes
`gpt-6-astra`, `gpt-6-sol` and `gpt-6-luna`; versioned Astra/Sol IDs were not listed.
The separate `/snap/bin/codex` (0.114.0) rejects these current agent settings.
Use the desktop app, or `/usr/lib/chatgpt/resources/codex` for this project's CLI.
No global PATH, package installation or other project's settings were changed.

Configuration defaults do not migrate already-running agents or prove which
model an existing conversation is using. Record actual worker model/effort in
the campaign ledger. Do not start dummy workers merely to test model routing.

Reference: [official subagent configuration](https://learn.chatgpt.com/docs/agent-configuration/subagents).

The verified effective-config receipt is stored at
`v2_data/codex_config_verification_20261228/receipt.json` (local, gitignored).

The existing `qualify-landscape-signatures` heartbeat uses the same Sol Medium /
Luna High routing, a shared three-worker limit including Claude, and one campaign
ledger. Its earlier Luna Medium implementation instruction was replaced on
2026-12-28. The saved configuration and schedule read-back are recorded in
`v2_data/codex_config_verification_20261228/routing_closure.json`. This updates the
existing two-hour schedule; it does not add a scheduler or migrate running agents.
