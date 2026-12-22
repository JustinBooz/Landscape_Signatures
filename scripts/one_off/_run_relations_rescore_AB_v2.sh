#!/usr/bin/env bash
# Second pass of the item-4 re-scoring after the resume check learned to tolerate keys absent from pre-binding bindings; waits for
# the other post-hoc units so the CPU stages run one at a time.
until ! systemctl --user is-active --quiet biel-relations-rescore-AB && ! systemctl --user is-active --quiet biel-posthoc-items25 && ! systemctl --user is-active --quiet biel-posthoc-item3; do sleep 120; done
exec bash /home/jubooz/landscape_signatures/scripts/one_off/_run_relations_rescore_AB.sh
