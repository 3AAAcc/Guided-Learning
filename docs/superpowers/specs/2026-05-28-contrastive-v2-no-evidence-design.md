# Contrastive V2 No-Evidence Design

## Problem

Contrastive askable iter_007 improved test reward and late-repeat metrics, but test no-evidence and late-no-evidence worsened. The model still asks peripheral interest/resource questions that the oracle cannot ground in hidden evidence.

## Goal

Keep the useful negative repeat-profile signal while adding explicit negative no-evidence examples, without increasing training scale.

## Approach

Generate a v2 contrastive dataset with five rows per environment:

- 1 positive profile row, reward `0.5`;
- 2 positive output-spec rows, reward `1.0`;
- 1 negative repeat-profile row, reward `-1.0`;
- 1 negative no-evidence row, reward `-1.0`.

The no-evidence negative row uses late-turn prompts and responses such as culture interest, generic resource preference, or broad motivation questions. These are the patterns repeatedly observed in failures.

## Expected Effect

Compared with contrastive v1, v2 should preserve output-spec improvements while reducing `no_evidence_turns` and `late_no_evidence_turns`.
