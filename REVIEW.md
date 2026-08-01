# Review Guidance

## Verifier Contract

- Treat proof bytes, decoded proof fields, dimensions, round counts, and vector
  lengths as hostile input.
- Reject malformed proofs with a typed error. No proof-controlled `panic!`,
  `assert!`, `unwrap`, `expect`, or unchecked index may be reachable through a
  public verification path.
- Validate exact arity before indexing, allocating from a claimed dimension,
  mutating verifier state, or adding data to the Fiat-Shamir transcript.
- Preserve challenge order and transcript contents for every valid proof.
- Flag silent truncation between verifier-requested and proof-provided data.

## Integration Contract

- Propagate cryptographic verifier failures without converting them to aborts
  or ambiguous success states.
- Keep dependency branch, revision, and feature changes explicit. Flag
  unrelated `Cargo.lock` drift.
- A panic-catching test may demonstrate the old bug, but `catch_unwind` is not
  an acceptable production repair because release profiles may use
  `panic = "abort"`.
- Prefer a narrow typed-error path to a broad verifier refactor.

## Required Evidence

- Keep an honest proof round trip as the compatibility control.
- Require deterministic rejection tests for incomplete rounds, wrong evaluation
  counts, inconsistent claims, and the exact malformed serialized proof being
  fixed.
- Exercise the public integration boundary, not only an internal helper.
- State focused and workspace-level validation commands and separate any
  pre-existing failures.

Important findings identify the violated invariant, the proof-controlled input,
the reachable failure or attack, and the smallest safe fix. Do not raise generic
style or refactoring suggestions.
