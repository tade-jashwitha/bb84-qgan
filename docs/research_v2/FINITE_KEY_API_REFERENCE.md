# Finite-key educational API reference

Package: `from_scratch.finite_key_education` (Python standard library only).

- `schema.FiniteKeyInput`: immutable typed record carrying version, theorem ID, provenance, fixed educational mode, numerical values, and assumption declarations.
- `schema.parse_finite_key_input(mapping)`: validates JSON-shaped input and rejects unknown top-level or nested fields, bad types, and unsupported modes.
- `engine.binary_entropy_truncated(x)`: TLGR theorem entropy convention; rejects negative/non-finite input and returns one for `x>1/2`.
- `engine.evaluate_finite_key(FiniteKeyInput)`: returns separate `numerical_evaluation`, `security_applicability`, and `protocol_abort` objects. It accepts no Phase 13 report object and raises `TypeError` for a non-schema argument.
- `cli.main`: local offline JSON interface exposed as `python -m from_scratch.finite_key_education`.

Numeric input names and units are documented in [formula mapping](FINITE_KEY_FORMULA_TO_CODE_MAPPING.md); assumption names and their evidence status are in [protocol map](FINITE_KEY_PROTOCOL_ASSUMPTIONS.md). The theorem equations and conventions are in [mathematics](FINITE_KEY_IMPLEMENTATION_MATHEMATICS.md).

Schema version: `1.0`. The theorem ID is `TLGR-2012-Supplementary-Note-1-Theorem-2-Eqs-S3-S4`. The only allowed mode is `synthetic_educational`. Numeric inputs may be omitted to request an explicit insufficient-input report. If all numeric inputs are present, domains are validated and a feasible `(epsilon, epsilon_bar)` allocation is required. CLI invalid input exits with status 2. Output JSON is sorted and deterministic for fixed inputs, subject to runtime floating-point behavior.

The interface is educational and local. It does not create keys, certify security, verify physical assumptions, compose authentication, or recommend acceptance of a real key. `expert_review_status` is not user-configurable and remains `not_performed`.
