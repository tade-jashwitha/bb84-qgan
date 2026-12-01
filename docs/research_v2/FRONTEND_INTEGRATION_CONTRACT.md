# Frontend integration contract — defensive assessment v1

This contract is for a later frontend only; Phase 13 does not build one.

## Invocation

Call Python parse_observation(mapping), then assess_observation(observation, minimum_compared_bits=...). Alternatively invoke the offline CLI and parse its JSON. Do not bypass validation or infer missing counts. The report contains its assessment version.

## Required presentation behavior

- Show raw error numerator and compared-bit denominator beside QBER. Preserve null when no bits were compared.
- Show Wilson endpoints, width, and confidence; label these descriptive intervals.
- Show sifting_efficiency as sifted/transmitted, not detector efficiency.
- Present status exactly from the documented enum. Do not translate inconclusive or insufficient into “safe”.
- Show the user-configured application limit and explain it is not universal or security-derived.
- Present basis contrasts only as descriptive bit-error statistics, never as phase-error estimates or threat attribution.
- Display provenance mode/string, missing optionals, not-collected inputs, and every security_limitations flag.
- Never display a security score, probability of security, adversary label, or certified key length.

## Prohibited use

Do not connect output to key release, attack optimization/configuration, GAN training, adaptive policy reward, or automatic intervention. No real device or network interface is provided. Do not discard the security disclaimer when exporting or aggregating.

## Null handling

The frontend may visualize Wilson lower/upper against classification.reliability_limit. If the limit is missing, show no threshold line and preserve inconclusive status. If basis counts are missing, omit basis chart. A null remains unavailable; never replace it with zero.
