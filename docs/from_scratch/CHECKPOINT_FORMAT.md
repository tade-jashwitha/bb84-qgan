# NumPy checkpoint format (version 1)

A checkpoint is a new directory containing `metadata.json` and `arrays.npz`. It is intended for disposable NumPy mathematical models and is distinct from the existing research `.pt` files.

The JSON descriptor records the format identifier/version, architecture, validated model configuration, source provenance, creation time, array-file SHA-256, and a manifest of each logical array's role, key, shape, and dtype. Trainable values and persistent model buffers are stored as numeric arrays. Optional Adam state stores first/second moments and per-parameter/group settings. Checkpoints reject object arrays and non-finite values.

Loading verifies the file hash and manifest, then opens NPZ with `allow_pickle=False`. Saving stages both files in a sibling temporary directory and atomically renames it; an existing target is never overwritten. A hash provides accidental-corruption detection, not authenticity or protection against an attacker able to replace both files.

Legacy Torch state dictionaries require architecture-specific tensor mapping and optimizer semantic review. Phase 8 does not convert or mutate them. Available original checkpoints contain Torch optimizer state dictionaries; Phase 7 did not map those states into NumPy Adam or establish trajectory equivalence. The absent QGAN V4 warm-start checkpoint and unresolved checkpoint-selection metadata remain lineage limitations.
