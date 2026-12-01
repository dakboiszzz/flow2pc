"""Compatibility imports for existing MFM single-cell preparation scripts."""

from flow2pc.distill.runner import (
    NATIVE_SINGLE_CELL_FORMAT as FORMAT,
    NATIVE_SINGLE_CELL_RUNTIME_FILES as RUNTIME_FILES,
    audit_reference_source,
    verify_loaded_native_single_cell as verify_loaded,
    verify_native_single_cell_inputs as verify_inputs,
)

__all__ = ["FORMAT", "RUNTIME_FILES", "audit_reference_source", "verify_inputs", "verify_loaded"]
