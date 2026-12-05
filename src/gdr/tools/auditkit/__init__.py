from __future__ import annotations

import logging

from .adapters import JsonStructureAdapter
from .contracts import NO_MATCH, CaseRule, DomainSpec, GatePolicy, NamedInvariant, SkipRule
from .engine import AuditEngine, AuditReport, GateDecision, RunProfile, audit, compare_profiles, shadow_diff
from .partitions import MecePartition
from .runner import audit_table, execute_spec, load_quarantine_ids, load_records_from_path, run_shadow

logging.getLogger('auditkit').addHandler(logging.NullHandler())

__all__ = [
    'NO_MATCH',
    'AuditEngine',
    'AuditReport',
    'CaseRule',
    'DomainSpec',
    'GateDecision',
    'GatePolicy',
    'JsonStructureAdapter',
    'MecePartition',
    'NamedInvariant',
    'RunProfile',
    'SkipRule',
    'audit',
    'audit_table',
    'compare_profiles',
    'execute_spec',
    'load_quarantine_ids',
    'load_records_from_path',
    'run_shadow',
    'shadow_diff',
]