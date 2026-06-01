"""One-liner summary generators for agent contributions."""

from ..analysis.duplication_detector import Duplication
from ..analysis.conflict_detector import Conflict
from ..analysis.inconsistency_detector import Inconsistency


def generate_duplication_one_liner(duplications: list[Duplication]) -> str:
    """Generate a 1-liner summary for duplication agent findings."""
    if not duplications:
        return "No duplicate content detected across documents."
    
    exact_count = sum(1 for d in duplications if d.duplication_type == "exact")
    semantic_count = sum(1 for d in duplications if d.duplication_type == "semantic")
    
    parts = []
    if exact_count:
        parts.append(f"{exact_count} exact")
    if semantic_count:
        parts.append(f"{semantic_count} semantic")
    
    dup_types = " and ".join(parts) if parts else f"{len(duplications)}"
    return f"Found {dup_types} duplicate(s) that may need consolidation."


def generate_conflict_one_liner(conflicts: list[Conflict]) -> str:
    """Generate a 1-liner summary for conflict agent findings."""
    if not conflicts:
        return "No conflicting information detected between documents."
    
    high_severity = sum(1 for c in conflicts if c.severity.value == "high")
    if high_severity:
        return f"Found {len(conflicts)} conflict(s), {high_severity} high-severity requiring immediate attention."
    return f"Found {len(conflicts)} conflict(s) that should be reviewed for consistency."


def generate_inconsistency_one_liner(inconsistencies: list[Inconsistency]) -> str:
    """Generate a 1-liner summary for inconsistency agent findings."""
    if not inconsistencies:
        return "No terminology or structural inconsistencies detected."
    
    types = set(i.inconsistency_type.value for i in inconsistencies)
    type_str = ", ".join(types)
    return f"Found {len(inconsistencies)} inconsistency(ies) in: {type_str}."
