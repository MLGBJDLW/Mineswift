"""Held-back ranges for the second-stage solver. Endpoints are exclusive."""

from .protocol import HOLDOUT

# The progress of the first policy on modern games was inspected before
# the second-stage policy was frozen. Exclude the first 300k games of this
# stratum from every confirmatory analysis. Keep the full match in parallel.
CONFIRMATION = {
    name: range(start + (300_000 if name == "modern" else 0), start + 1_000_000)
    for name, (start, _) in HOLDOUT.items()
}
# A disjoint replication of the deep preset. These deals are included
# in the 3M experiment above, not 300,000 additional candidate games.
DEEP_REPLICATION = {
    name: range(start + 400_000, start + 500_000) for name, (start, _) in HOLDOUT.items()
}

# A two-sided family at one percent. Report the direction separately.
# Use raw paired counts. All three rules are represented in each aggregate.
PRIMARY = ("candidate", "hill", "deep_replication")
ALPHA = 0.01
