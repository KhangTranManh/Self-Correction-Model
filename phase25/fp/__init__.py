"""Phase 25B-FP: Standalone Block Functional Profiling for Pythia 6.9B B27-B32."""
from pathlib import Path

NAMESPACE = "25B-FP"
SPEC_NAME = "Phase_25B_Block_Functional_Profiling_B27-B32_Spec_v1.0.docx"
SPEC_SHA256 = "589369ad4da931203620ae64f07eba1441f73ccb670efdcdb754d9497beee7e7"

BLOCKS = (27, 28, 29, 30, 31, 32)
BOUNDARIES = (26, 27, 28, 29, 30, 31, 32)
ADJACENT_EDGES = ((27, 28), (28, 29), (29, 30), (30, 31), (31, 32))

INFO_TYPES = (
    "I1_source_identity",
    "I2_selector",
    "I3_source_content",
    "I4_binding",
    "I5_selected_content",
    "I6_candidate_influence",
    "I7_prior_context",
)

PROFILE_FIELDS = (
    "block_id",
    "input_features",
    "input_probe_perf",
    "attention_reads",
    "mlp_inputs",
    "branch_writes",
    "transformation_tests",
    "source_selectivity",
    "local_effects",
    "receiver_effects",
    "native_effects",
    "direct_remainder",
    "controls",
    "confidence_intervals",
    "evidence_level",
    "context_scope",
    "competing_explanations",
    "unknowns",
    "evidence_refs",
)

OUT = Path("outputs/phase25/block-functional-profile")
SCIG_OUT = Path("outputs/phase25/scig")
