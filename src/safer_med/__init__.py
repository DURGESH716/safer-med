"""safer-med: modality-dependence audits for multimodal hallucination benchmarks.

Code for "SAFER: When Text Beats Vision in Radiology VLM Hallucination Detection"
(Rao and Layek, ICLR 2027).
"""
__version__ = "1.0.1"

from .probe import (  # noqa: F401
    PROMPT_NO_IMAGE,
    PROMPT_WITH_IMAGE,
    counterfactual_probe,
    paired_auroc_difference,
    parse_verdict,
    retained_signal,
    text_probe,
)
from .export import export_public  # noqa: F401

__all__ = [
    "__version__",
    "text_probe",
    "counterfactual_probe",
    "paired_auroc_difference",
    "retained_signal",
    "parse_verdict",
    "PROMPT_WITH_IMAGE",
    "PROMPT_NO_IMAGE",
    "export_public",
]
