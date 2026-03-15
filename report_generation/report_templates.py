from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional


@dataclass(frozen=True)
class ReportInputs:
    stroke_detected: bool
    stroke_type: str
    confidence: float
    gradcam_path: Optional[str]
    segmentation_overlay_path: Optional[str]
    segmentation_mask_path: Optional[str]


def precautions(stroke_detected: bool, stroke_type: str) -> List[str]:
    if not stroke_detected:
        return [
            "If symptoms persist (weakness, facial droop, speech difficulty), seek urgent medical evaluation.",
            "Follow clinician guidance for follow-up imaging if clinically indicated.",
        ]
    base = [
        "Seek immediate neurological consultation / emergency care.",
        "Monitor blood pressure and blood glucose as advised by clinicians.",
        "Avoid smoking and alcohol; follow lifestyle and medication guidance.",
        "Follow medical imaging recommendations (CT/MRI follow-up if requested).",
    ]
    if stroke_type.lower().startswith("hemorr"):
        base.insert(1, "Avoid antithrombotic medications unless explicitly prescribed by a clinician.")
    return base


def render_report_text(r: ReportInputs) -> str:
    status = "Detected" if r.stroke_detected else "Not detected"
    lines = []
    lines.append("Stroke Detection Report")
    lines.append("")
    lines.append(f"Stroke Status: {status}")
    lines.append(f"Stroke Type: {r.stroke_type}")
    lines.append(f"Confidence Score: {r.confidence * 100:.2f}%")
    lines.append("")
    lines.append("Highlighted Brain Region (Grad-CAM):")
    lines.append(f"- {r.gradcam_path or 'N/A'}")
    lines.append("")
    lines.append("Segmented Lesion Area:")
    lines.append(f"- Overlay: {r.segmentation_overlay_path or 'N/A'}")
    lines.append(f"- Mask: {r.segmentation_mask_path or 'N/A'}")
    lines.append("")
    lines.append("Precautions:")
    for p in precautions(r.stroke_detected, r.stroke_type):
        lines.append(f"- {p}")
    lines.append("")
    lines.append("Disclaimer: Research/education use only; not a medical device.")
    return "\n".join(lines)

