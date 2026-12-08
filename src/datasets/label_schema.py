"""
Label Schema and Annotation Granularity Definitions (TASK 6).

Strictly distinguishes between label granularities so image-level, leaf-level,
plant-level, treatment-level, pixel-level, and temporal disease-stage annotations
are never silently conflated.

SCIENTIFIC INVARIANTS:
    - Do not invent pixel-level ground-truth masks from leaf-level or
      treatment-level annotations.
    - Do not infer health or disease labels from NDVI thresholds.
    - Any conversion between label granularities requires an explicit,
      scientifically justified mapping rule.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple


class LabelGranularity(str, Enum):
    IMAGE_LEVEL = "image_level"
    LEAF_LEVEL = "leaf_level"
    PLANT_LEVEL = "plant_level"
    TREATMENT_LEVEL = "treatment_level"
    PIXEL_LEVEL = "pixel_level"
    TIME_POINT_STAGE = "time_point_stage"


@dataclass(frozen=True)
class LabelMappingRule:
    """Explicit documented rule governing conversion or derivation of labels."""

    source_granularity: LabelGranularity
    target_granularity: LabelGranularity
    rule_name: str
    scientific_justification: str
    requires_spatial_mask: bool = False
    is_valid: bool = True


@dataclass
class LabelSchema:
    """Documented classification label schema for an agricultural dataset."""

    schema_name: str
    granularity: LabelGranularity
    allowed_classes: List[str]
    class_descriptions: Dict[str, str] = field(default_factory=dict)
    supports_temporal_stages: bool = False
    temporal_stage_field: Optional[str] = None
    notes: str = ""
    mapping_rules: List[LabelMappingRule] = field(default_factory=list)

    def validate_label(self, label: Optional[str]) -> Tuple[bool, str]:
        """Validate whether a label value belongs to the schema's allowed classes."""
        if label is None or str(label).strip() == "":
            return False, "Missing or empty label value."
        clean = str(label).strip()
        if clean not in self.allowed_classes:
            return False, (
                f"Invalid label '{clean}' for schema '{self.schema_name}'. "
                f"Allowed classes: {self.allowed_classes}."
            )
        return True, ""

    def check_granularity_conversion(
        self,
        target_granularity: LabelGranularity,
        has_verified_spatial_mask: bool = False,
    ) -> Tuple[bool, str]:
        """Verify whether converting from `self.granularity` to `target_granularity` is valid."""
        if self.granularity == target_granularity:
            return True, "Source and target granularities match."

        # Pixel-level labels cannot be fabricated from coarser labels without verified pixel masks
        if target_granularity == LabelGranularity.PIXEL_LEVEL and not has_verified_spatial_mask:
            return False, (
                f"Cannot convert {self.granularity.value} annotations to pixel_level "
                "without a verified pixel-level mask or coordinate segmentation."
            )

        for rule in self.mapping_rules:
            if (
                rule.source_granularity == self.granularity
                and rule.target_granularity == target_granularity
            ):
                if rule.requires_spatial_mask and not has_verified_spatial_mask:
                    return False, (
                        f"Mapping rule '{rule.rule_name}' requires a verified spatial mask."
                    )
                if not rule.is_valid:
                    return False, f"Mapping rule '{rule.rule_name}' is marked invalid."
                return True, rule.scientific_justification

        return False, (
            f"No scientifically justified mapping rule exists from "
            f"'{self.granularity.value}' to '{target_granularity.value}'."
        )


def create_wheat_septoria_candidate_schema() -> LabelSchema:
    """Candidate leaf-level inoculation/disease schema for Wheat Septoria (10.57745/WVP0FJ).

    Based on published metadata (Latchoumane et al., 2024/2025): leaves are either
    healthy controls or inoculated with Zymoseptoria tritici across 18 acquisition dates
    (-1 to 20 days post-inoculation). Exact CSV column names must be verified upon
    local file inspection.
    """
    return LabelSchema(
        schema_name="wheat_septoria_leaf_status",
        granularity=LabelGranularity.LEAF_LEVEL,
        allowed_classes=["healthy", "infected"],
        class_descriptions={
            "healthy": "Uninoculated / control durum wheat leaf.",
            "infected": "Durum wheat leaf inoculated with Zymoseptoria tritici (includes pre-symptomatic and symptomatic time points).",
        },
        supports_temporal_stages=True,
        temporal_stage_field="days_post_inoculation",
        notes=(
            "Leaf-level inoculation status tracked across 18 dates (-1 to 20 dpi). "
            "Pre-symptomatic vs symptomatic stages require explicit dpi / symptom metadata "
            "mapping; do not assume pixel-level lesion masks without inspecting pixel CSVs."
        ),
        mapping_rules=[
            LabelMappingRule(
                source_granularity=LabelGranularity.LEAF_LEVEL,
                target_granularity=LabelGranularity.PIXEL_LEVEL,
                rule_name="verified_leaf_roi_mask_projection",
                scientific_justification=(
                    "Only pixels inside a verified leaf segmentation mask / pixel position map "
                    "may inherit the leaf-level label for leaf-level patch classification; "
                    "background pixels must remain excluded."
                ),
                requires_spatial_mask=True,
                is_valid=True,
            ),
            LabelMappingRule(
                source_granularity=LabelGranularity.LEAF_LEVEL,
                target_granularity=LabelGranularity.TIME_POINT_STAGE,
                rule_name="dpi_stage_derivation",
                scientific_justification=(
                    "Disease progression stages (e.g., pre-inoculation, pre-symptomatic, symptomatic) "
                    "may be derived only when verified days_post_inoculation and symptom records exist."
                ),
                requires_spatial_mask=False,
                is_valid=True,
            ),
        ],
    )


def create_eschikon_candidate_schema() -> LabelSchema:
    """Candidate treatment-level schema for Eschikon Plant Stress (10.3929/ethz-c-000788562).

    Based on published ETH Zurich metadata (Khanna et al., 2019): sugar beet grown
    in controlled boxes under drought, nitrogen fertilization, and weed treatments.
    Labels are box/treatment-level experimental conditions, NOT pixel disease masks.
    """
    return LabelSchema(
        schema_name="eschikon_treatment_stress",
        granularity=LabelGranularity.TREATMENT_LEVEL,
        allowed_classes=["control", "drought", "nitrogen_stress", "weed_stress", "combined_stress"],
        class_descriptions={
            "control": "Optimal water, optimal nitrogen, and weed-free control box.",
            "drought": "Water-limited drought treatment.",
            "nitrogen_stress": "Low or surplus nitrogen fertilization regime.",
            "weed_stress": "Weed-competition treatment.",
            "combined_stress": "Combined drought/nitrogen/weed stress regime.",
        },
        supports_temporal_stages=True,
        temporal_stage_field="acquisition_date",
        notes=(
            "Treatment-level stress regime assigned at the cultivation-box level; "
            "accompanied by SPAD, soil moisture/box weight, and destructive biomass measurements."
        ),
        mapping_rules=[],
    )
