# SPDX-FileCopyrightText: Copyright © 2026 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-License-Identifier: LicenseRef-bmvc2026-synthermface
#
# SPDX-FileContributor: Anjith George <anjith.george@idiap.ch>

"""Text instruction used both for LoRA training and for generation (must be identical)."""


def translation_prompt(modality: str = "THERMAL") -> str:
    m = modality.lower()
    return (
        f"Translate the visible face image into a realistic {m} face image. "
        f"Preserve the same identity, facial structure, head pose, expression, alignment, and crop. "
        f"The output should look like a genuine {m} modality image from the same person."
    )
