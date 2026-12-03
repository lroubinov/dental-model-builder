"""Choose a supported local gingival margin and flag uncertain posterior tissue."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class AutomaticTrim:
    field: np.ndarray
    review_points: np.ndarray
    notices: list[str]
    review_required: bool
    hard_review: bool = False


def automatic_trim(vertices, prediction, labels, distance):
    """Return an implicit cut (keep field <= 0), using one distance calculation."""
    tooth_ids, counts = np.unique(labels[(labels >= 1) & (labels <= 32)], return_counts=True)
    tooth_ids = tooth_ids[counts >= 40]
    if len(tooth_ids) < 6:
        return AutomaticTrim(
            distance - 5, np.ones(len(prediction), dtype=bool),
            ["Too few well-supported tooth labels for local margin selection. Review the 5 mm cut."], True, True,
        )

    centers = np.array([np.median(prediction[labels == tooth], axis=0) for tooth in tooth_ids])
    center_tree = cKDTree(centers[:, :2])
    _, owner = center_tree.query(prediction[:, :2])
    _, original_index = cKDTree(vertices).query(prediction)
    proxy_distance = distance[original_index]
    mouth_center = [np.median(centers[:, 0]), np.quantile(centers[:, 1], 0.75)]
    direction = centers[:, :2] - mouth_center
    direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-6)
    facial = np.sum((prediction[:, :2] - centers[owner, :2]) * direction[owner], axis=1) > 0

    choices = np.array([4.5, 5.0, 5.5, 6.0])
    local = np.full(len(centers), 5.0)
    review = np.zeros(len(prediction), dtype=bool)
    gaps = []
    for index, tooth in enumerate(tooth_ids):
        region = (owner == index) & facial
        crown = prediction[region & (labels == tooth), 2]
        if len(crown) < 10:
            gaps.append(index)
            continue
        reference = np.quantile(crown, 0.18)
        depths = np.full(len(choices), np.nan)
        for k, margin in enumerate(choices):
            band = region & (np.abs(proxy_distance - margin) <= 0.7)
            if np.count_nonzero(band) >= 6:
                depths[k] = reference - np.median(prediction[band, 2])
        scores = np.abs(depths - 2.5) + 0.2 * np.abs(choices - 5)
        supported = np.isfinite(scores)
        if not supported[1]:
            gaps.append(index)
            continue
        best = np.argmin(np.where(supported, scores, np.inf))
        if scores[1] - scores[best] >= 0.35:
            local[index] = choices[best]
        if np.nanmax(depths) < 1.0:
            gaps.append(index)

    near, neighbours = center_tree.query(vertices[:, :2], k=3)
    weights = 1 / np.maximum(near, 0.75) ** 2
    margin = np.sum(local[neighbours] * weights, axis=1) / weights.sum(axis=1)
    field = distance - margin
    notices = [f"Auto gingival margin used {local.min():g}–{local.max():g} mm local targets."
               if np.ptp(local) else f"Auto gingival margin used {local[0]:g} mm."]
    if gaps:
        review |= np.isin(owner, gaps) & (proxy_distance >= 1.5) & (proxy_distance <= 7)
        notices.append(f"Review the gum margin in {len(gaps)} region(s) with limited scan support.")

    removed, posterior_review = trim_posterior(
        vertices, prediction, labels, tooth_ids, centers, owner, neighbours[:, 0], original_index, field
    )
    if removed:
        notices.append(f"Auto trimmed trailing scan material behind {removed} terminal tooth position(s).")
    if posterior_review.any():
        review |= posterior_review
        notices.append("Review the highlighted tissue behind the last tooth.")
    return AutomaticTrim(field, review, notices, bool(gaps) or bool(posterior_review.any()),
                         bool(posterior_review.any()))


def trim_posterior(vertices, prediction, labels, tooth_ids, centers, owner, original_owner, original_index, field):
    """Trim only supported low tails behind the terminal tooth, away from labeled crowns."""
    median_x = np.median(centers[:, 0])
    crown_mask = (labels >= 1) & (labels <= 32)
    review = np.zeros(len(prediction), dtype=bool)
    trimmed = 0
    for on_left in (True, False):
        side = np.flatnonzero((centers[:, 0] < median_x) == on_left)
        if len(side) < 3:
            continue
        terminal, previous = side[np.argsort(centers[side, 1])[-2:][::-1]]
        tangent = centers[terminal, :2] - centers[previous, :2]
        span = np.linalg.norm(tangent)
        if not 2 <= span <= 15 or tangent[1] < 1:
            continue
        tangent /= span
        origin = centers[terminal]
        axis = (prediction[:, :2] - origin[:2]) @ tangent
        tooth = prediction[labels == tooth_ids[terminal]]
        end = np.max((tooth[:, :2] - origin[:2]) @ tangent)
        behind = axis - end - 1.5
        eligible = (owner == terminal) & (behind > 0) & (field[original_index] <= 0) & ~crown_mask
        if np.count_nonzero(eligible) < 12:
            continue
        # A high surface behind the label may be an incompletely labeled tooth.
        if np.quantile(prediction[eligible, 2], 0.9) > np.quantile(tooth[:, 2], 0.4) - 0.6:
            review |= eligible
            continue
        distal = (vertices[:, :2] - origin[:2]) @ tangent - end - 1.5
        region = original_owner == terminal
        field[region] = np.maximum(field[region], distal[region])
        trimmed += 1
    return trimmed, review
