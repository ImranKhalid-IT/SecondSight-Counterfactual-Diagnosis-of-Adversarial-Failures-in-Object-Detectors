"""Ground truth for the evaluation: attack success, side effects and recovery.

The attack metadata (written by scripts/02_run_attacks.py) stores the target
detection of the clean image and, depending on the attack, the new label or
the fabricated box. Definitions follow Sections 3.1 and 4.1 of the paper.
"""
from __future__ import annotations

import numpy as np

from .geometry import iou_matrix, match
from .types import Detections

ATTACKS = ("hide", "hide_eot", "global_hide", "patch", "patch_eot",
           "mislabel", "mislabel_eot", "patch_mislabel", "fab", "fab_eot")
ATTACK_FAMILY = {
    "hide": "om", "hide_eot": "om", "global_hide": "om", "patch": "om", "patch_eot": "om",
    "mislabel": "sub", "mislabel_eot": "sub", "patch_mislabel": "sub",
    "fab": "fab", "fab_eot": "fab",
}
EOT_PAIRS = (("hide", "hide_eot"), ("mislabel", "mislabel_eot"),
             ("fab", "fab_eot"), ("patch", "patch_eot"))


def _target(meta: dict) -> Detections:
    return Detections([meta["target_box"]], [meta["target_cls"]], [1.0])


def fabricated_index(D: Detections, meta: dict, tau_iou: float) -> int:
    """Index of the fabricated detection in D (-1 if absent)."""
    if len(D) == 0:
        return -1
    iou = iou_matrix(np.array([meta["fab_box"]]), D.boxes)[0]
    ok = (iou >= tau_iou) & (D.classes == meta["fab_cls"])
    return int(np.argmax(np.where(ok, iou, -1))) if ok.any() else -1


def attack_success(attack: str, D_clean: Detections, D_adv: Detections, meta: dict,
                   tau_iou: float, global_hide_frac: float = 0.0) -> bool:
    fam = ATTACK_FAMILY[attack]
    if fam == "fab":
        return fabricated_index(D_adv, meta, tau_iou) >= 0
    j = match(_target(meta), D_adv, tau_iou)[0]
    if fam == "om":
        if j >= 0:
            return False
        if attack == "global_hide" and global_hide_frac > 0 and len(D_clean):
            lost = (match(D_clean, D_adv, tau_iou) < 0).mean()
            return bool(lost >= global_hide_frac)
        return True
    return bool(j >= 0 and D_adv.classes[j] != meta["target_cls"])  # substitution


def side_effects(D_clean: Detections, D_adv: Detections, meta: dict, tau_iou: float) -> int:
    """Changes to non-target detections: lost or relabelled clean detections plus
    new detections other than the intended target / fabricated box."""
    keep = [i for i in range(len(D_clean)) if i != meta.get("target_idx", -1)]
    others = D_clean.subset(keep)
    idx = match(others, D_adv, tau_iou)
    changed = int(sum(1 for i, j in enumerate(idx) if j < 0 or D_adv.classes[j] != others.classes[i]))
    if len(D_adv):
        new = iou_matrix(D_adv.boxes, D_clean.boxes).max(axis=1) < tau_iou if len(D_clean) \
            else np.ones(len(D_adv), bool)
        if "fab_box" in meta:
            new &= iou_matrix(D_adv.boxes, np.array([meta["fab_box"]]))[:, 0] < tau_iou
        changed += int(new.sum())
    return changed


def recovered_by_secondsight(attack: str, diag_summary: dict, D_adv: Detections, meta: dict,
                             tau_iou: float) -> bool:
    """Recovery from the diagnosis report: hidden object found (Eq. 31), original
    label restored (Eq. 32) or fabricated box flagged (Eq. 33)."""
    fam = ATTACK_FAMILY[attack]
    if fam == "om":
        R = Detections.from_dict(diag_summary["recovered"])
        if len(R) == 0:
            return False
        iou = iou_matrix(np.array([meta["target_box"]]), R.boxes)[0]
        return bool(((iou >= tau_iou) & (R.classes == meta["target_cls"])).any())
    if fam == "sub":
        j = match(_target(meta), D_adv, tau_iou)[0]
        return any(i == j and c == meta["target_cls"] for i, c in diag_summary["relabels"])
    k = fabricated_index(D_adv, meta, tau_iou)
    return k >= 0 and k in diag_summary["fab_flags"]


def recovered_by_baseline(attack: str, DT: Detections, meta: dict, tau_iou: float) -> bool:
    """Recovery read from f(T(x_adv))."""
    fam = ATTACK_FAMILY[attack]
    if fam == "fab":
        return fabricated_index(DT, meta, tau_iou) < 0
    j = match(_target(meta), DT, tau_iou)[0]
    return bool(j >= 0 and DT.classes[j] == meta["target_cls"])
