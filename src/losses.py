"""Multi-objective OOD loss functions for 3-way HWT/LGT/HLT detection."""
import torch
from torch.nn import functional as F


def compute_ood_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    langs: torch.Tensor,
    edit_pred: torch.Tensor | None = None,
    edit_targets: torch.Tensor | None = None,
    seq_lens: torch.Tensor | None = None,
    vrex_w: float = 0.3,
    align_w: float = 0.1,
    edit_w: float = 0.4,
    use_len_weight: bool = False,
) -> torch.Tensor:
    # 1) Label-smoothed 3-class CE (optionally length-weighted: 1 + 2/sqrt(L))
    ce_per = F.cross_entropy(logits, labels, label_smoothing=0.05, reduction="none")
    if use_len_weight and seq_lens is not None:
        len_w = 1.0 + 2.0 / torch.sqrt(seq_lens.clamp_min(16.0))
        len_w = len_w / len_w.mean().clamp_min(1e-6)
        ce = (ce_per * len_w).mean()
    else:
        ce = ce_per.mean()

    # 2) Group-internal HWT vs HLT pairwise margin ranking loss
    triples = logits.reshape(-1, 3, 3)
    edit_margin = triples[:, :, 2] - triples[:, :, 0]
    rank_loss = F.softplus(-(edit_margin[:, 2] - edit_margin[:, 0] - 1.0)).mean()

    # 3) Optional auxiliary edit-share regression loss (HWT=0, HLT=edit_share, LGT=1)
    if edit_pred is not None and edit_targets is not None:
        edit_loss = F.smooth_l1_loss(edit_pred, edit_targets, beta=0.1)
    else:
        edit_loss = logits.new_tensor(0.0)

    # 4) V-REx cross-language risk variance + edit-midpoint zero-centering alignment
    unique_langs = torch.unique(langs)
    lang_risks = []
    lang_mids = []
    for lg in unique_langs:
        m = langs == lg
        lang_risks.append(ce_per[m].mean())
        h_m = m & (labels == 0)
        e_m = m & (labels == 2)
        if h_m.any() and e_m.any():
            em = logits[:, 2] - logits[:, 0]
            lang_mids.append(0.5 * (em[h_m].mean() + em[e_m].mean()))
    vrex = torch.stack(lang_risks).var(unbiased=False) if len(lang_risks) >= 2 else logits.new_tensor(0.0)
    align = torch.stack(lang_mids).square().mean() if len(lang_mids) >= 1 else logits.new_tensor(0.0)

    return ce + 0.5 * rank_loss + edit_w * edit_loss + vrex_w * vrex + align_w * align
