"""The SAM 3 video model, with detection-to-track matching done by this package.

SAM 3 processes each video frame in five steps: detect, propagate the existing
tracks, plan the update, execute it, and build the outputs. All of its rules
live in the planning step, and the matching between detections and tracks is a
single method of the model class. `Sam3InstanceModel` overrides that method so
the rule is the one in `rvos.association`.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sam3.model.sam3_video_inference import Sam3VideoInferenceWithInstanceInteractivity
from sam3.model_builder import build_sam3_video_model

from rvos.association import AssociationConfig, associate


class Sam3InstanceModel(Sam3VideoInferenceWithInstanceInteractivity):
    """SAM 3's detector and tracker, matched against each other by `associate`."""

    association_config: AssociationConfig = AssociationConfig()

    def _associate_det_trk(self, det_masks, det_scores_np, trk_masks, trk_obj_ids):
        """Match this frame's detections with the propagated tracks.

        Takes and returns the same values as the SAM 3 method it overrides:
        mask logits for N detections and M tracks, the N detection scores and
        the M track ids go in; the indices of new detections, the ids of
        unmatched tracks, a detection-to-track-ids mapping, a track-to-detection
        mapping used for re-prompting, and the ids of empty tracks come out.
        """
        size = _smaller_size(det_masks, trk_masks)
        result = associate(
            det_masks=_to_binary(det_masks, size),
            det_scores=torch.as_tensor(det_scores_np, device=det_masks.device),
            track_masks=_to_binary(trk_masks, size),
            track_ids=[int(track_id) for track_id in trk_obj_ids],
            config=self.association_config,
        )
        matches = {
            d: np.asarray(result.matches.get(d, []), dtype=np.int64)
            for d in range(det_masks.shape[0])
        }
        # SAM 3 uses the fourth value to re-prompt tracks from confident
        # detections. Returning it empty leaves every track to its own memory.
        return (
            np.asarray(result.new_detections, dtype=np.int64),
            np.asarray(result.unmatched_tracks, dtype=np.int64),
            matches,
            {},
            np.asarray(result.empty_tracks, dtype=np.int64),
        )


def build_sam3_instance_model(
    checkpoint_path: str | Path,
    association_config: AssociationConfig | None = None,
) -> Sam3InstanceModel:
    """Load SAM 3 from a local checkpoint as a `Sam3InstanceModel`.

    SAM 3's built-in heuristics for removing and re-prompting tracks are
    switched off: they rely on a 15-frame output delay, which a streaming
    system cannot afford.
    """
    model = build_sam3_video_model(
        checkpoint_path=str(checkpoint_path),
        load_from_HF=False,
        apply_temporal_disambiguation=False,
    )
    # The official builder instantiates its own class. Our subclass only
    # overrides methods, so the instance can be rebound to it.
    model.__class__ = Sam3InstanceModel
    if association_config is not None:
        model.association_config = association_config
    return model.eval()


def _smaller_size(masks_a: torch.Tensor, masks_b: torch.Tensor) -> tuple[int, int]:
    """The (H, W) of whichever tensor has the lower resolution."""
    size_a, size_b = tuple(masks_a.shape[-2:]), tuple(masks_b.shape[-2:])
    return size_a if size_a[0] * size_a[1] <= size_b[0] * size_b[1] else size_b


def _to_binary(mask_logits: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Resize (K, H, W) mask logits to `size` and threshold them at zero."""
    if mask_logits.shape[0] == 0:
        return torch.zeros((0, *size), dtype=torch.bool, device=mask_logits.device)
    if tuple(mask_logits.shape[-2:]) != size:
        mask_logits = F.interpolate(
            mask_logits.unsqueeze(1).float(), size=size, mode="bilinear", align_corners=False
        ).squeeze(1)
    return mask_logits > 0
