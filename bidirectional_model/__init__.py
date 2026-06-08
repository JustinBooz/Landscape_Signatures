"""Bidirectional visual-geographic model for Swiss landscape signatures."""

from .feature_spec import (
    CategoricalField,
    FeatureSpec,
    HashCategoricalField,
    NumericField,
    coords_only_feature_spec,
    default_feature_spec,
)
from .ensemble import (
    PartitionEnsemble,
    coassociation_matrix,
    discover_partition_files,
    load_partition_ensemble,
    native_preferring_weight,
)
from .loss import (
    JointLoss,
    JointLossConfig,
    JointLossOutput,
    cluster_cross_entropy,
    coassociation_contrastive_loss,
    gaussian_geo_target,
    mdn_log_prob,
    mdn_nll,
    stability_bce,
    stability_target,
    symmetric_info_nce,
)
from .model import (
    ClusterSoftmaxHead,
    ContextTower,
    EmbeddingTower,
    JointForward,
    JointModel,
    MDNHead,
    MDNParams,
    StabilityHead,
    VMFMixtureHead,
)

__all__ = [
    "CategoricalField",
    "ClusterSoftmaxHead",
    "ContextTower",
    "EmbeddingTower",
    "FeatureSpec",
    "HashCategoricalField",
    "JointForward",
    "JointLoss",
    "JointLossConfig",
    "JointLossOutput",
    "JointModel",
    "MDNHead",
    "MDNParams",
    "NumericField",
    "PartitionEnsemble",
    "StabilityHead",
    "VMFMixtureHead",
    "cluster_cross_entropy",
    "coassociation_contrastive_loss",
    "coassociation_matrix",
    "coords_only_feature_spec",
    "default_feature_spec",
    "discover_partition_files",
    "gaussian_geo_target",
    "load_partition_ensemble",
    "mdn_log_prob",
    "mdn_nll",
    "native_preferring_weight",
    "stability_bce",
    "stability_target",
    "symmetric_info_nce",
]


_DATA_NAMES = {
    "BatchIterator",
    "PrefetchingBatchIterator",
    "LandscapeDataset",
    "StratifiedBurstAwareBatchSampler",
    "Standardizer",
    "CategoricalEncoders",
    "build_burst_keys",
    "build_dataset",
    "collate_fn",
    "fit_and_save_encoders",
    "hash_string_to_bucket",
    "load_canonical_cluster_labels",
    "open_embedding_memmap",
}
_TRAIN_NAMES = {"TrainConfig", "train", "build_model", "burst_aware_split"}
_INFERENCE_NAMES = {
    "cosine_retrieval",
    "density_logprob_grid",
    "encode_coords_only",
    "encode_contexts",
    "encode_images",
    "encode_swiss_grid",
    "image_location_density",
    "load_model_from_checkpoint",
    "replace_head_with_vmf",
    "swiss_density_heatmap",
    "swiss_grid_lv95",
    "top_k_clusters",
}


def __getattr__(name):
    # Lazy re-export so importing the package doesn't force loading 7M rows
    # of pandas frames just to access the model classes.
    if name in _DATA_NAMES:
        from . import data as _m
        return getattr(_m, name)
    if name in _TRAIN_NAMES:
        from . import train as _m
        return getattr(_m, name)
    if name in _INFERENCE_NAMES:
        from . import inference as _m
        return getattr(_m, name)
    raise AttributeError(name)
