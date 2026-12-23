from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MetricSpec:
    name: str
    direction: str
    attribution: str
    reference: str

    @property
    def lower_is_better(self) -> bool:
        return self.direction == "lower"


def _specs(names: tuple[str, ...], attribution: str, reference: str) -> list[MetricSpec]:
    return [MetricSpec(name, "lower", attribution, reference) for name in names]


METRIC_SPECS = [
    *_specs(
        (
            "feature_delta",
            "feature_measure_moment_delta",
            "feature_measure_local_delta",
            "feature_measure_weighted_delta",
            "feature_measure_struct_delta",
            "feature_measure_struct01_delta",
            "feature_hausdorff_delta",
            "feature_quantile_hausdorff_delta",
            "feature_box_dimension_delta",
            "feature_graph_fundamental_rank_delta",
            "perturbation_capacity_delta",
            "perturbation_capacity_relu_active_delta",
            "perturbation_capacity_above_mean_delta",
            "feature_measure_flow_delta",
            "feature_measure_flow_rel_delta",
            "feature_measure_spatial_gram_delta",
            "feature_measure_spatial_gram_rel_delta",
            "feature_measure_relu_active_delta",
            "feature_measure_relu_active_spatial_delta",
            "feature_measure_relu_active_spatial_rel_delta",
            "feature_measure_relu_active_hybrid_delta",
            "feature_measure_relu_active_hybrid_rel_delta",
            "feature_measure_robust_delta",
            "feature_measure_robust_rel_delta",
            "feature_measure_robust_spatial_delta",
            "feature_measure_robust_spatial_rel_delta",
            "feature_measure_robust_hybrid_delta",
            "feature_measure_robust_hybrid_rel_delta",
        ),
        "Ours",
        "Ours",
    ),
    *_specs(("feature_measure_mmd",), "Ours", "Ours"),
    *_specs(
        ("feature_measure_swd", "feature_measure_cov_delta"),
        "Distribution discrepancy",
        "baseline",
    ),
    *_specs(("fsp_strict_delta", "fsp_delta"), "FSP", "[1,2]"),
    MetricSpec("feature_measure_fsp_rel_multiscale_delta", "lower", "Ours (multiscale channel gram)", "Ours"),
    *_specs(("logit_kl",), "TRADES divergence", "[3]"),
    *_specs(("natural_loss", "adversarial_loss"), "Loss control", "[10]"),
    *_specs(("input_loss_delta",), "Input-loss change", "[8,9]"),
    *_specs(("input_grad_l2",), "Input gradient", "[4,7]"),
    *_specs(("local_logit_lipschitz",), "Local logit sensitivity", "[5,6]"),
    MetricSpec("margin_input_grad_ratio", "higher", "Margin/gradient radius", "[7]"),
    MetricSpec(
        "racl_arch_lipschitz_log_upper",
        "lower",
        "RACL fixed-architecture counterpart",
        "[5]",
    ),
    MetricSpec(
        "racl_fixed_network_log_upper_proxy",
        "lower",
        "RACL generic fixed-network proxy",
        "[5]",
    ),
    MetricSpec(
        "racl_input_gradient_lower",
        "lower",
        "RACL lower term (alias of input_grad_l2)",
        "[5]",
    ),
    MetricSpec("trnas_activation_psi", "higher", "TRNAS activation capability", "[11,12]"),
    MetricSpec("trnas_consistency_phi", "higher", "TRNAS consistency", "[11]"),
    MetricSpec("trnas_r_score", "higher", "TRNAS R-Score", "[11]"),
    # Static spectral concentration + Jacobian spectrum (zero-cost, no perturbation)
    MetricSpec("feature_spectral_erank_static", "lower", "Ours (static spectral)", "Ours"),
    MetricSpec("feature_spectral_participation_ratio_static", "lower", "Ours (static spectral)", "Ours"),
    MetricSpec("feature_spectral_decay_exponent_static", "higher", "Ours (static spectral)", "Ours"),
    MetricSpec("jacobian_spectral_norm", "lower", "Ours (Jacobian spectrum)", "Ours"),
    MetricSpec("jacobian_effective_rank", "lower", "Ours (Jacobian spectrum)", "Ours"),
    MetricSpec("jacobian_spectral_decay", "higher", "Ours (Jacobian spectrum)", "Ours"),
    MetricSpec("perturbation_capacity_signed_delta", "lower", "Ours (signed capacity, ablation)", "Ours"),
    MetricSpec("perturbation_capacity_iqr_delta", "lower", "Ours (IQR capacity)", "Ours"),
    MetricSpec("perturbation_capacity_multiscale_delta", "lower", "Ours (multiscale capacity)", "Ours"),
    MetricSpec("perturbation_capacity_relu_active_multiscale_delta", "lower", "Ours (multiscale active capacity)", "Ours"),
    MetricSpec("perturbation_capacity_topk_delta", "lower", "Ours (top-k capacity)", "Ours"),
    MetricSpec("perturbation_capacity_iqr_active_delta", "lower", "Ours (active IQR capacity)", "Ours"),
    MetricSpec("perturbation_capacity_profile_delta", "lower", "Ours (capacity profile direction)", "Ours"),
    MetricSpec("perturbation_capacity_importance_delta", "lower", "Ours (importance-gated capacity)", "Ours"),
    MetricSpec("perturbation_capacity_gini_delta", "lower", "Ours (spatial-dispersion Gini capacity)", "Ours"),
    MetricSpec("perturbation_capacity_channelwise_delta", "lower", "Ours (per-channel relative capacity)", "Ours"),
    MetricSpec("perturbation_capacity_layerprofile_delta", "lower", "Ours (cross-layer capacity profile)", "Ours"),
    MetricSpec("perturbation_capacity_flow_rel_delta", "lower", "Ours (cross-layer dispersion flow)", "Ours"),
    MetricSpec("feature_measure_flow_rel_multiscale_delta", "lower", "Ours (multiscale flow)", "Ours"),
    MetricSpec("feature_measure_flow_rel_allpairs_delta", "lower", "Ours (all-pairs flow)", "Ours"),
    MetricSpec("feature_measure_flow_corr_rel_delta", "lower", "Ours (cross-layer correlation flow)", "Ours"),
    MetricSpec("feature_measure_channel_gram_cosine_delta", "lower", "Ours E36 (channel-gram angular drift)", "Ours"),
    MetricSpec("feature_measure_channel_gram_centered_rel_delta", "lower", "Ours E36 (centered channel-gram drift)", "Ours"),
    MetricSpec("feature_measure_spatial_gram_cosine_delta", "lower", "Ours E36 (spatial-gram angular drift)", "Ours"),
    MetricSpec("feature_measure_spectrum_js_delta", "lower", "Ours E36 (spectrum JS drift)", "Ours"),
    MetricSpec("feature_measure_spectrum_emd_delta", "lower", "Ours E36 (spectrum EMD drift)", "Ours"),
    MetricSpec("feature_measure_spectrum_hellinger_delta", "lower", "Ours E36 (spectrum Hellinger drift)", "Ours"),
    MetricSpec("feature_measure_flow_corr_angular_delta", "lower", "Ours E36 (flow-correlation angular drift)", "Ours"),
    MetricSpec("feature_measure_flow_corr_symmetric_rel_delta", "lower", "Ours E36 (flow-correlation symmetric drift)", "Ours"),
    MetricSpec("feature_measure_flow_corr_worst_delta", "lower", "Ours E37 preregistered", "Ours"),
    MetricSpec("feature_measure_flow_corr_rms_delta", "lower", "Ours E37 preregistered", "Ours"),
    MetricSpec("feature_measure_flow_corr_tophalf_delta", "lower", "Ours E37 preregistered", "Ours"),
    MetricSpec("feature_measure_spectrum_fisher_rao_delta", "lower", "Ours E37 preregistered", "Ours"),
    MetricSpec("feature_measure_spectrum_triangular_delta", "lower", "Ours E37 preregistered", "Ours"),
    MetricSpec("feature_measure_spectrum_ks_delta", "lower", "Ours E37 preregistered", "Ours"),
    MetricSpec("feature_measure_multiview_geometric_delta", "lower", "Ours E37 preregistered", "Ours"),
    MetricSpec("feature_measure_multiview_max_delta", "lower", "Ours E37 preregistered", "Ours"),
    MetricSpec("feature_measure_multiview_rms_delta", "lower", "Ours E37 preregistered", "Ours"),
    MetricSpec("feature_adv_excess_centered_unit_l2", "lower", "Ours preregistered adversarial-excess feature drift", "Ours"),
    # ECoM3 zero-cost expressivity / trainability proxies (Zhang et al., 2025)
    MetricSpec("ecom3_ntk_cond", "lower", "ECoM3 NTK condition number", "ECoM3"),
    MetricSpec("ecom3_lr_count", "higher", "ECoM3 linear region count (sampled)", "ECoM3"),
    MetricSpec("ecom3_relu_logdet", "higher", "ECoM3 ReLU Hamming-kernel logdet", "ECoM3"),
    MetricSpec("ecom3_jacob_cov", "higher", "ECoM3 Jacobian covariance score", "ECoM3"),
    MetricSpec("ecom3_fm_logdet", "higher", "ECoM3 feature-map cosine-kernel logdet", "ECoM3"),
    MetricSpec("ecom3_gp_logdet", "higher", "ECoM3 parameter-gradient cosine-kernel logdet", "ECoM3"),
    MetricSpec("ecom3_gf_logdet", "higher", "ECoM3 feature-map-gradient cosine-kernel logdet", "ECoM3"),
    # Expanded expressivity / trainability probes (project-designed)
    MetricSpec("exp_label_cka", "higher", "Ours (label-aware feature CKA)", "Ours"),
    MetricSpec("exp_linear_probe_loo", "higher", "Ours (leave-one-out linear probe accuracy)", "Ours"),
    MetricSpec("exp_fisher_ratio", "higher", "Ours (class Fisher separation ratio)", "Ours"),
    MetricSpec("exp_nearest_class_margin", "higher", "Ours (nearest-class cosine margin)", "Ours"),
    MetricSpec("exp_layerwise_feature_diversity", "higher", "Ours (layerwise feature diversity)", "Ours"),
    MetricSpec("exp_layerwise_relu_diversity", "higher", "Ours (layerwise ReLU pattern diversity)", "Ours"),
    MetricSpec("exp_logit_margin", "higher", "Ours (normalised logit margin)", "Ours"),
    MetricSpec("exp_input_gradient_class_margin", "higher", "Ours (input-gradient class consistency margin)", "Ours"),
    # E43: adversarial-excess drift normalised by / combined with expressivity
    MetricSpec("feature_adv_excess_rel_margin", "lower", "Ours E43 (adv-excess drift relative to clean class-centroid capacity)", "Ours"),
    MetricSpec("feature_adv_excess_gap_margin", "lower", "Ours E43 (adv minus random nearest-class-margin degradation)", "Ours"),
    MetricSpec("feature_adv_excess_gap_probe", "lower", "Ours E43 (adv minus random linear-probe degradation)", "Ours"),
    MetricSpec("feature_adv_excess_gap_cka", "lower", "Ours E43 (adv minus random label-CKA degradation)", "Ours"),
    MetricSpec("feature_adv_excess_discriminative", "lower", "Ours E43 (adv-excess drift inside clean discriminative subspace)", "Ours"),
    # E44: second-generation expressivity probes (project-designed)
    MetricSpec("expv2_relu_kernel_logdet", "higher", "Ours E44 (normalised ReLU Hamming-kernel logdet)", "Ours"),
    MetricSpec("expv2_relu_layer_logdet", "higher", "Ours E44 (layerwise normalised ReLU Hamming-kernel logdet)", "Ours"),
    MetricSpec("expv2_relu_effective_rank", "higher", "Ours E44 (effective rank of mean ReLU pattern kernel)", "Ours"),
    MetricSpec("expv2_relu_entropy", "higher", "Ours E44 (mean per-unit ReLU activation entropy)", "Ours"),
    MetricSpec("expv2_relu_label_cka", "higher", "Ours E44 (CKA between ReLU pattern kernel and labels)", "Ours"),
    MetricSpec("expv2_probe_margin", "higher", "Ours E44 (LOO linear-probe normalised margin)", "Ours"),
    MetricSpec("expv2_logit_margin_tail", "higher", "Ours E44 (worst-quartile logit margin)", "Ours"),
    # E45: third-generation ReLU-pattern kernel probes (project-designed)
    MetricSpec("expv3_relu_sim_logdet", "higher", "Ours E45 (concatenated ReLU normalized-Hamming similarity logdet)", "Ours"),
    MetricSpec("expv3_relu_rbf_logdet", "higher", "Ours E45 (concatenated ReLU RBF-Hamming kernel logdet)", "Ours"),
    MetricSpec("expv3_relu_cosine_logdet", "higher", "Ours E45 (concatenated ReLU binary cosine-kernel logdet)", "Ours"),
    MetricSpec("expv3_relu_raw_logdet_norm", "higher", "Ours E45 (ECoM3-style raw Hamming logdet divided by width)", "Ours"),
    MetricSpec("expv3_relu_sim_erank", "higher", "Ours E45 (effective rank of concatenated ReLU similarity kernel)", "Ours"),
    MetricSpec("expv3_relu_mean_distance", "higher", "Ours E45 (mean off-diagonal normalized Hamming distance)", "Ours"),
    MetricSpec("expv3_relu_active_fraction", "higher", "Ours E45 (mean active fraction of ReLU entries)", "Ours"),
    # E46: fourth-generation generic activation-pattern probes (adapted/extended from ECoM3-style pattern kernels)
    MetricSpec("expv4_actbin_raw_logdet_norm_signed", "higher", "E46 adapted from ECoM3 (signed -raw Hamming logdet/width over captured activation patterns)", "Ours (adapted from ECoM3)"),
    MetricSpec("expv4_actbin_sim_logdet", "higher", "E46 adapted from ECoM3 (activation binary normalized-Hamming similarity kernel logdet)", "Ours (adapted from ECoM3)"),
    MetricSpec("expv4_actbin_rbf_logdet", "higher", "E46 adapted from ECoM3 (activation binary RBF-Hamming kernel logdet)", "Ours (adapted from ECoM3)"),
    MetricSpec("expv4_actbin_erank", "higher", "E46 adapted from ECoM3 (effective rank of activation similarity kernel)", "Ours (adapted from ECoM3)"),
    MetricSpec("expv4_actbin_mean_distance", "higher", "E46 adapted from ECoM3 (mean normalized Hamming distance over activation patterns)", "Ours (adapted from ECoM3)"),
    # E47: fifth-generation layer-balanced activation-pattern geometry (self-designed)
    MetricSpec("expv5_pattern_layer_centroid_margin", "higher", "Ours E47 (layer-balanced class-centroid margin in binary activation-pattern space)", "Ours"),
    MetricSpec("expv5_pattern_layer_knn_margin", "higher", "Ours E47 (layer-balanced nearest-same-class vs nearest-other-class normalized Hamming margin)", "Ours"),
    MetricSpec("expv5_pattern_layer_class_r2", "higher", "Ours E47 (layer-balanced class-explained variance R2 of binary activation patterns)", "Ours"),
    MetricSpec("expv5_pattern_layer_bit_entropy", "higher", "Ours E47 (layer-balanced mean per-bit binary activation entropy)", "Ours"),
    MetricSpec("expv5_pattern_layer_rank_pr", "higher", "Ours E47 (layer-balanced participation-ratio effective rank of centered pattern singular values)", "Ours"),
    # E48: sixth-generation layer-balanced pattern geometry and activation stability (self-designed)
    MetricSpec("expv6_pattern_layer_silhouette", "higher", "Ours E48 (layer-balanced silhouette of binary activation patterns in normalised Hamming distance space)", "Ours"),
    MetricSpec("expv6_pattern_layer_centroid_ratio", "higher", "Ours E48 (layer-balanced normalised class-centroid margin ratio in binary activation-pattern space)", "Ours"),
    MetricSpec("expv6_pattern_layer_knn_purity", "higher", "Ours E48 (layer-balanced 5-NN label purity of binary activation patterns)", "Ours"),
    MetricSpec("expv6_pattern_layer_stable_rank", "higher", "Ours E48 (layer-balanced stable rank of the centred binary-activation Gram matrix)", "Ours"),
    MetricSpec("expv6_pattern_layer_spectral_entropy_ratio", "higher", "Ours E48 (layer-balanced normalised spectral entropy of the centred binary-activation Gram matrix)", "Ours"),
    MetricSpec("expv6_pattern_layer_raw_logdet_norm_signed", "higher", "Ours E48 (per-layer signed Hamming logdet/width, E46 decomposition adapted from ECoM3)", "Ours (adapted from ECoM3)"),
    MetricSpec("expv6_pattern_layer_rank_pr_q25", "higher", "Ours E48 (lower-quartile participation-ratio effective rank across activation layers)", "Ours"),
    MetricSpec("expv6_pattern_layer_knn_margin_q25", "higher", "Ours E48 (layer-averaged lower-quartile nearest-neighbour Hamming margin)", "Ours"),
    MetricSpec("expv6_pattern_layer_noise_stability", "higher", "Ours E48 (mean binary activation-pattern retention under fixed random Linf input perturbation)", "Ours"),
    MetricSpec("expv6_pattern_layer_adv_stability", "higher", "Ours E48 (mean binary activation-pattern retention under FGSM Linf input perturbation)", "Ours"),
    # E49: seventh-generation robust-expressivity coupling
    MetricSpec("expv7_robust_standardized_margin", "higher", "Ours E49 (standardised logit margin minus epsilon times first-order L_inf sensitivity)", "Ours"),
    MetricSpec("expv7_pattern_class_margin", "higher", "Ours E49 (mean nearest-other-class normalised Hamming margin of binary activation patterns across layers)", "Ours"),
    MetricSpec("expv7_robust_weighted_pattern_margin", "higher", "Ours E49 (pattern class margin weighted by softplus robust standardised logit margin)", "Ours"),
    MetricSpec("expv7_certified_pattern_margin", "higher", "Ours E49 (pattern class margin times log1p first-order certified radius of standardised logit margin)", "Ours"),
    MetricSpec("expv7_robust_weighted_pattern_logdet", "higher", "Ours E49 (per-sample logdet of a robustness-weighted adaptive-width Hamming pattern kernel)", "Ours"),
    # E50: label-permutation-calibrated expressivity
    MetricSpec("expv8_pattern_margin_alignment", "higher", "Ours E50 (mean binary-pattern class margin minus its label-permutation null, layer-balanced)", "Ours"),
    MetricSpec("expv8_pattern_margin_alignment_z", "higher", "Ours E50 (label-permutation-null effect size of the binary-pattern class margin)", "Ours"),
    MetricSpec("expv8_standardized_margin_alignment", "higher", "Ours E50 (standardised logit margin minus its label-permutation null)", "Ours"),
    MetricSpec("expv8_standardized_margin_alignment_z", "higher", "Ours E50 (label-permutation-null effect size of the standardised logit margin)", "Ours"),
]


METRIC_BY_NAME = {spec.name: spec for spec in METRIC_SPECS}


def canonical_metric_name(name: str) -> str:
    if name == "racl_fixed_network_log_upper_proxy":
        return "racl_arch_lipschitz_log_upper"
    return name
