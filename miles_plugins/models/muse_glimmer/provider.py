"""Build a Glimmer model stage for the Miles Megatron trainer."""

from miles.utils.hf_utils.config import load_hf_config


def _require_glimmer_bridge() -> None:
    message = (
        "Muse Glimmer 1.5 requires Megatron Bridge with absolute final RMSNorm support. "
        "Use the Bridge revision and its Megatron-LM submodule listed in docs/advanced/lora.md."
    )
    try:
        from megatron.bridge.models.muse_glimmer import MuseGlimmerTransformerConfig
    except ImportError as error:
        if error.name not in {"megatron.bridge", "megatron.bridge.models", "megatron.bridge.models.muse_glimmer"}:
            raise
        raise RuntimeError(message) from error
    if not hasattr(
        MuseGlimmerTransformerConfig, "final_norm_zero_centered_gamma"
    ):  # config-access-exempt: older Bridge builds only implement offset gains
        raise RuntimeError(message)


def _validate_geometry(backend, text):
    # The raw weight exporter reads these dimensions from the Megatron arguments.
    for field, expected in (
        ("num_layers", text.num_hidden_layers),
        ("hidden_size", text.hidden_size),
        ("ffn_hidden_size", text.intermediate_size),
        ("num_attention_heads", text.num_attention_heads),
        ("num_query_groups", text.num_key_value_heads),
        ("kv_channels", text.head_dim),
        ("vocab_size", text.vocab_size),
    ):
        actual = getattr(backend, field)  # config-access-exempt: fields enumerated above
        if actual != expected:
            raise ValueError(f"Glimmer {field}={actual} differs from checkpoint value {expected}")


def muse_glimmer_model_provider(pre_process=True, post_process=True, vp_stage=None, *, args):
    """Use the Bridge builder for both full weights and frozen-base native LoRA."""
    _require_glimmer_bridge()
    from megatron.bridge import AutoBridge
    from megatron.core.process_groups_config import ProcessGroupCollection

    from miles.backends.megatron_utils.model_provider import _apply_bridge_runtime_config, _wrap_bridge_forward

    hf_config = load_hf_config(args.hf_checkpoint)
    if hf_config.model_type != "muse_glimmer":
        raise ValueError(f"Expected a muse_glimmer checkpoint, got {hf_config.model_type}")
    _validate_geometry(args.backend, hf_config.text_config)
    config = AutoBridge.from_hf_config(hf_config).get_model_config()
    if config.transformer.final_norm_zero_centered_gamma:
        raise ValueError("Glimmer 1.5 requires an absolute final RMSNorm weight in Megatron Bridge")
    _apply_bridge_runtime_config(config.transformer, args)
    config.transformer.transformer_impl = args.backend.transformer_impl
    config.transformer.apply_rope_fusion = args.backend.apply_rope_fusion
    config.transformer.masked_softmax_fusion = args.backend.masked_softmax_fusion
    config.transformer.attention_softmax_in_fp32 = True
    config.transformer.flash_attention_version = args.backend.flash_attention_version
    config.transformer.batch_invariant_mode = args.backend.batch_invariant_mode
    config.transformer.batch_invariant_backend = args.backend.batch_invariant_backend
    if config.transformer.batch_invariant_mode and config.transformer.qk_scale_factor is not None:
        # The rollout scales the attention logits once, so the query is not rounded twice.
        config.transformer.softmax_scale *= config.transformer.qk_scale_factor
        config.transformer.qk_scale_factor = None
    config.finalize()
    builder = config.get_builder_cls()(config)
    model = builder.build_model(
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        pre_process=pre_process,
        post_process=post_process,
        vp_stage=vp_stage,
    )

    if config.transformer.batch_invariant_mode:
        from miles_plugins.models.muse_glimmer.precision import install_rollout_attention

        # Only the builder config carries it, and the rollout kernel computes its own angles.
        model.rotary_base = config.rotary_base
        install_rollout_attention(model)
    _wrap_bridge_forward(model)
    return model
