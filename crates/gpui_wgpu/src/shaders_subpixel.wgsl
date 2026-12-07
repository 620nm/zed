// --- subpixel sprites --- //

// Subpixel sprites share the monochrome sprite layout and vertex shader.

struct SubpixelSpriteFragmentOutput {
    @location(0) @blend_src(0) foreground: vec4<f32>,
    @location(0) @blend_src(1) alpha: vec4<f32>,
}

@fragment
fn fs_subpixel_sprite(input: MonoSpriteVarying) -> SubpixelSpriteFragmentOutput {
    var sample = textureSample(t_sprite, s_sprite, input.tile_position).rgb;
    if (gamma_params.is_bgr != 0u) {
        sample = sample.bgr;
    }
    let alpha_corrected = apply_contrast_and_gamma_correction3(sample, input.color.rgb, gamma_params.subpixel_enhanced_contrast, gamma_params.gamma_ratios);

    // Alpha clip after using the derivatives.
    if (any(input.clip_distances < vec4<f32>(0.0)) || any(input.local_clip_distances < vec4<f32>(0.0))) {
        return SubpixelSpriteFragmentOutput(vec4<f32>(0.0), vec4<f32>(0.0));
    }

    var mask_alpha = 1.0;
    if ((input.sprite_id & SIMPLE_PRIMITIVE_FLAG) == 0u) {
        let sprite = load_mono_sprite(input.sprite_id);
        mask_alpha = content_mask_alpha(input.position.xy, sprite.content_mask);
        if (is_transformed(sprite.transformation)
            && has_rounded_corners(sprite.local_content_mask.corner_radii)) {
            mask_alpha *= content_mask_alpha_transformed(input.position.xy, sprite.local_content_mask, sprite.transformation);
        }
    }

    var out = SubpixelSpriteFragmentOutput();
    out.foreground = vec4<f32>(input.color.rgb, 1.0);
    out.alpha = vec4<f32>(input.color.a * alpha_corrected * mask_alpha, 1.0);
    return out;
}
