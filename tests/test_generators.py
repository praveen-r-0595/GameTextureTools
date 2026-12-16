"""Tests for resolution-aware spectral PBR generators."""

from __future__ import annotations

import numpy as np

from gtt.core.generators import (
    generate_edge_from_normal,
    generate_emission_from_albedo,
    generate_hbao_from_height,
    generate_height_from_albedo,
    generate_height_from_normal,
    generate_metallic_from_albedo,
    generate_multiscale_normal,
    generate_opacity_from_albedo,
    generate_roughness_from_pbr,
    generate_sculpt_alpha,
    make_seamless,
)
from gtt.core.models import NormalFormat


def test_delighted_height_and_cavity_roughness() -> None:
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
    grad = np.repeat((xx / 63.0)[:, :, None], 3, axis=2)
    h = generate_height_from_albedo(grad, delight=0.0)
    assert h.shape == (64, 64, 3)
    assert h[:, 0, 0].mean() < h[:, -1, 0].mean()

    albedo = np.full((64, 64, 3), 0.55, dtype=np.float32)
    ao = np.ones((64, 64, 3), dtype=np.float32)
    ao[20:40, 20:40, :] = 0.2  # recessed cavity
    rough = generate_roughness_from_pbr(albedo, height=h, ao=ao)
    assert rough.shape == (64, 64, 3)
    assert float(rough[30, 30, 0]) > float(rough[5, 5, 0]) + 0.2


def test_multiscale_normal_resolution_invariant_and_unit_length() -> None:
    flat = np.full((32, 32, 3), 0.5, dtype=np.float32)
    flat_n = generate_multiscale_normal(flat, strength=3.0)
    assert np.allclose(flat_n[:, :, 0], 0.5, atol=1e-4)
    assert np.allclose(flat_n[:, :, 1], 0.5, atol=1e-4)
    assert np.allclose(flat_n[:, :, 2], 1.0, atol=1e-4)

    for dim in (64, 512):
        yy, xx = np.mgrid[0:dim, 0:dim].astype(np.float32)
        bump = np.exp(-(((xx - dim * 0.5) ** 2 + (yy - dim * 0.5) ** 2) / (2.0 * (dim * 0.12) ** 2)))
        bump_rgb = np.repeat(bump[:, :, None], 3, axis=2)

        n_dx = generate_multiscale_normal(bump_rgb, strength=4.0, normal_format=NormalFormat.DIRECTX, seamless=True)
        n_gl = generate_multiscale_normal(bump_rgb, strength=4.0, normal_format=NormalFormat.OPENGL, seamless=True)

        vecs = n_gl * 2.0 - 1.0
        assert np.allclose(np.linalg.norm(vecs, axis=2), 1.0, atol=1e-4)
        top_y = int(dim * 0.375)
        mid_x = int(dim * 0.5)
        assert float(n_gl[top_y, mid_x, 1]) > 0.55
        assert float(n_dx[top_y, mid_x, 1]) < 0.45


def test_hbao_and_seamless() -> None:
    flat = np.full((32, 32, 3), 0.5, dtype=np.float32)
    assert np.allclose(generate_hbao_from_height(flat), 1.0, atol=1e-5)

    h_pit = np.ones((64, 64, 3), dtype=np.float32)
    h_pit[24:40, 24:40, :] = 0.0
    ao = generate_hbao_from_height(h_pit, intensity=1.2)
    assert float(ao[25, 25, 0]) < float(ao[32, 32, 0]) < float(ao[4, 4, 0])
    assert float(ao[4, 4, 0]) > 0.95

    grad = np.repeat(np.linspace(0.0, 1.0, 64, dtype=np.float32)[None, :, None], 32, axis=0)
    grad = np.repeat(grad, 3, axis=2)
    seamless = make_seamless(grad)
    assert float(np.abs(seamless[:, 0, :] - seamless[:, -1, :]).max()) < 0.08
    assert float(np.abs(seamless[0, :, :] - seamless[-1, :, :]).max()) < 0.08

    nrm = generate_multiscale_normal(grad, strength=2.0)
    nrm_s = make_seamless(nrm, is_normal=True)
    assert np.allclose(np.linalg.norm(nrm_s * 2.0 - 1.0, axis=2), 1.0, atol=1e-4)


def test_metallic_emission_and_opacity() -> None:
    # Matte white plaster must NOT trigger emission or metallic falsely
    plaster = np.full((32, 32, 3), 0.92, dtype=np.float32)
    assert float(generate_emission_from_albedo(plaster).max()) == 0.0
    assert float(generate_metallic_from_albedo(plaster).max()) < 0.05

    # Matte dark wood must NOT trigger metallic or emission
    wood = np.full((32, 32, 3), [0.22, 0.14, 0.09], dtype=np.float32)
    assert float(generate_metallic_from_albedo(wood).max()) == 0.0
    assert float(generate_emission_from_albedo(wood).max()) == 0.0

    # High-contrast bright metallic highlight registers metallic
    chrome = np.full((64, 64, 3), 0.25, dtype=np.float32)
    chrome[16:48, 16:48, :] = 0.95
    metal = generate_metallic_from_albedo(chrome)
    assert float(metal[20, 20, 0]) > 0.25

    # Vivid bright neon triggers emission
    neon = np.zeros((32, 32, 3), dtype=np.float32)
    neon[:, :, :] = [0.2, 0.15, 0.1]
    neon[8:24, 8:24, :] = [1.0, 0.25, 0.05]
    emit = generate_emission_from_albedo(neon)
    assert float(emit[2, 2, 0]) == 0.0
    assert float(emit[16, 16, 0]) > 0.7

    # Opacity handles RGBA and RGB
    rgba = np.ones((16, 16, 4), dtype=np.float32)
    rgba[:, :, 3] = 0.5
    assert np.allclose(generate_opacity_from_albedo(rgba), 0.5, atol=1e-5)
    assert np.allclose(generate_opacity_from_albedo(rgba[:, :, :3]), 1.0)


def test_normal_to_height_edge_and_frequency_weights() -> None:
    dim = 64
    yy, xx = np.mgrid[0:dim, 0:dim].astype(np.float32)
    bump = np.exp(-(((xx - 32.0) ** 2 + (yy - 32.0) ** 2) / (2.0 * 7.0**2)))
    bump_rgb = np.repeat(bump[:, :, None], 3, axis=2)

    for fmt in (NormalFormat.DIRECTX, NormalFormat.OPENGL):
        nrm = generate_multiscale_normal(bump_rgb, strength=4.0, normal_format=fmt, seamless=True)
        h_rec = generate_height_from_normal(nrm, normal_format=fmt, seamless=True)
        assert float(h_rec[32, 32, 0]) > float(h_rec[4, 4, 0]) + 0.35

        edge = generate_edge_from_normal(nrm, normal_format=fmt, radius=2.0, contrast=2.0, seamless=True)
        assert float(edge[32, 32, 0]) > 0.65

        pit = np.repeat((1.0 - bump)[:, :, None], 3, axis=2)
        nrm_pit = generate_multiscale_normal(pit, strength=4.0, normal_format=fmt, seamless=True)
        edge_pit = generate_edge_from_normal(nrm_pit, normal_format=fmt, radius=2.0, contrast=2.0, seamless=True)
        assert float(edge_pit[32, 32, 0]) < 0.35

    flat_n = np.full((32, 32, 3), [0.5, 0.5, 1.0], dtype=np.float32)
    assert np.allclose(generate_edge_from_normal(flat_n), 0.5, atol=1e-4)

    # Color masking isolates target region in Metallic & Roughness
    patches = np.full((64, 64, 3), [0.7, 0.15, 0.15], dtype=np.float32)
    patches[16:48, 16:48] = [0.85, 0.72, 0.25]  # gold patch
    metal_mask = generate_metallic_from_albedo(patches, sample_color=(0.85, 0.72, 0.25), color_tolerance=0.25)
    assert float(metal_mask[32, 32, 0]) > 0.85
    assert float(metal_mask[4, 4, 0]) < 0.15

    rough_mask = generate_roughness_from_pbr(
        patches, sample_color=(0.85, 0.72, 0.25), sample_roughness=0.15, color_tolerance=0.25
    )
    assert float(rough_mask[32, 32, 0]) < 0.25

    # Frequency weights differ cleanly & mirror seamless works for normals
    h_fine = generate_height_from_albedo(patches, fine_weight=0.8, mid_weight=0.15, broad_weight=0.05)
    h_broad = generate_height_from_albedo(patches, fine_weight=0.05, mid_weight=0.15, broad_weight=0.8)
    assert float(np.abs(h_fine - h_broad).max()) > 0.05

    mir_nrm = make_seamless(generate_multiscale_normal(bump_rgb, strength=2.0), is_normal=True, mode="mirror")
    assert np.allclose(np.linalg.norm(mir_nrm * 2.0 - 1.0, axis=2), 1.0, atol=1e-4)


def test_calibrated_normal_strength_and_guided_height_smooth() -> None:
    dim = 128
    yy, xx = np.mgrid[0:dim, 0:dim].astype(np.float32)
    # Subtle low-amplitude undulating relief (std ~ 0.08) like real terrain heightmaps
    wave = 0.5 + 0.11 * np.sin(2.0 * np.pi * xx / 32.0) * np.cos(2.0 * np.pi * yy / 32.0)
    wave_rgb = np.repeat(wave[:, :, None], 3, axis=2)

    gy, gx = np.gradient(wave)
    for fmt in (NormalFormat.DIRECTX, NormalFormat.OPENGL):
        nrm = generate_multiscale_normal(wave_rgb, strength=2.5, normal_format=fmt, seamless=True)
        # Must NOT wash out into flat lavender: strong visible relief!
        assert float(nrm[:, :, 0].std()) > 0.055
        assert float(nrm[:, :, 1].std()) > 0.055
        # High correlation with exact finite-difference gradients
        assert float(np.corrcoef(gx.ravel(), nrm[:, :, 0].ravel())[0, 1]) < -0.85
        corr_y = float(np.corrcoef(gy.ravel(), nrm[:, :, 1].ravel())[0, 1])
        if fmt == NormalFormat.DIRECTX:
            assert corr_y < -0.85
        else:
            assert corr_y > 0.85

    # Guided edge-preserving smoothing suppresses flat-face grain while keeping brick/step edge
    rng = np.random.default_rng(42)
    noisy_step = np.full((dim, dim, 3), 0.25, dtype=np.float32)
    noisy_step[32:96, 32:96] = 0.78
    noisy_step += rng.normal(0.0, 0.05, size=noisy_step.shape).astype(np.float32)
    noisy_step = np.clip(noisy_step, 0.0, 1.0)

    h_raw = generate_height_from_albedo(noisy_step, delight=0.0, smoothness=0.0)
    h_smooth = generate_height_from_albedo(noisy_step, delight=0.0, smoothness=0.65)
    # Flat patch interior variance significantly reduced, while step contrast remains clear
    assert float(h_smooth[44:84, 44:84, 0].std()) < float(h_raw[44:84, 44:84, 0].std()) * 0.75
    assert float(h_smooth[64, 64, 0]) - float(h_smooth[10, 10, 0]) > 0.35


def test_sculpt_alpha_falloff_baselines_and_tileable() -> None:
    dim = 96
    yy, xx = np.mgrid[0:dim, 0:dim].astype(np.float32)
    relief = 0.5 + 0.35 * np.sin(2.0 * np.pi * xx / 16.0) * np.cos(2.0 * np.pi * yy / 16.0)
    h_rgb = np.repeat(relief[:, :, None], 3, axis=2)

    alpha_black = generate_sculpt_alpha(h_rgb, falloff_shape="circle", mid_level=0.0)
    assert alpha_black.shape == (dim, dim, 3)
    assert float(alpha_black[0, 0, 0]) == 0.0
    assert float(alpha_black[-1, -1, 0]) == 0.0
    assert float(alpha_black[24:72, 24:72, 0].std()) > 0.05

    alpha_mid = generate_sculpt_alpha(h_rgb, falloff_shape="circle", mid_level=0.5)
    assert abs(float(alpha_mid[0, 0, 0]) - 0.5) < 1e-4
    assert abs(float(alpha_mid[-1, -1, 0]) - 0.5) < 1e-4
    assert float(alpha_mid[24:72, 24:72, 0].std()) > 0.05

    alpha_sq = generate_sculpt_alpha(h_rgb, falloff_shape="rounded_square", mid_level=0.0)
    assert float(alpha_sq[0, 0, 0]) == 0.0

    alpha_tile = generate_sculpt_alpha(h_rgb, falloff_shape="none", mid_level=0.0)
    assert float(alpha_tile[:12, :12, 0].std()) > 0.05
