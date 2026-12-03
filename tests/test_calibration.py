from pathlib import Path

import numpy as np
import pytest

from pitch_eye.calibration import (
    Calibration,
    CalibrationError,
    CameraModel,
    LensDistortion,
    Observations,
    PitchTemplate,
    fit_camera_model,
    load_calibration,
    pitch_mask,
    save_calibration,
    top_down_view,
)

TEMPLATE = PitchTemplate(50.0, 30.0, goal_width_m=5.0)
SIZE = (3840, 2160)


def _ground_truth() -> CameraModel:
    """Camera on the near sideline at the halfway line, looking across the pitch."""
    import cv2

    # Image positions (px) of 4 pitch points for an undistorted view, then distort.
    world = np.array([[0, 30], [50, 30], [10, 0], [40, 0]], dtype=np.float64)
    pixels = np.array([[700, 600], [3140, 600], [-300, 2300], [4140, 2300]], dtype=np.float64)
    shell = CameraModel(*SIZE, np.eye(3))
    h, _ = cv2.findHomography(world, shell.normalize(pixels), 0)
    return CameraModel(*SIZE, h / h[2, 2], LensDistortion(k1=-0.12, k2=0.02, kx=0.05))


def _visible(model: CameraModel, world: np.ndarray) -> np.ndarray:
    px = model.pitch_to_image(world)
    w, h = SIZE
    ok = (px[:, 0] > 0) & (px[:, 0] < w) & (px[:, 1] > 0) & (px[:, 1] < h)
    return px[ok]


def _synthetic_observations(model: CameraModel, noise_px: float, seed: int = 0) -> Observations:
    rng = np.random.default_rng(seed)
    obs = Observations()
    kp = TEMPLATE.keypoints()
    for name in [
        "halfway_far",
        "corner_far_left",
        "corner_far_right",
        "center_spot",
        "goal_left_post_far",
        "goal_right_post_far",
        "goal_left_post_near",
        "goal_right_post_near",
    ]:
        px = model.pitch_to_image(kp[name])[0] + rng.normal(0, noise_px, 2)
        obs.points[name] = (float(px[0]), float(px[1]))
    for name, (p, q) in TEMPLATE.lines().items():
        t = np.linspace(0.02, 0.98, 12)[:, None]
        world = np.asarray(p)[None] + t * (np.asarray(q) - np.asarray(p))[None]
        px = _visible(model, world) + rng.normal(0, noise_px, (1, 2))
        if len(px):
            obs.lines[name] = [(float(x), float(y)) for x, y in px]
    return obs


def test_template_rejects_bad_sizes() -> None:
    with pytest.raises(ValueError):
        PitchTemplate(50, 30, goal_width_m=40)
    with pytest.raises(ValueError):
        PitchTemplate(-1, 30)


def test_distortion_roundtrip() -> None:
    dist = LensDistortion(k1=-0.12, k2=0.02, kx=0.05)
    u = np.random.default_rng(1).uniform(-1, 1, (200, 2)) * [1.0, 0.56]
    np.testing.assert_allclose(dist.undistort(dist.distort(u)), u, atol=1e-7)


def test_pitch_image_roundtrip() -> None:
    model = _ground_truth()
    world = np.array([[5, 25], [25, 15], [45, 28], [25, 3]], dtype=np.float64)
    np.testing.assert_allclose(model.image_to_pitch(model.pitch_to_image(world)), world, atol=1e-4)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_fit_recovers_camera_from_noisy_clicks(seed: int) -> None:
    """Also guards against overfitting: the higher-order distortion terms must not
    bend the model away from the truth in areas without clicks."""
    truth = _ground_truth()
    obs = _synthetic_observations(truth, noise_px=1.5, seed=seed)
    model, report = fit_camera_model(obs, TEMPLATE, SIZE)

    assert report.distortion_params == ("k1", "k2", "k3", "kx", "kx2")
    assert report.rms_m < 0.2
    assert report.rms_px < 3.0
    # Accuracy on the pitch plane over a grid of visible pitch points.
    gx, gy = np.meshgrid(np.linspace(2, 48, 10), np.linspace(2, 28, 8))
    world = np.column_stack([gx.ravel(), gy.ravel()])
    pixels = truth.pitch_to_image(world)
    w, h = SIZE
    ok = (pixels[:, 0] > 0) & (pixels[:, 0] < w) & (pixels[:, 1] > 0) & (pixels[:, 1] < h)
    errors = np.linalg.norm(model.image_to_pitch(pixels[ok]) - world[ok], axis=1)
    assert np.nanmax(errors) < 0.35, f"max error {np.nanmax(errors):.3f}m"


def test_fit_with_lines_and_goal_posts_only() -> None:
    """Real setup: near sideline hidden, no corners clicked; far corners come from
    line intersections, the pitch width from the goal posts."""
    truth = _ground_truth()
    obs = _synthetic_observations(truth, noise_px=1.0)
    obs.points = {k: v for k, v in obs.points.items() if k.startswith("goal_")}
    obs.lines.pop("sideline_near", None)
    model, report = fit_camera_model(obs, TEMPLATE, SIZE)
    back = model.image_to_pitch(truth.pitch_to_image([[25.0, 15.0]]))[0]
    assert np.linalg.norm(back - [25.0, 15.0]) < 0.3
    assert report.rms_px < 3.0


def test_lines_without_near_reference_are_insufficient() -> None:
    truth = _ground_truth()
    obs = _synthetic_observations(truth, noise_px=0.0)
    obs.points.clear()
    obs.lines.pop("sideline_near", None)
    with pytest.raises(CalibrationError):
        fit_camera_model(obs, TEMPLATE, SIZE)


def test_fit_rejects_too_few_clicks() -> None:
    obs = Observations(points={"halfway_far": (1900.0, 600.0)})
    with pytest.raises(CalibrationError):
        fit_camera_model(obs, TEMPLATE, SIZE)


def test_fit_rejects_unknown_landmark() -> None:
    obs = Observations(points={"goal_left_post_far": (1.0, 2.0)})
    with pytest.raises(CalibrationError):
        fit_camera_model(obs, PitchTemplate(50, 30), SIZE)


def test_save_load_roundtrip(tmp_path: Path) -> None:
    truth = _ground_truth()
    obs = _synthetic_observations(truth, noise_px=0.0)
    calib = Calibration(truth, TEMPLATE, obs, None, "clip.MP4", 12.0)
    path = tmp_path / "calib.json"
    save_calibration(path, calib)
    loaded = load_calibration(path)
    np.testing.assert_allclose(loaded.model.homography, truth.homography)
    assert loaded.model.distortion == truth.distortion
    assert loaded.template == TEMPLATE
    assert loaded.observations.points == obs.points
    assert loaded.source_video == "clip.MP4"


def test_render_helpers_shapes() -> None:
    truth = _ground_truth()
    image = np.zeros((SIZE[1], SIZE[0], 3), dtype=np.uint8)
    mask = pitch_mask(truth, TEMPLATE)
    assert mask.shape == (SIZE[1], SIZE[0]) and mask.max() == 255
    top = top_down_view(image, truth, TEMPLATE, px_per_m=10, margin_m=1)
    assert top.shape[:2] == (320, 520)


def test_far_outside_points_project_to_nan_not_inf() -> None:
    """Regression: near-sideline points far outside the image used to explode to
    huge values and crash cv2 drawing."""
    model = _ground_truth()
    far_away = model.pitch_to_image([[25.0, -40.0], [-100.0, 0.0]])
    assert not np.isinf(far_away).any()
    assert np.isnan(far_away).all()


def test_draw_overlay_survives_strong_distortion() -> None:
    from pitch_eye.calibration import draw_overlay

    truth = _ground_truth()
    wild = CameraModel(*SIZE, truth.homography, LensDistortion(k1=-0.6, k2=0.3, kx=0.4))
    image = np.zeros((SIZE[1], SIZE[0], 3), dtype=np.uint8)
    out = draw_overlay(image, wild, TEMPLATE)
    assert out.shape == image.shape


def test_draft_roundtrip(tmp_path: Path) -> None:
    from pitch_eye.calibration import draft_path, load_draft, save_draft

    obs = Observations(points={"halfway_far": (1.0, 2.0)}, lines={"halfway_line": [(3.0, 4.0)]})
    path = draft_path(tmp_path / "calibration.json")
    assert path.name == "calibration.clicks.json"
    save_draft(path, TEMPLATE, obs)
    template, loaded = load_draft(path)
    assert template == TEMPLATE
    assert loaded.points == obs.points and loaded.lines == obs.lines


def test_few_clicks_fall_back_to_simpler_distortion() -> None:
    truth = _ground_truth()
    full = _synthetic_observations(truth, noise_px=0.5)
    few = Observations(
        points=dict(full.points),
        lines={k: v[:1] for k, v in full.lines.items()},
    )
    _, report = fit_camera_model(few, TEMPLATE, SIZE)
    assert report.distortion_params == ("k1", "k2", "kx")


def test_report_lists_meters_for_lines_and_points() -> None:
    truth = _ground_truth()
    obs = _synthetic_observations(truth, noise_px=0.0)
    _, report = fit_camera_model(obs, TEMPLATE, SIZE)
    assert set(report.per_landmark_m) == set(obs.points) | set(obs.lines)
    assert report.max_m < 0.05
    assert "m" in report.summary()


def test_pitch_mask_covers_the_near_side_when_the_near_sideline_is_out_of_view() -> None:
    """Regression: a GoPro high above the near sideline (model fitted on a real clip).
    The near sideline lies outside the lens model's valid area, so filling the
    projected outline cut a chord across the pitch and dropped every player near
    the camera."""
    homography = np.array(
        [
            [1.168125e-01, 1.275373e-02, -2.944832e00],
            [1.210064e-03, -4.342810e-02, 4.227137e-01],
            [-2.012654e-02, 1.425797e-01, 1.0],
        ]
    )
    lens = LensDistortion(k1=-0.36155, k2=0.13639, k3=-0.023632, kx=0.15026, kx2=-0.013778)
    model = CameraModel(*SIZE, homography, lens)
    template = PitchTemplate(50.0, 30.0, goal_width_m=3.6)
    assert np.isnan(model.pitch_to_image([[25.0, -2.0]])).all()  # near sideline: no pixel
    mask = pitch_mask(model, template, margin_m=1.5)
    near = model.pitch_to_image([[25.0, 4.0], [15.0, 6.0], [35.0, 6.0], [25.0, 2.0]])
    off = model.pitch_to_image([[25.0, 34.0], [-6.0, 15.0]])
    assert np.isfinite(near).all() and np.isfinite(off).all()
    assert all(mask[int(y), int(x)] == 255 for x, y in near)
    assert all(mask[int(y), int(x)] == 0 for x, y in off)
