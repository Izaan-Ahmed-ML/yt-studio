import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
import html
import secrets
from threading import Lock
import time
from typing import Any, Callable, Sequence

from .assembly import (
    clear_scene_outputs,
    load_project_scenes,
    load_scene_images,
)
from .config import (
    SCENE_MODE_IMAGE_TO_VIDEO,
    SCENE_MODE_STILL,
    SCENE_MODE_TEXT_TO_VIDEO,
    SCENE_MODE_WAN_IMAGE_TO_VIDEO,
    StudioConfig,
    backup_project,
    configure_model_cache,
    restore_project,
)
from .scriptgen import (
    build_prompt,
    rewrite_prompts_with_gemini,
    split_scenes,
)


def _run_task(
    action: Callable[[], None],
    buttons: Sequence[Any],
    append_log: Callable[[str], None],
) -> None:
    for button in buttons:
        button.disabled = True
    try:
        action()
    except Exception as exc:
        append_log(f"ERROR: {type(exc).__name__}: {exc}")
    finally:
        for button in buttons:
            button.disabled = False


def _partition_scenes_by_device(
    scenes: list[dict],
    device_ids: Sequence[int],
) -> dict[int, list[dict]]:
    if not device_ids:
        raise ValueError("At least one CUDA device is required.")
    return {
        device_id: scenes[index::len(device_ids)]
        for index, device_id in enumerate(device_ids)
    }


def create_panel(config: StudioConfig):
    import ipywidgets as widgets
    from IPython.display import display

    project = widgets.Text(value=config.project_name, description="Project:")
    look = widgets.Text(value=config.look, description="Look:")
    video_title = widgets.Text(
        value=config.video_title,
        description="Video title:",
        placeholder="Optional; leave empty for no title",
        layout=widgets.Layout(width="70%"),
    )
    target_lufs = widgets.FloatSlider(
        value=config.target_lufs,
        min=-24.0,
        max=-8.0,
        step=0.5,
        description="Target LUFS:",
        continuous_update=False,
    )
    aspect = widgets.Dropdown(
        options=["16:9", "9:16"], value=config.aspect, description="Aspect:"
    )
    model = widgets.Dropdown(
        options=[
            ("SSD-1B (recommended)", "ssd-1b"),
            ("Z-Image Turbo", "z-image"),
            ("SDXL", "sdxl"),
        ],
        value=config.image_model,
        description="Model:",
    )
    gemini_status = widgets.HTML(
        value="<b>Gemini API key required before scene processing.</b>"
    )
    gemini_key = widgets.Password(
        value="",
        description="Gemini key (required):",
        placeholder="Required; held in memory only",
    )
    video_frames = widgets.Dropdown(
        options=[13, 14, 25, 49, 81, 121],
        value=config.video_frames,
        description="Clip frames:",
    )
    video_steps = widgets.IntSlider(
        value=config.video_steps,
        min=10,
        max=30,
        step=1,
        description="Video steps:",
        continuous_update=False,
    )
    clip_quality = widgets.Dropdown(
        options=[("Standard", "standard"), ("Draft", "draft")],
        value=getattr(config, "clip_quality", "standard"),
        description="Wan2.2 quality:",
    )
    clip_quality_help = widgets.HTML(
        value=(
            "<small>Draft uses a smaller image area and fewer diffusion "
            "steps. Applies to Wan2.2 TI2V-5B clips.</small>"
        )
    )

    script = widgets.Textarea(
        value="",
        placeholder="Paste your narration script here...",
        layout=widgets.Layout(width="100%", height="220px"),
    )
    scene_list = widgets.Output()
    log = widgets.Output(
        layout=widgets.Layout(width="100%", height="180px", border="1px solid #bbb")
    )
    log_lock = Lock()
    status = widgets.HTML(value="<b>Ready</b>")
    gemini_ready = False
    scenes = []
    scene_widgets = {}
    redo_buttons = []
    task_buttons = []
    image_generator = None
    image_generator_model = None
    video_generators: dict[tuple[str, int], Any] = {}
    voice_upload = widgets.FileUpload(
        accept=".wav,.mp3,.m4a,.ogg",
        multiple=False,
        description="Upload voice",
    )
    voice_status = widgets.HTML(value="No voice recording loaded")
    restore_upload = widgets.FileUpload(
        accept=".zip",
        multiple=False,
        description="Choose backup zip",
    )

    def append_log(message: str) -> None:
        if message.startswith("GEMINI: Connected"):
            gemini_status.value = (
                "<b>Gemini connected; scene prompts were rewritten.</b> "
                "They feed keyframe, Wan image-to-video, and Wan "
                "text-to-video generation; SVD XT uses the keyframe only."
            )
        elif message.startswith("GEMINI:"):
            gemini_status.value = (
                "<small>" + html.escape(message) + "</small>"
            )
        with log_lock:
            with log:
                print(message)

    def run_task(action: Callable[[], None]) -> None:
        try:
            _run_task(action, task_buttons, append_log)
        finally:
            update_gemini_controls()

    def update_gemini_controls() -> None:
        for button in [image_button, clip_button, render_button, *redo_buttons]:
            button.disabled = not gemini_ready

    def require_gemini_ready() -> None:
        if not gemini_ready:
            gemini_status.value = (
                "<b>Gemini connection required. Add a valid API key and "
                "successfully split the script before processing scenes.</b>"
            )
            raise RuntimeError(
                "Gemini is required. Enter a valid Gemini API key and split "
                "the script successfully before generating or rendering."
            )

    def invalidate_gemini_for_script_change(change) -> None:
        nonlocal gemini_ready
        if gemini_ready:
            gemini_ready = False
            message = (
                "GEMINI: Script or style changed; enter the API key and "
                "split the script again before processing."
            )
            gemini_status.value = "<b>" + html.escape(message) + "</b>"
            append_log(message)
            update_gemini_controls()

    script.observe(invalidate_gemini_for_script_change, names="value")
    look.observe(invalidate_gemini_for_script_change, names="value")

    def release_image_generator() -> None:
        if image_generator is not None:
            image_generator.unload()

    def release_video_generator() -> None:
        for video_generator in video_generators.values():
            video_generator.unload()
        video_generators.clear()

    def release_generators() -> None:
        release_image_generator()
        release_video_generator()

    def get_image_generator():
        nonlocal image_generator, image_generator_model
        if image_generator_model != config.image_model:
            release_image_generator()
            image_generator = None
            image_generator_model = None
        if image_generator is None:
            from .imagegen import ImageGenerator

            image_generator = ImageGenerator(config)
            image_generator_model = config.image_model
        return image_generator

    def get_video_generator(mode: str, device_id: int = 0):
        if mode in {
            SCENE_MODE_TEXT_TO_VIDEO,
            SCENE_MODE_WAN_IMAGE_TO_VIDEO,
        }:
            generator_key = (mode, -1)
        elif mode == SCENE_MODE_IMAGE_TO_VIDEO:
            generator_key = (mode, device_id)
        else:
            raise ValueError(f"Unsupported video generation mode: {mode}")
        video_generator = video_generators.get(generator_key)
        if video_generator is None:
            from .videogen import (
                VideoGenerator,
                Wan22VideoGenerator,
                WanVideoGenerator,
            )

            if mode == SCENE_MODE_TEXT_TO_VIDEO:
                video_generator = WanVideoGenerator(config)
            elif mode == SCENE_MODE_WAN_IMAGE_TO_VIDEO:
                video_generator = Wan22VideoGenerator(config)
            else:
                video_generator = VideoGenerator(config, device_id=device_id)
            video_generators[generator_key] = video_generator
        return video_generator

    def save_config(_=None):
        nonlocal image_generator, image_generator_model
        previous_model = config.image_model
        config.project_name = project.value.strip() or "untitled"
        config.look = look.value.strip()
        config.aspect = aspect.value
        config.image_model = model.value
        config.video_title = video_title.value.strip()
        config.target_lufs = target_lufs.value
        config.video_frames = video_frames.value
        config.video_steps = video_steps.value
        config.clip_quality = clip_quality.value
        config.apply_aspect()
        root = config.project_root
        root.mkdir(parents=True, exist_ok=True)
        config_path = root / "config.json"
        if previous_model != config.image_model:
            release_image_generator()
            image_generator = None
            image_generator_model = None
        config_path.write_text(
            json.dumps({
                "project_name": config.project_name,
                "look": config.look,
                "aspect": config.aspect,
                "image_model": config.image_model,
                "video_title": config.video_title,
                "width": config.width,
                "height": config.height,
                "video_frames": config.video_frames,
                "video_steps": config.video_steps,
                "clip_quality": config.clip_quality,
                "target_lufs": config.target_lufs,
            }, indent=2),
            encoding="utf-8",
        )

    def save_scenes() -> None:
        (config.project_root / "scenes.json").write_text(
            json.dumps(scenes, indent=2), encoding="utf-8"
        )

    def update_preview(scene_id: int) -> None:
        preview = scene_widgets[scene_id]["preview"]
        image_path = (
            config.project_root / "images" / f"scene-{scene_id:03d}.png"
        )
        if not image_path.is_file():
            preview.value = b""
            return
        from .imagegen import create_thumbnail

        preview.value = create_thumbnail(image_path)

    def update_video_frame_options() -> None:
        active_modes = {
            scene.get("video_mode", SCENE_MODE_STILL)
            for scene in scenes
        }
        needs_image_to_video = SCENE_MODE_IMAGE_TO_VIDEO in active_modes
        needs_text_to_video = SCENE_MODE_TEXT_TO_VIDEO in active_modes
        needs_wan_image_to_video = (
            SCENE_MODE_WAN_IMAGE_TO_VIDEO in active_modes
        )
        if needs_image_to_video and (
            needs_text_to_video or needs_wan_image_to_video
        ):
            options = [25]
        elif needs_image_to_video:
            options = [14, 25]
        elif needs_text_to_video and needs_wan_image_to_video:
            options = [13, 25, 49, 81]
        elif needs_wan_image_to_video:
            options = [13, 25, 49, 81, 121]
        elif needs_text_to_video:
            options = [13, 25, 49, 81]
        else:
            options = [13, 14, 25, 49, 81]
        video_frames.options = options
        if video_frames.value not in options:
            video_frames.value = 25

    def scene_mode_help(mode: str) -> str:
        if mode == SCENE_MODE_IMAGE_TO_VIDEO:
            return (
                '<small>SVD XT animates this approved keyframe. It ignores '
                'the prompt during video generation. For monetized use, '
                '<a href="https://huggingface.co/stabilityai/'
                'stable-video-diffusion-img2vid-xt/blob/main/LICENSE.md" '
                'target="_blank">review Stability AI Community License, '
                'Section III</a>.</small>'
            )
        if mode == SCENE_MODE_TEXT_TO_VIDEO:
            return (
                "<small>Wan2.1 text-to-video uses the prompt and narration; "
                "it ignores the keyframe and may depict different content. "
                "Frames must be 4*k+1.</small>"
            )
        if mode == SCENE_MODE_WAN_IMAGE_TO_VIDEO:
            return (
                "<small>Wan2.2 TI2V-5B uses this approved keyframe as its "
                "image condition. Experimental dual-GPU FP16 runtime; "
                "downloads about 34.2 GB and requires two CUDA GPUs. "
                "Frames must be 4*k+1.</small>"
            )
        return (
            "<small>Uses the approved keyframe with visible slow zoom and pan."
            "</small>"
        )

    def render_scene_list() -> None:
        scene_widgets.clear()
        redo_buttons.clear()
        migrated = False
        with scene_list:
            scene_list.clear_output()
            print(f"{len(scenes)} scenes")
            for scene in scenes:
                mode = scene.get("video_mode", SCENE_MODE_STILL)
                if mode not in {
                    SCENE_MODE_STILL,
                    SCENE_MODE_IMAGE_TO_VIDEO,
                    SCENE_MODE_TEXT_TO_VIDEO,
                    SCENE_MODE_WAN_IMAGE_TO_VIDEO,
                }:
                    mode = SCENE_MODE_STILL
                if scene.get("video_mode") != mode:
                    scene["video_mode"] = mode
                    scene["clip"] = mode != SCENE_MODE_STILL
                    migrated = True
                prompt_box = widgets.Textarea(
                    value=scene["prompt"],
                    description="Prompt:",
                    layout=widgets.Layout(width="100%", height="90px"),
                )
                prompt_box.observe(
                    lambda change, selected_scene=scene: save_prompt(
                        change, selected_scene
                    ),
                    names="value",
                )
                mode_dropdown = widgets.Dropdown(
                    options=[
                        ("Still (zoom/pan)", SCENE_MODE_STILL),
                        (
                            "Animate keyframe (image-to-video)",
                            SCENE_MODE_IMAGE_TO_VIDEO,
                        ),
                        (
                            "Text-to-video (ignores keyframe)",
                            SCENE_MODE_TEXT_TO_VIDEO,
                        ),
                        (
                            "Animate keyframe with Wan2.2 (dual GPU)",
                            SCENE_MODE_WAN_IMAGE_TO_VIDEO,
                        ),
                    ],
                    value=mode,
                    description="Motion:",
                )
                mode_help = widgets.HTML(value=scene_mode_help(mode))
                mode_dropdown.observe(
                    lambda change, selected_scene=scene, help_widget=mode_help: set_video_mode(
                        change, selected_scene, help_widget
                    ),
                    names="value",
                )
                mode_control = widgets.VBox([mode_dropdown, mode_help])
                preview = widgets.Image(
                    value=b"",
                    format="jpeg",
                    width=240,
                    height=135,
                )
                redo = widgets.Button(
                    description="Redo",
                    button_style="info",
                    layout=widgets.Layout(width="90px"),
                )
                redo.on_click(
                    lambda _, selected_scene=scene: run_task(
                        lambda: redo_scene(selected_scene)
                    )
                )
                scene_widgets[scene["id"]] = {
                    "prompt": prompt_box,
                    "preview": preview,
                    "redo": redo,
                    "mode": mode_dropdown,
                }
                redo_buttons.append(redo)
                try:
                    update_preview(scene["id"])
                except Exception as exc:
                    append_log(
                        f"ERROR: Could not preview scene {scene['id']}: "
                        f"{type(exc).__name__}: {exc}"
                    )
                display(widgets.VBox([
                    widgets.HTML(
                        f"<b>Scene {scene['id']}</b>: {scene['text']}"
                    ),
                    prompt_box,
                    widgets.HBox([preview, redo]),
                    mode_control,
                ]))
        update_video_frame_options()
        if migrated:
            save_scenes()
        task_buttons[:] = base_task_buttons + redo_buttons
        update_gemini_controls()

    def save_prompt(change, scene: dict) -> None:
        try:
            scene["prompt"] = change["new"]
            save_scenes()
        except Exception as exc:
            append_log(f"ERROR: {type(exc).__name__}: {exc}")

    def set_video_mode(change, scene: dict, help_widget) -> None:
        try:
            new_mode = change["new"]
            previous_mode = scene.get("video_mode", SCENE_MODE_STILL)
            scene["video_mode"] = new_mode
            scene["clip"] = new_mode != SCENE_MODE_STILL
            help_widget.value = scene_mode_help(new_mode)
            if previous_mode != new_mode:
                clip_path = (
                    config.project_root
                    / "clips"
                    / f"scene-{scene['id']:03d}.mp4"
                )
                if clip_path.is_file():
                    clip_path.unlink()
                    append_log(
                        f"Removed stale clip for scene {scene['id']} after "
                        "changing its video mode."
                    )
            save_scenes()
            update_video_frame_options()
        except Exception as exc:
            append_log(f"ERROR: {type(exc).__name__}: {exc}")

    def save_voice(change: dict) -> None:
        try:
            if change.get("name") != "value":
                return
            if not voice_upload.value:
                return
            save_config()
            item = (
                next(iter(voice_upload.value.values()))
                if isinstance(voice_upload.value, dict)
                else voice_upload.value[0]
            )
            target = config.project_root / "voice.wav"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(item["content"])
            voice_status.value = (
                f"<b>Loaded:</b> {item['name']} "
                f"({len(item['content']) // 1024} KB)"
            )
            append_log(f"Saved voice recording as {target}")
        except Exception as exc:
            append_log(f"ERROR: {type(exc).__name__}: {exc}")

    voice_upload.observe(save_voice, names="value")

    def split_scenes_action() -> None:
        nonlocal scenes, gemini_ready
        api_key = gemini_key.value
        gemini_ready = False
        update_gemini_controls()
        if not api_key.strip():
            gemini_status.value = (
                "<b>Gemini API key required. No scenes were created.</b>"
            )
            append_log(
                "GEMINI: API key is required; scene processing cannot continue."
            )
            raise ValueError("A Gemini API key is required to split scenes.")
        save_config()
        pending_scenes = split_scenes(script.value)
        if not pending_scenes:
            raise ValueError("Enter a script before splitting scenes.")
        for scene in pending_scenes:
            scene["prompt"] = build_prompt(scene, config.look)
        gemini_status.value = (
            "<small>Checking Gemini and rewriting prompts…</small>"
        )
        prompts = rewrite_prompts_with_gemini(
            pending_scenes,
            config.look,
            api_key,
            log_callback=append_log,
            script=script.value,
            required=True,
        )
        for scene, prompt in zip(pending_scenes, prompts):
            scene["prompt"] = prompt
        scenes = pending_scenes
        gemini_key.value = ""
        gemini_ready = True
        clear_scene_outputs(config.project_root)
        save_scenes()
        render_scene_list()
        status.value = f"<b>{len(scenes)} scenes ready</b>"

    def generate_images_action() -> None:
        require_gemini_ready()
        save_config()
        if not scenes:
            raise ValueError("Split the script first.")
        generator = get_image_generator()
        append_log(
            "IMAGE MODEL DEBUG: Using the editable per-scene visual prompts."
        )
        for scene in scenes:
            append_log(f"Generating scene {scene['id']}...")
            generator.generate(scene)
            update_preview(scene["id"])
        status.value = "<b>Keyframes ready</b>"

    def redo_scene(scene: dict) -> None:
        require_gemini_ready()
        save_config()
        scene["seed"] = secrets.randbelow(2**31)
        save_scenes()
        append_log(f"Re-generating scene {scene['id']} with a new seed...")
        get_image_generator().generate(scene)
        update_preview(scene["id"])
        append_log(f"Updated scene {scene['id']} keyframe.")

    def generate_clips_action() -> None:
        require_gemini_ready()
        save_config()
        selected_scenes = [
            scene for scene in scenes
            if scene.get("video_mode", SCENE_MODE_STILL) != SCENE_MODE_STILL
        ]
        if not selected_scenes:
            raise ValueError(
                "Choose an animation mode in at least one scene's Motion "
                "dropdown in the Script tab."
            )
        image_to_video_scenes = [
            scene for scene in selected_scenes
            if scene.get("video_mode") == SCENE_MODE_IMAGE_TO_VIDEO
        ]
        text_to_video_scenes = [
            scene for scene in selected_scenes
            if scene.get("video_mode") == SCENE_MODE_TEXT_TO_VIDEO
        ]
        wan_image_to_video_scenes = [
            scene for scene in selected_scenes
            if scene.get("video_mode") == SCENE_MODE_WAN_IMAGE_TO_VIDEO
        ]
        keyframe_scenes = image_to_video_scenes + wan_image_to_video_scenes
        missing = [
            scene["id"] for scene in keyframe_scenes
            if not (
                config.project_root
                / "images"
                / f"scene-{scene['id']:03d}.png"
            ).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                "Generate keyframes before image-to-video animation; "
                "missing scene(s): "
                + ", ".join(str(scene_id) for scene_id in missing)
            )
        fallback_scene_ids = set()

        def fallback_to_still(
            scene: dict,
            exc: Exception,
            log_error: bool = True,
        ) -> None:
            scene_id = int(scene["id"])
            clip_path = (
                config.project_root
                / "clips"
                / f"scene-{scene_id:03d}.mp4"
            )
            clip_path.unlink(missing_ok=True)
            scene["video_mode"] = SCENE_MODE_STILL
            scene["clip"] = False
            fallback_scene_ids.add(scene_id)
            if log_error:
                append_log(
                    f"ERROR: Clip generation failed for scene {scene_id} "
                    f"({type(exc).__name__}): {exc}"
                )
            append_log(
                f"CLIP FALLBACK: Scene {scene_id} will render in Still mode "
                "with zoom/pan on its keyframe."
            )

        import torch

        if not torch.cuda.is_available():
            error = RuntimeError("Video generation requires a CUDA GPU runtime.")
            for scene in selected_scenes:
                fallback_to_still(scene, error)
            save_scenes()
            status.value = "<b>Clips unavailable; rendering stills</b>"
            return
        release_image_generator()
        for scene in selected_scenes:
            old_clip = (
                config.project_root
                / "clips"
                / f"scene-{scene['id']:03d}.mp4"
            )
            old_clip.unlink(missing_ok=True)

        if image_to_video_scenes:
            worker_count = min(
                torch.cuda.device_count(),
                len(image_to_video_scenes),
            )
            if worker_count < 1:
                raise RuntimeError("No CUDA devices are available for SVD XT.")
            device_ids = list(range(worker_count))
            assignments = _partition_scenes_by_device(
                image_to_video_scenes, device_ids
            )
            append_log(
                "MODEL DEBUG: SVD XT keyframe animation across "
                + ", ".join(f"cuda:{device_id}" for device_id in device_ids)
                + "."
            )
            device_generators = {
                device_id: get_video_generator(
                    SCENE_MODE_IMAGE_TO_VIDEO, device_id
                )
                for device_id in device_ids
            }

            def generate_on_device(
                device_id: int, device_scenes: list[dict]
            ) -> None:
                generator = device_generators[device_id]
                try:
                    try:
                        generator.load(log_callback=append_log)
                    except Exception as exc:
                        for scene in device_scenes:
                            fallback_to_still(scene, exc)
                        return
                    for scene in device_scenes:
                        keyframe = (
                            config.project_root
                            / "images"
                            / f"scene-{scene['id']:03d}.png"
                        )
                        append_log(
                            f"Generating SVD XT image-to-video clip for scene "
                            f"{scene['id']} ({config.video_frames} frames) "
                            f"on cuda:{device_id}; the scene prompt is ignored."
                        )
                        try:
                            clip = generator.generate(
                                scene, keyframe, log_callback=append_log
                            )
                            append_log(f"Saved animated clip: {clip}")
                        except Exception as exc:
                            fallback_to_still(scene, exc)
                finally:
                    generator.unload()

            with ThreadPoolExecutor(max_workers=worker_count) as executor:
                futures = {
                    executor.submit(
                        generate_on_device, device_id, device_scenes
                    ): device_scenes
                    for device_id, device_scenes in assignments.items()
                }
                for future in as_completed(futures):
                    try:
                        future.result()
                    except Exception as exc:
                        for scene in futures[future]:
                            clip_path = (
                                config.project_root
                                / "clips"
                                / f"scene-{scene['id']:03d}.mp4"
                            )
                            if not clip_path.is_file():
                                fallback_to_still(scene, exc)

        if text_to_video_scenes:
            generator = get_video_generator(SCENE_MODE_TEXT_TO_VIDEO)
            try:
                try:
                    generator.load(log_callback=append_log)
                except Exception as exc:
                    for scene in text_to_video_scenes:
                        fallback_to_still(scene, exc)
                else:
                    for scene in text_to_video_scenes:
                        append_log(
                            f"Generating Wan2.1 text-to-video clip for scene "
                            f"{scene['id']} ({config.video_frames} frames); "
                            "the keyframe is ignored."
                        )
                        try:
                            clip = generator.generate(
                                scene, log_callback=append_log
                            )
                            append_log(f"Saved animated clip: {clip}")
                        except Exception as exc:
                            fallback_to_still(scene, exc)
            finally:
                generator.unload()

        if wan_image_to_video_scenes:
            generator = get_video_generator(SCENE_MODE_WAN_IMAGE_TO_VIDEO)
            try:
                append_log(
                    "MODEL DEBUG: Starting experimental Wan2.2 TI2V-5B "
                    "image-to-video using two CUDA GPUs. The approved "
                    "keyframes condition the generated clips."
                )
                try:
                    clips = generator.generate_many(
                        wan_image_to_video_scenes,
                        log_callback=append_log,
                    )
                    for clip in clips:
                        append_log(
                            f"Saved Wan2.2 keyframe-conditioned clip: {clip}"
                        )
                except Exception as exc:
                    detail = str(exc)
                    if detail.startswith(("CUDA OOM", "Wan2.2 ")):
                        append_log(detail)
                    else:
                        append_log(
                            f"ERROR: Wan2.2 clip generation failed "
                            f"({type(exc).__name__}): {exc}"
                        )
                    for scene in wan_image_to_video_scenes:
                        clip_path = (
                            config.project_root
                            / "clips"
                            / f"scene-{scene['id']:03d}.mp4"
                        )
                        if not clip_path.is_file():
                            fallback_to_still(scene, exc, log_error=False)
            finally:
                generator.unload()
        if fallback_scene_ids:
            save_scenes()
            for scene_id in fallback_scene_ids:
                scene_control = scene_widgets.get(scene_id)
                if scene_control is not None:
                    scene_control["mode"].value = SCENE_MODE_STILL
            append_log(
                "CLIP FALLBACK SUMMARY: scenes rendered in Still mode: "
                + ", ".join(str(scene_id) for scene_id in sorted(fallback_scene_ids))
                + "."
            )
        status.value = "<b>Animated clips ready</b>"

    def render_action() -> None:
        render_started = time.perf_counter()
        try:
            require_gemini_ready()
            save_config()
            voice = config.project_root / "voice.wav"
            if not voice.is_file():
                raise FileNotFoundError(
                    f"Upload a voice recording to the project as voice.wav: "
                    f"{voice}"
                )
            from .assembly import (
                normalize_voice,
                render_slideshow,
                whisper_subtitles,
            )

            manifest_scenes, images = load_scene_images(config.project_root)
            scene_ids = [scene["id"] for scene in manifest_scenes]
            scene_texts = [scene["text"] for scene in manifest_scenes]
            scene_modes = [
                scene.get("video_mode", SCENE_MODE_STILL)
                for scene in manifest_scenes
            ]
            missing_clip_ids = []
            for index, (scene_id, mode) in enumerate(
                zip(scene_ids, scene_modes)
            ):
                clip_path = (
                    config.project_root
                    / "clips"
                    / f"scene-{scene_id:03d}.mp4"
                )
                if mode != SCENE_MODE_STILL and not clip_path.is_file():
                    manifest_scenes[index]["video_mode"] = SCENE_MODE_STILL
                    manifest_scenes[index]["clip"] = False
                    scene_modes[index] = SCENE_MODE_STILL
                    missing_clip_ids.append(scene_id)
            if missing_clip_ids:
                scenes[:] = manifest_scenes
                save_scenes()
                render_scene_list()
                append_log(
                    "CLIP FALLBACK: missing clip(s) switched to Still mode "
                    "with keyframe zoom/pan for scene(s): "
                    + ", ".join(str(scene_id) for scene_id in missing_clip_ids)
                    + "."
                )
            clips = {
                scene_id: (
                    config.project_root
                    / "clips"
                    / f"scene-{scene_id:03d}.mp4"
                )
                for scene_id, mode in zip(scene_ids, scene_modes)
                if mode != SCENE_MODE_STILL
            }
            captions = config.project_root / "captions.srt"
            normalized_voice = normalize_voice(voice)
            release_generators()
            try:
                transcript_segments = whisper_subtitles(
                    normalized_voice,
                    captions,
                    script_texts=scene_texts,
                    log_callback=append_log,
                )
            finally:
                release_generators()
            output = config.project_root / "final.mp4"
            render_slideshow(
                images,
                normalized_voice,
                output,
                config,
                subtitle_path=captions,
                title=video_title.value.strip(),
                video_paths=clips,
                scene_texts=scene_texts,
                scene_ids=scene_ids,
                scene_modes=scene_modes,
                transcript_segments=transcript_segments,
                target_lufs=target_lufs.value,
                log_callback=append_log,
            )
            append_log(f"Rendered {output}")
            status.value = "<b>Video ready</b>"
        finally:
            append_log(
                f"RENDER SUMMARY: total workflow render time "
                f"{time.perf_counter() - render_started:.1f}s."
            )

    def backup_action() -> None:
        save_config()
        archive = backup_project(config.project_root)
        append_log(f"Backed up project to {archive}")

    def restore_action() -> None:
        save_config()
        uploaded = restore_upload.value
        if not uploaded:
            raise ValueError("Choose a project backup .zip file first.")
        item = (
            next(iter(uploaded.values()))
            if isinstance(uploaded, dict)
            else uploaded[0]
        )
        restore_project(BytesIO(item["content"]), config.project_root)
        scenes[:] = load_project_scenes(config.project_root)
        render_scene_list()
        append_log(f"Restored project from {item['name']} to {config.project_root}")
        status.value = "<b>Project restored</b>"

    split_button = widgets.Button(description="Split scenes", button_style="primary")
    image_button = widgets.Button(
        description="Generate keyframes", button_style="success"
    )
    clip_button = widgets.Button(
        description="Generate video clips", button_style="success"
    )
    render_button = widgets.Button(description="Render video", button_style="warning")
    backup_button = widgets.Button(
        description="Backup project (zip)", button_style="info"
    )
    restore_button = widgets.Button(description="Restore from zip", button_style="info")
    base_task_buttons = [
        split_button,
        image_button,
        clip_button,
        render_button,
        backup_button,
        restore_button,
    ]
    task_buttons[:] = base_task_buttons
    split_button.on_click(lambda _: run_task(split_scenes_action))
    image_button.on_click(lambda _: run_task(generate_images_action))
    clip_button.on_click(lambda _: run_task(generate_clips_action))
    render_button.on_click(lambda _: run_task(render_action))
    backup_button.on_click(lambda _: run_task(backup_action))
    restore_button.on_click(lambda _: run_task(restore_action))
    update_gemini_controls()

    project_tab = widgets.VBox([
        widgets.HTML("<h3>Project settings</h3>"),
        widgets.HBox([project, look]),
        widgets.HBox([aspect, model]),
        gemini_key,
        gemini_status,
        widgets.HBox([backup_button, restore_button]),
        restore_upload,
    ])
    script_tab = widgets.VBox([
        widgets.HTML("<h3>Script and scenes</h3>"),
        script,
        split_button,
        scene_list,
    ])
    render_tab = widgets.VBox([
        widgets.HTML("<h3>Voice and final render</h3>"),
        voice_upload,
        voice_status,
        video_title,
        target_lufs,
        widgets.HBox([video_frames, video_steps, clip_quality]),
        clip_quality_help,
        widgets.HBox([image_button, clip_button, render_button]),
    ])
    tabs = widgets.Tab([project_tab, script_tab, render_tab])
    tabs.set_title(0, "1. Project")
    tabs.set_title(1, "2. Script")
    tabs.set_title(2, "3. Images + Render")

    ui = widgets.VBox([
        widgets.HTML(
            "<div style='padding:12px;background:#111827;color:white;"
            "border-radius:8px'><h2 style='margin:0'>YT Studio</h2>"
            "<div>Cloud video workspace</div></div>"
        ),
        tabs,
        status,
        widgets.HTML("<h3>Log</h3>"),
        log,
    ])
    display(ui)
    try:
        configure_model_cache(append_log)
    except Exception as exc:
        append_log(f"ERROR: {type(exc).__name__}: {exc}")
    return ui
