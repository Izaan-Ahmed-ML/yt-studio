import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
import secrets
from threading import Lock
from typing import Any, Callable, Sequence

from .assembly import (
    clear_scene_outputs,
    load_project_scenes,
    load_scene_images,
)
from .config import (
    StudioConfig,
    VIDEO_MODEL_SVD,
    VIDEO_MODEL_WAN,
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
    video_model = widgets.Dropdown(
        options=[
            ("Wan2.1 T2V 1.3B (prompt-to-video)", VIDEO_MODEL_WAN),
            ("SVD XT (keyframe image-to-video)", VIDEO_MODEL_SVD),
        ],
        value=config.video_model,
        description="Video model:",
    )
    video_model_help = widgets.HTML()
    gemini_key = widgets.Password(
        value="",
        description="Gemini key:",
        placeholder="Optional; held in memory only",
    )
    video_frames = widgets.Dropdown(
        options=[13, 14, 25, 49, 81],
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

    def update_video_model_help(_=None) -> None:
        if video_model.value == VIDEO_MODEL_WAN:
            options = [13, 25, 49, 81]
            video_model_help.value = (
                "<small>Wan generates from the scene prompt and text; it does "
                "not use the keyframe. Frames must be 4*k+1.</small>"
            )
        else:
            options = [14, 25]
            video_model_help.value = (
                "<small>SVD XT animates the scene keyframe image.</small>"
            )
        video_frames.options = options
        if video_frames.value not in options:
            video_frames.value = 25

    video_model.observe(update_video_model_help, names="value")
    update_video_model_help()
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
    scenes = []
    scene_widgets = {}
    redo_buttons = []
    task_buttons = []
    image_generator = None
    image_generator_model = None
    video_generators: dict[int, Any] = {}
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
        with log_lock:
            with log:
                print(message)

    def run_task(action: Callable[[], None]) -> None:
        _run_task(action, task_buttons, append_log)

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

    def get_video_generator(device_id: int = 0):
        if config.video_model == VIDEO_MODEL_WAN:
            generator_key = -1
        elif config.video_model == VIDEO_MODEL_SVD:
            generator_key = device_id
        else:
            raise ValueError(f"Unsupported video model: {config.video_model}")
        video_generator = video_generators.get(generator_key)
        if video_generator is None:
            from .videogen import VideoGenerator, WanVideoGenerator

            if config.video_model == VIDEO_MODEL_WAN:
                video_generator = WanVideoGenerator(config)
            else:
                video_generator = VideoGenerator(config, device_id=device_id)
            video_generators[generator_key] = video_generator
        return video_generator

    def save_config(_=None):
        nonlocal image_generator, image_generator_model
        previous_model = config.image_model
        previous_video_model = config.video_model
        config.project_name = project.value.strip() or "untitled"
        config.look = look.value.strip()
        config.aspect = aspect.value
        config.image_model = model.value
        config.video_model = video_model.value
        config.video_frames = video_frames.value
        config.video_steps = video_steps.value
        config.apply_aspect()
        root = config.project_root
        root.mkdir(parents=True, exist_ok=True)
        config_path = root / "config.json"
        stored_video_model = VIDEO_MODEL_SVD
        if config_path.is_file():
            stored_config = json.loads(config_path.read_text(encoding="utf-8"))
            stored_video_model = stored_config.get(
                "video_model", VIDEO_MODEL_SVD
            )
        if previous_model != config.image_model:
            release_image_generator()
            image_generator = None
            image_generator_model = None
        if (
            previous_video_model != config.video_model
            or stored_video_model != config.video_model
        ):
            release_video_generator()
            clips_dir = config.project_root / "clips"
            if clips_dir.is_dir():
                removed_clips = 0
                for clip in clips_dir.glob("scene-*.mp4"):
                    clip.unlink()
                    removed_clips += 1
                if removed_clips:
                    append_log(
                        "Cleared clips generated by the previous video model."
                    )
        config_path.write_text(
            json.dumps({
                "project_name": config.project_name,
                "look": config.look,
                "aspect": config.aspect,
                "image_model": config.image_model,
                "video_model": config.video_model,
                "width": config.width,
                "height": config.height,
                "video_frames": config.video_frames,
                "video_steps": config.video_steps,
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

    def render_scene_list() -> None:
        scene_widgets.clear()
        redo_buttons.clear()
        with scene_list:
            scene_list.clear_output()
            print(f"{len(scenes)} scenes")
            for scene in scenes:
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
                animate = widgets.Checkbox(
                    value=scene.get("clip", False),
                    description="Generate animated clip",
                    indent=False,
                )
                animate.observe(
                    lambda change, selected_scene=scene: set_clip(
                        change, selected_scene
                    ),
                    names="value",
                )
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
                    animate,
                ]))
        task_buttons[:] = base_task_buttons + redo_buttons

    def save_prompt(change, scene: dict) -> None:
        try:
            scene["prompt"] = change["new"]
            save_scenes()
        except Exception as exc:
            append_log(f"ERROR: {type(exc).__name__}: {exc}")

    def set_clip(change, scene: dict) -> None:
        try:
            scene["clip"] = change["new"]
            save_scenes()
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
        api_key = gemini_key.value
        gemini_key.value = ""
        save_config()
        nonlocal scenes
        scenes = split_scenes(script.value)
        for scene in scenes:
            scene["prompt"] = build_prompt(scene, config.look)
        if api_key.strip():
            prompts = rewrite_prompts_with_gemini(
                scenes,
                config.look,
                api_key,
                log_callback=append_log,
                script=script.value,
            )
            for scene, prompt in zip(scenes, prompts):
                scene["prompt"] = prompt
        clear_scene_outputs(config.project_root)
        save_scenes()
        render_scene_list()
        status.value = f"<b>{len(scenes)} scenes ready</b>"

    def generate_images_action() -> None:
        save_config()
        if not scenes:
            raise ValueError("Split the script first.")
        generator = get_image_generator()
        for scene in scenes:
            append_log(f"Generating scene {scene['id']}...")
            generator.generate(scene)
            update_preview(scene["id"])
        status.value = "<b>Keyframes ready</b>"

    def redo_scene(scene: dict) -> None:
        save_config()
        scene["seed"] = secrets.randbelow(2**31)
        save_scenes()
        append_log(f"Re-generating scene {scene['id']} with a new seed...")
        get_image_generator().generate(scene)
        update_preview(scene["id"])
        append_log(f"Updated scene {scene['id']} keyframe.")

    def generate_clips_action() -> None:
        save_config()
        selected_scenes = [scene for scene in scenes if scene.get("clip")]
        if not selected_scenes:
            raise ValueError(
                "Select at least one scene for animation in the Script tab."
            )
        if config.video_model == VIDEO_MODEL_SVD:
            missing = [
                scene["id"] for scene in selected_scenes
                if not (
                    config.project_root
                    / "images"
                    / f"scene-{scene['id']:03d}.png"
                ).is_file()
            ]
            if missing:
                raise FileNotFoundError(
                    "Generate keyframes before SVD XT animation; "
                    "missing scene(s): "
                    + ", ".join(str(scene_id) for scene_id in missing)
                )
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError(
                f"{config.video_model} video generation requires a CUDA GPU runtime."
            )
        release_image_generator()

        if config.video_model == VIDEO_MODEL_WAN:
            generator = get_video_generator()
            try:
                generator.load(log_callback=append_log)
                for scene in selected_scenes:
                    append_log(
                        f"Generating Wan2.1 T2V clip for scene {scene['id']} "
                        f"({config.video_frames} frames)..."
                    )
                    clip = generator.generate(
                        scene, log_callback=append_log
                    )
                    append_log(f"Saved animated clip: {clip}")
            finally:
                generator.unload()
            status.value = "<b>Animated clips ready</b>"
            return

        worker_count = min(
            torch.cuda.device_count(),
            len(selected_scenes),
        )
        if worker_count < 1:
            raise RuntimeError("No CUDA devices are available for SVD XT.")
        device_ids = list(range(worker_count))
        assignments = _partition_scenes_by_device(selected_scenes, device_ids)
        append_log(
            "MODEL DEBUG: Generating clips across "
            + ", ".join(f"cuda:{device_id}" for device_id in device_ids)
            + "."
        )
        device_generators = {
            device_id: get_video_generator(device_id)
            for device_id in device_ids
        }

        def generate_on_device(device_id: int, device_scenes: list[dict]) -> None:
            generator = device_generators[device_id]
            try:
                generator.load(log_callback=append_log)
                for scene in device_scenes:
                    keyframe = (
                        config.project_root
                        / "images"
                        / f"scene-{scene['id']:03d}.png"
                    )
                    append_log(
                        f"Generating SVD XT clip for scene {scene['id']} "
                        f"({config.video_frames} frames) on cuda:{device_id}..."
                    )
                    clip = generator.generate(
                        scene, keyframe, log_callback=append_log
                    )
                    append_log(f"Saved animated clip: {clip}")
            finally:
                generator.unload()

        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = [
                executor.submit(generate_on_device, device_id, device_scenes)
                for device_id, device_scenes in assignments.items()
            ]
            for future in as_completed(futures):
                future.result()
        status.value = "<b>Animated clips ready</b>"

    def render_action() -> None:
        save_config()
        voice = config.project_root / "voice.wav"
        if not voice.is_file():
            raise FileNotFoundError(
                f"Upload a voice recording to the project as voice.wav: {voice}"
            )
        from .assembly import (
            normalize_voice,
            render_slideshow,
            whisper_subtitles,
        )

        manifest_scenes, images = load_scene_images(config.project_root)
        scene_ids = [scene["id"] for scene in manifest_scenes]
        scene_texts = [scene["text"] for scene in manifest_scenes]
        clips = {
            int(path.stem.split("-")[-1]): path
            for path in (config.project_root / "clips").glob("scene-*.mp4")
            if int(path.stem.split("-")[-1]) in scene_ids
        }
        captions = config.project_root / "captions.srt"
        normalized_voice = normalize_voice(voice)
        release_generators()
        try:
            whisper_subtitles(normalized_voice, captions)
        finally:
            release_generators()
        output = config.project_root / "final.mp4"
        render_slideshow(
            images,
            normalized_voice,
            output,
            config,
            subtitle_path=captions,
            title=project.value,
            video_paths=clips,
            scene_texts=scene_texts,
            scene_ids=scene_ids,
        )
        append_log(f"Rendered {output}")
        status.value = "<b>Video ready</b>"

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

    project_tab = widgets.VBox([
        widgets.HTML("<h3>Project settings</h3>"),
        widgets.HBox([project, look]),
        widgets.HBox([aspect, model]),
        widgets.HBox([video_model]),
        video_model_help,
        gemini_key,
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
        widgets.HBox([video_frames, video_steps]),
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
