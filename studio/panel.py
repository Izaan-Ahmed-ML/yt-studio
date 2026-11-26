import json
from pathlib import Path

from .config import StudioConfig
from .scriptgen import build_prompt, split_scenes


def create_panel(config: StudioConfig):
    import ipywidgets as widgets
    from IPython.display import display

    project = widgets.Text(value=config.project_name, description="Project:")
    look = widgets.Text(value=config.look, description="Look:")
    aspect = widgets.Dropdown(options=["16:9", "9:16"], value=config.aspect, description="Aspect:")
    model = widgets.Dropdown(options=["sdxl", "z-image"], value=config.image_model, description="Model:")
    script = widgets.Textarea(
        value="",
        placeholder="Paste your narration script here...",
        layout=widgets.Layout(width="100%", height="220px"),
    )
    scene_list = widgets.Output()
    log = widgets.Output(
        layout=widgets.Layout(width="100%", height="180px", border="1px solid #bbb")
    )
    status = widgets.HTML(value="<b>Ready</b>")
    scenes = []
    voice_upload = widgets.FileUpload(
        accept=".wav,.mp3,.m4a,.ogg",
        multiple=False,
        description="Upload voice",
    )
    voice_status = widgets.HTML(value="No voice recording loaded")

    def save_config(_=None):
        config.project_name = project.value.strip() or "untitled"
        config.look = look.value.strip()
        config.aspect = aspect.value
        config.image_model = model.value
        config.apply_aspect()
        root = config.project_root
        root.mkdir(parents=True, exist_ok=True)
        (root / "config.json").write_text(
            json.dumps({
                "project_name": config.project_name,
                "look": config.look,
                "aspect": config.aspect,
                "image_model": config.image_model,
                "width": config.width,
                "height": config.height,
            }, indent=2),
            encoding="utf-8",
        )

    def append_log(message: str) -> None:
        with log:
            print(message)

    def save_voice(change):
        if not voice_upload.value:
            return
        save_config()
        item = voice_upload.value[0]
        source_name = item["name"]
        suffix = Path(source_name).suffix.lower() or ".wav"
        target = config.project_root / "voice.wav"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(item["content"])
        voice_status.value = (
            f"<b>Loaded:</b> {source_name} ({len(item['content']) // 1024} KB)"
        )
        append_log(f"Saved voice recording as {target}")

    voice_upload.observe(save_voice, names="value")

    def split(_):
        save_config()
        nonlocal scenes
        scenes = split_scenes(script.value)
        for scene in scenes:
            scene["prompt"] = build_prompt(scene, config.look)
        (config.project_root / "scenes.json").write_text(
            json.dumps(scenes, indent=2), encoding="utf-8"
        )
        with scene_list:
            scene_list.clear_output()
            print(f"{len(scenes)} scenes")
            for scene in scenes:
                print(f"\nScene {scene['id']}: {scene['text']}")
                print(f"Prompt: {scene['prompt']}")
        status.value = f"<b>{len(scenes)} scenes ready</b>"

    def generate_images(_):
        save_config()
        if not scenes:
            append_log("Split the script first.")
            return
        try:
            from .imagegen import ImageGenerator
            generator = ImageGenerator(config)
            for scene in scenes:
                append_log(f"Generating scene {scene['id']}...")
                generator.generate(scene)
            status.value = "<b>Keyframes ready</b>"
        except Exception as exc:
            append_log(f"ERROR: {type(exc).__name__}: {exc}")

    def render(_):
        save_config()
        voice = config.project_root / "voice.wav"
        if not voice.exists():
            append_log("Upload a voice recording to the project as voice.wav.")
            return
        try:
            from .assembly import (
                normalize_voice,
                render_slideshow,
                whisper_subtitles,
            )

            images = sorted((config.project_root / "images").glob("scene-*.png"))
            captions = config.project_root / "captions.srt"
            normalized_voice = normalize_voice(voice)
            whisper_subtitles(normalized_voice, captions)
            output = config.project_root / "final.mp4"
            render_slideshow(
                images, normalized_voice, output, config,
                subtitle_path=captions,
                title=project.value,
            )
            append_log(f"Rendered {output}")
            status.value = "<b>Video ready</b>"
        except Exception as exc:
            append_log(f"ERROR: {type(exc).__name__}: {exc}")

    split_button = widgets.Button(description="Split scenes", button_style="primary")
    split_button.on_click(split)
    image_button = widgets.Button(description="Generate keyframes", button_style="success")
    image_button.on_click(generate_images)
    render_button = widgets.Button(description="Render video", button_style="warning")
    render_button.on_click(render)

    project_tab = widgets.VBox([
        widgets.HTML("<h3>Project settings</h3>"),
        widgets.HBox([project, look]),
        widgets.HBox([aspect, model]),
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
        widgets.HBox([image_button, render_button]),
    ])
    tabs = widgets.Tab([
        project_tab,
        script_tab,
        render_tab,
    ])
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
    return ui
