# YT Studio

YT Studio is a cloud-first notebook application for creating narrated, AI-assisted videos. It uses Kaggle or Colab GPU runtimes and GitHub for source control. It does not require local GPU or CPU rendering.

## Workflow

1. Paste a script and optional voice recording.
2. Split the script into scenes.
3. Generate SSD-1B keyframes on the cloud GPU (Z-Image and SDXL remain selectable).
4. Optionally generate Wan2.1 text-to-video or SVD XT image-to-video clips for selected scenes.
5. Transcribe voice with Whisper and render the final MP4 with FFmpeg.
6. Download the result and upload it to YouTube yourself.

## Repository layout

```text
studio/
  config.py       # channel, runtime, model, and rendering settings
  scriptgen.py    # scene splitting and prompt generation
  imagegen.py     # SSD-1B, Z-Image, and SDXL keyframe backends
  videogen.py     # Wan2.1 text-to-video and SVD XT image-to-video backends
  assembly.py     # Whisper captions and FFmpeg assembly
  panel.py        # notebook control panel
notebooks/
  studio.ipynb    # Kaggle/Colab entry point
tests/
  smoke_test.py   # CPU-only environment checks
```

## Kaggle quick start

1. Push this repository to GitHub.
2. Create a Kaggle notebook and upload `notebooks/studio.ipynb`.
3. Enable GPU, Internet, and a modest storage allowance.
4. Run the setup cell. It clones or pulls the repository and starts the panel.
5. Enter a project name and channel look, optionally add a Gemini API key to rewrite scene prompts, split the script, edit prompts or redo individual keyframes, select a video model and scenes to animate, add voice, and render. Gemini uses the configured default model; set `STUDIO_GEMINI_MODEL` to override it.

Wan2.1 T2V 1.3B is the default Diffusers video model. It generates clips from each scene's visual prompt and narration text, uses FP16, and balances pipeline components across available CUDA GPUs. It is text-to-video and does not condition on the keyframe. Start with 25 frames; Wan frame counts must be in `4*k+1` format.

SVD XT remains selectable for image-to-video generation from each scene keyframe. It runs one pipeline per CUDA GPU with CPU offload; two T4s improve multi-scene throughput but their VRAM is not combined. Begin with 14 or 25 frames. SVD XT does not use the scene text prompt during video generation.

Both backends encode clips with FFmpeg and motion-interpolate to the project's 24 fps output. The Log box prints model-cache free space and peak allocated VRAM. Diffusers downloads only the required model components to the writable Hugging Face cache.

If an earlier Wan2.2 attempt left a partial checkpoint at `/kaggle/working/.cache/wan22-ti2v-5b`, remove only that folder if you need the space. Do not delete the whole Hugging Face cache if you want to keep other downloaded models.

On Kaggle, the Hugging Face cache uses `/tmp/hf-cache` when `/tmp` has more than 25 GiB free; otherwise it falls back to `/kaggle/working/.cache/huggingface` and logs a warning. Colab uses `/content/.cache/huggingface`. Set `STUDIO_HF_HOME` to override the cache location.

Scene duration follows scene word counts, with a two-second minimum per scene; if the recording is shorter than the combined minimum, rendering reports an error. Captions are split into lines of up to seven words. Project backups are ZIP files; on Kaggle they are written to `/kaggle/working` for download.

For Colab, open the notebook in Colab and enable a GPU runtime. The setup cell mounts Google Drive and defaults `STUDIO_PROJECT_ROOT` to `/content/drive/MyDrive/yt-studio-projects`. Set `STUDIO_PROJECT_ROOT` before running setup to use a different mounted Drive folder.

## No local hardware required

All model inference and FFmpeg rendering happen in the selected cloud runtime. The notebook UI is the application interface; no ngrok, public web server, or local application is required.

## Free-platform limitations

- Runtime sessions can disconnect and GPU quotas are limited.
- Kaggle and Colab have different package and storage behavior.
- Model memory use may require smaller resolutions or CPU offloading.
- Whisper and model downloads can take several minutes on the first run.
- Always review YouTube AI-content disclosure and originality requirements.

## Development

The notebook is intended to be edited through GitHub Copilot. It runs a setup check before starting the UI:

```bash
python tests/smoke_test.py
```
