# YT Studio

YT Studio is a cloud-first notebook application for creating narrated, AI-assisted videos. It uses Kaggle or Colab GPU runtimes and GitHub for source control. It does not require local GPU or CPU rendering.

## Workflow

1. Paste a script and optional voice recording.
2. Split the script into scenes.
3. Generate SSD-1B keyframes on the cloud GPU (Z-Image and SDXL remain selectable).
4. Optionally choose a motion mode per scene: still with slow zoom/pan (default), SVD XT keyframe animation, Wan2.2 keyframe animation, or Wan2.1 text-to-video.
5. Align script-word captions and scene cuts to Whisper timing, then render with crossfades and loudness normalization.
6. Download the result and upload it to YouTube yourself.

## Repository layout

```text
studio/
  config.py       # channel, runtime, model, and rendering settings
  scriptgen.py    # scene splitting and prompt generation
  imagegen.py     # SSD-1B, Z-Image, and SDXL keyframe backends
  videogen.py     # Wan2.1/2.2 video and SVD XT image-to-video backends
  wan22_encode.py # One-GPU FP16 prompt encoding in a short-lived process
  wan22_worker.py # Wan2.2 cached-prompt video generation worker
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
5. Enter a project name and channel look, provide the required Gemini API key, and split the script. Scene creation and all generation/render actions remain blocked until Gemini successfully returns one prompt per scene. After connection, edit prompts or redo individual keyframes, choose a motion mode per scene, add voice, and render. The key stays in memory only; set `STUDIO_GEMINI_MODEL` to override the default model.

Still (zoom/pan) is the default scene mode. Wan2.1 T2V 1.3B generates clips from each scene's visual prompt and narration text, uses FP16, and balances pipeline components across available CUDA GPUs. It is text-to-video and ignores the keyframe, so its content can differ from the approved image. Wan frame counts must be in `4*k+1` format.

Wan2.2 TI2V-5B is available as **Animate keyframe with Wan2.2 (dual GPU)**. It uses the official [Wan2.2 runtime](https://github.com/Wan-Video/Wan2.2) and passes the approved scene image to its image-conditioned generation path. The selective Hugging Face checkpoint download is approximately 34.2 GB; only weights, configuration, and tokenizer files are fetched. Prompts are encoded by UMT5-XXL in FP16 on one GPU in a separate process, which exits before video generation; the worker uses cached embeddings and keeps DiT FSDP across both visible GPUs. This path is experimental on dual 16 GB T4s and requires at least 34 GiB free in the cache. Use `STUDIO_WAN22_CACHE` to select a different temporary cloud-runtime cache. The Log box reports peak allocated VRAM per GPU after the first scene and generation seconds per scene. **Draft** uses a smaller image area and fewer diffusion steps. If dual-GPU generation hits CUDA OOM, it retries once on a single GPU with Wan's low-VRAM options; scenes whose clips still fail are switched to stills with keyframe zoom/pan. The project keeps NumPy 2.x for compatibility with Kaggle's preinstalled binary packages; do not install Wan's full requirements file, which would downgrade NumPy.

SVD XT animates the selected scene's keyframe and does not use its text prompt during video generation. It runs one pipeline per CUDA GPU with CPU offload; two T4s improve multi-scene throughput but their VRAM is not combined. Begin with 14 or 25 frames. The Log box reports measured generation seconds and peak allocated VRAM per GPU for each clip; these are runtime measurements, not fixed T4 guarantees.

Both backends encode clips with FFmpeg and motion-interpolate to the project's 24 fps output. During assembly, each clip is played once; any remaining scene time continues with a slow zoom on its last frame. Scenes crossfade over 0.3 seconds, and all stills receive slow zoom/pan motion. Captions keep the script wording when Whisper alignment succeeds and fall back to Whisper wording with a warning otherwise. Scene cuts use fuzzy transcript matching when possible and log both matched and word-count timing. The optional title defaults to empty, and final audio is loudness-normalized to the configurable target (default -14 LUFS). The Log box reports per-scene source clip frames/FPS/duration, source and rendered frame-change percentages, loudness measurements, and total render time.

SVD XT is licensed under the Stability AI Community License. Section III says: “If You are using or distributing the Stability AI Materials for a Commercial Purpose, You must register with Stability AI”. It also says licenses terminate if you or affiliates exceed USD $1,000,000 annual revenue, after which an enterprise license must be requested. Monetized use may qualify as a Commercial Purpose; review the [full license](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt/blob/main/LICENSE.md) and its definitions before use.

Wan2.1 remains a separate text-to-video option and ignores keyframes. Its frame counts must also be in `4*k+1` format.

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
