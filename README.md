# YT Studio

YT Studio is a cloud-first notebook application for creating narrated, AI-assisted videos. It uses Kaggle or Colab GPU runtimes and GitHub for source control. It does not require local GPU or CPU rendering.

## Workflow

1. Paste a script and optional voice recording.
2. Split the script into scenes.
3. Generate Z-Image or SDXL keyframes on the cloud GPU.
4. Optionally generate Wan 2.2 clips for selected scenes.
5. Transcribe voice with Whisper and render the final MP4 with FFmpeg.
6. Download the result and upload it to YouTube yourself.

## Repository layout

```text
studio/
  config.py       # channel, runtime, model, and rendering settings
  scriptgen.py    # scene splitting and prompt generation
  imagegen.py     # Z-Image and SDXL keyframe backends
  videogen.py     # optional Wan video backend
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
5. Enter a project name and channel look, split the script, generate keyframes, select scenes for Wan animation, add voice, and render.

The Wan button generates an image-to-video clip for each selected scene using the official Wan 2.2 TI2V-5B runtime. Start with one selected scene and 17 frames to test the setup, then increase the frame count for longer clips. Wan clips currently require Kaggle with both T4 GPUs enabled. The project launches Wan's native two-GPU FSDP/Ulysses inference; its attention implementation falls back to PyTorch SDPA when FlashAttention is unavailable. Two T4s provide 30 GB aggregate memory but do not behave like one 30 GB GPU. Generation may be slow or run out of memory. Keyframe-only workflow can run on a single GPU.

The Log box prints detected CUDA devices and samples `nvidia-smi` GPU utilization and memory while Wan is running. It also includes the worker log tail if generation fails. Wan's code and TI2V-5B weights are downloaded on the first clip request to the writable Kaggle cache. Wan's NumPy <2 and Transformers pins are installed into a separate writable package directory and added to the worker's `PYTHONPATH`, keeping Kaggle's main environment on NumPy 2 without relying on `venv` or `ensurepip`. The worker reuses Kaggle's installed CUDA-enabled PyTorch.

The notebook stores Hugging Face model downloads in a writable cache under `/kaggle/working/.cache/huggingface` (or `/content/.cache/huggingface` in Colab), not the system cache.

For Colab, open the notebook in Colab and enable a GPU runtime for the keyframe-only workflow. Wan clips require two visible GPUs and are not currently supported on a single-GPU Colab runtime. Save projects to Google Drive by setting `STUDIO_PROJECT_ROOT` to a Drive folder.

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
