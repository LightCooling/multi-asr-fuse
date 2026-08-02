# GigaAM Remote Code Review

Reviewed on 2026-08-02 before enabling `ai-sage/GigaAM-Multilingual` in the service runner.

## Reviewed Scope

- `large_ctc` commit: `3905cd51c3ed4e88c8edf33f3302969ba480a327`
- `ctc` commit: `2f8a57144e6ec3adfd32fe0484d9ea9913305bc8`
- `modeling_gigaam.py` SHA-256 in both revisions:
  `6d02e640fbb5738ab11c030520a68654ef32f4ff363723db10534cf8b5d5c0e7`
- Both model configs, including every Hydra `_target_` value

The service uses only the reviewed `large_ctc` commit. A branch name or newer revision is not
accepted automatically.

## Findings

No obvious malicious behavior or unexpected import-time network activity was found. Importing
the module appends its own directory to `sys.path` so Hydra can resolve local targets and probes
the optional FlashAttention import. The pinned configs instantiate only classes defined in the
reviewed module.

When FlashAttention is absent, the remote module stores the caught exception in the global
`IMPORT_FLASH_ERR`. Its traceback includes the Hydra construction stack and therefore retains the
complete model after a normal unload. The backend clears that finished traceback and global error
reference immediately after successful construction; otherwise roughly the full model weight
allocation remains live on the GPU and can prevent Ollama from loading.

The file contains capabilities that the service deliberately does not use:

- `download_short_audio()` and `download_long_audio()` execute fixed `wget` command strings via
  `os.system`. They are example helpers and are never called by model construction, `forward`, or
  the service backend.
- `transcribe_longform()` invokes Pyannote-based VAD. Its helper may use `snapshot_download` for a
  gated segmentation model when `HF_TOKEN` is present. The service never calls this path.
- Audio loading can invoke `ffmpeg` through `subprocess.run` with an argument list and no shell.
  The service bypasses that loader by supplying already-normalized waveform tensors directly.

The checkpoint weights are published as PyTorch `.bin` rather than safetensors. The runner pins
the repository commit and explicitly leaves Transformers' `weights_only=True` restriction on.

## Runtime Enforcement

`scripts/service_inference.py` applies all of the following before inference:

1. Requires the exact reviewed `large_ctc` commit.
2. Downloads/resolves `modeling_gigaam.py` and verifies its SHA-256 before remote code execution.
3. Refuses to load if either revision or source hash differs.
4. Uses local 20-second chunks, below the remote short-form method's 25-second threshold.
5. Calls only the model's reviewed tensor `forward` and CTC decoder; it never calls remote audio
   download, file loading, or long-form/VAD helpers.
6. Clears the optional FlashAttention import traceback that would otherwise retain the model and
   its CUDA tensors after unload.

Transformers 5.14.1 statically treats the Pyannote type imports under `TYPE_CHECKING` as a runtime
dependency. The loader supplies a temporary empty top-level `pyannote` module only while the
static dependency check runs, then removes it. Since the reviewed module's runtime never imports
Pyannote outside the unused VAD functions, this avoids installing a large unrelated dependency
without enabling that code path.

Any change to the model revision or remote source hash requires a fresh review and corresponding
constant update; it must not be accepted as a routine dependency bump.
