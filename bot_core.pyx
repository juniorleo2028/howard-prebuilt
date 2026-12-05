import os
import sys
import json
import time
import logging
import asyncio
import re
import subprocess
import traceback
import threading
import tempfile
import unicodedata
import shutil
import base64
import hashlib
import urllib.request
import urllib.error
from contextlib import asynccontextmanager
from datetime import datetime, timedelta

import torch
import numpy as np
import soundfile as sf
import librosa
import nest_asyncio
# =====================================================================
# Howard 0.6B synthesis backend — BAKED IN (v3, 2026-12-05).
# py was a separate module; it is now inlined here so the
# single bot_core.abi3.so is self-contained (Public one-step flow:
# token + Run, no extra file to place). Code below is byte-identical
# to py lines 38-522 (imports + the duplicate logger line
# omitted: bot_core already imports them / defines logger at line 63).
# =====================================================================
HOWARD_SAMPLE_RATE = 24000
TALKER_GGUF = "Howard-0.6B-Q8_0.gguf"
CODEC_GGUF = "Howard-12Hz-codec-Q8_0.gguf"
HF_REPO = "aungzaythant/Howard-0.6B"
QWENTTS_REPO = "https://github.com/ServeurpersoCom/qwentts.cpp.git"
QWENTTS_REV = "2edb35f87b709a070b2d5379f77e5c52a1daa585"

# Sampling proven in the Howard test (2026-12-05).
DEFAULT_SEED = 42
RETRY_SEED = 123
THIRD_SEED = 7
DEFAULT_TEMP = 0.65
DEFAULT_TOP_P = 0.90
DEFAULT_SUB_TEMP = 0.15

# Onset-transient removal: zero the first 150 ms of every generated chunk.
ONSET_TRIM_SEC = 0.15

# Completeness safeguard (measured on the Howard test data):
# normal Howard speech runs 0.048-0.070 s/char; the truncated para3 run
# was 0.031 s/char. Below 0.035 s/char the chunk is treated as an early
# EOS; above 0.12 s/char it is treated as too long / repeated (a 23 s
# span for 149 chars measured 0.157). Expected rate 0.055 s/char.
EXPECTED_SEC_PER_CHAR = 0.055
TOO_SHORT_SEC_PER_CHAR = 0.035
TOO_LONG_SEC_PER_CHAR = 0.12

# Reference voice-sample rules (owner's order, DM 752):
# users 10-30 s; 1-2 s beyond either bound is quietly accepted (8-32 s);
# admin has no limit.
REF_MIN_SECONDS = 10
REF_MAX_SECONDS = 30
REF_TOLERANCE_SECONDS = 2


# nonstreaming-icl.patch — transcript-conditioned (ICL) clone mode.
# Without it the --ref-text path is not honoured. Applied to
# qwentts.cpp at the pinned rev above.
_ICL_PATCH = r'''diff --git a/src/prompt-builder.h b/src/prompt-builder.h
index b5380fc..b4a3240 100644
--- a/src/prompt-builder.h
+++ b/src/prompt-builder.h
@@ -1,4 +1,5 @@
 #pragma once
+#include <cstdlib>
 // prompt-builder.h: assemble the talker prefix input embedding from
 // a tokenized text plus a language tag, mirroring the upstream
 // generate() function of Qwen3-TTS.
@@ -568,7 +569,9 @@ static bool prompt_builder_build(PipelineTTS *         pt,
     // the leftover text rows.
     const int text_lens_icl  = icl ? (N_ref_text + N_text + 1) : 0;
     const int codec_lens_icl = icl ? (1 + ref_codes_T) : 0;
-    const int icl_T          = icl ? (text_lens_icl > codec_lens_icl ? codec_lens_icl : codec_lens_icl) : 0;
+    const char * icl_mode = std::getenv("QWENTTS_ICL_NONSTREAMING");
+    const bool text_first = icl && icl_mode && std::strcmp(icl_mode, "1") == 0;
+    const int icl_T = codec_lens_icl + (text_first ? text_lens_icl : 0);
 
     // Allocate the full output buffer.
     // Standard layout    : N_instruct + 3 (role) + (n_pad_pre + 1) + N_text + 1 (eos) + 1 (final)
@@ -703,44 +706,61 @@ static bool prompt_builder_build(PipelineTTS *         pt,
         std::memcpy(text_stream.data() + (size_t) (text_lens_icl - 1) * (size_t) hidden, tts_eos_emb.data(),
                     (size_t) hidden * sizeof(float));
 
-        // Align the two streams to T_icl. text_lens > codec: truncate
-        // text and stash the leftover into trailing_text_hidden. text_lens
-        // <= codec: pad text with tts_pad up to codec, trailing reduces
-        // to tts_pad.
-        std::vector<float> aligned_text((size_t) T_icl * (size_t) hidden, 0.0f);
-        if (text_lens_icl >= T_icl) {
-            // truncate text to T_icl rows, leftover goes into trailing
-            std::memcpy(aligned_text.data(), text_stream.data(), (size_t) T_icl * (size_t) hidden * sizeof(float));
-            const int trailing_n = text_lens_icl - T_icl;
-            out->T_trailing      = trailing_n > 0 ? trailing_n : 1;
-            out->trailing_text_hidden.assign((size_t) out->T_trailing * (size_t) hidden, 0.0f);
-            if (trailing_n > 0) {
-                std::memcpy(out->trailing_text_hidden.data(), text_stream.data() + (size_t) T_icl * (size_t) hidden,
-                            (size_t) trailing_n * (size_t) hidden * sizeof(float));
-            } else {
-                std::memcpy(out->trailing_text_hidden.data(), tts_pad_emb.data(), (size_t) hidden * sizeof(float));
+        if (text_first) {
+            // Qwen3-TTS non_streaming_mode=True: all text with codec padding,
+            // followed by codec BOS and the reference frames with text padding.
+            for (int i = 0; i < text_lens_icl; ++i) {
+                float * dst = row_ptr(row++);
+                std::memcpy(dst, text_stream.data() + (size_t) i * hidden, hidden * sizeof(float));
+                vec_add(dst, codec_pad_emb.data(), hidden);
             }
-        } else {
-            // pad text with tts_pad up to T_icl, trailing = single tts_pad row
-            std::memcpy(aligned_text.data(), text_stream.data(),
-                        (size_t) text_lens_icl * (size_t) hidden * sizeof(float));
-            for (int i = text_lens_icl; i < T_icl; i++) {
-                std::memcpy(aligned_text.data() + (size_t) i * (size_t) hidden, tts_pad_emb.data(),
-                            (size_t) hidden * sizeof(float));
+            for (int i = 0; i < codec_lens_icl; ++i) {
+                float * dst = row_ptr(row++);
+                std::memcpy(dst, codec_stream.data() + (size_t) i * hidden, hidden * sizeof(float));
+                vec_add(dst, tts_pad_emb.data(), hidden);
             }
             out->T_trailing = 1;
-            out->trailing_text_hidden.assign((size_t) hidden, 0.0f);
-            std::memcpy(out->trailing_text_hidden.data(), tts_pad_emb.data(), (size_t) hidden * sizeof(float));
-        }
+            out->trailing_text_hidden = tts_pad_emb;
+        } else {
+            // Align the two streams to T_icl. text_lens > codec: truncate
+            // text and stash the leftover into trailing_text_hidden. text_lens
+            // <= codec: pad text with tts_pad up to codec, trailing reduces
+            // to tts_pad.
+            std::vector<float> aligned_text((size_t) T_icl * (size_t) hidden, 0.0f);
+            if (text_lens_icl >= T_icl) {
+                // truncate text to T_icl rows, leftover goes into trailing
+                std::memcpy(aligned_text.data(), text_stream.data(), (size_t) T_icl * (size_t) hidden * sizeof(float));
+                const int trailing_n = text_lens_icl - T_icl;
+                out->T_trailing      = trailing_n > 0 ? trailing_n : 1;
+                out->trailing_text_hidden.assign((size_t) out->T_trailing * (size_t) hidden, 0.0f);
+                if (trailing_n > 0) {
+                    std::memcpy(out->trailing_text_hidden.data(), text_stream.data() + (size_t) T_icl * (size_t) hidden,
+                                (size_t) trailing_n * (size_t) hidden * sizeof(float));
+                } else {
+                    std::memcpy(out->trailing_text_hidden.data(), tts_pad_emb.data(), (size_t) hidden * sizeof(float));
+                }
+            } else {
+                // pad text with tts_pad up to T_icl, trailing = single tts_pad row
+                std::memcpy(aligned_text.data(), text_stream.data(),
+                            (size_t) text_lens_icl * (size_t) hidden * sizeof(float));
+                for (int i = text_lens_icl; i < T_icl; i++) {
+                    std::memcpy(aligned_text.data() + (size_t) i * (size_t) hidden, tts_pad_emb.data(),
+                                (size_t) hidden * sizeof(float));
+                }
+                out->T_trailing = 1;
+                out->trailing_text_hidden.assign((size_t) hidden, 0.0f);
+                std::memcpy(out->trailing_text_hidden.data(), tts_pad_emb.data(), (size_t) hidden * sizeof(float));
+            }
 
-        // Sum aligned_text + codec_stream into the input embed at the
-        // current row offset.
-        for (int i = 0; i < T_icl; i++) {
-            float * r = row_ptr(row + i);
-            std::memcpy(r, aligned_text.data() + (size_t) i * (size_t) hidden, (size_t) hidden * sizeof(float));
-            vec_add(r, codec_stream.data() + (size_t) i * (size_t) hidden, hidden);
+            // Sum aligned_text + codec_stream into the input embed at the
+            // current row offset.
+            for (int i = 0; i < T_icl; i++) {
+                float * r = row_ptr(row + i);
+                std::memcpy(r, aligned_text.data() + (size_t) i * (size_t) hidden, (size_t) hidden * sizeof(float));
+                vec_add(r, codec_stream.data() + (size_t) i * (size_t) hidden, hidden);
+            }
+            row += T_icl;
         }
-        row += T_icl;
     }
 
     if (row != T_ctx) {
'''

_ENGINE = None


# =====================================================================
# Reference voice-sample duration gate (owner's order, DM 752)
# =====================================================================
def ref_duration_ok(duration_sec, is_admin):
    """Return (accepted, reject_message_or_None).

    Users: 10-30 s accepted; 1-2 s beyond either bound (8-9 s, 31-32 s)
    silently accepted — the caller must not mention the tolerance.
    Admin: no limit. Outside 8-32 s for a user: rejected with a short
    Burmese message stating the 10-30 s range.
    """
    if is_admin:
        return True, None
    if REF_MIN_SECONDS <= duration_sec <= REF_MAX_SECONDS:
        return True, None
    if (REF_MIN_SECONDS - REF_TOLERANCE_SECONDS <= duration_sec < REF_MIN_SECONDS
            or REF_MAX_SECONDS < duration_sec <= REF_MAX_SECONDS + REF_TOLERANCE_SECONDS):
        return True, None
    if duration_sec < REF_MIN_SECONDS:
        return False, (
            f"❌ နမူနာအသံဖိုင်က {duration_sec:.0f} စက္ကန့်ပဲ ရှိပါတယ် — "
            "၁၀ စက္ကန့်မှ ၃၀ စက္ကန့်အတွင်းရှိတဲ့ ဖိုင်ကိုသာ လက်ခံပါသည်။ "
            "ပိုရှည်တဲ့ ဖိုင်တစ်ခုနဲ့ ထပ်ကြိုးစားပါ။"
        )
    return False, (
        f"❌ နမူနာအသံဖိုင်က {duration_sec:.0f} စက္ကန့်ရှိနေပါတယ် — "
        "၁၀ စက္ကန့်မှ ၃၀ စက္ကန့်အတွင်းရှိတဲ့ ဖိုင်ကိုသာ လက်ခံပါသည်။ "
        "ပိုတိုတဲ့ ဖိုင်တစ်ခုနဲ့ ထပ်ကြိုးစားပါ။"
    )


# =====================================================================
# Colab setup: build qwentts.cpp (GPU if present, else CPU) + GGUFs
# =====================================================================
def _has_gpu():
    return shutil.which("nvidia-smi") is not None and subprocess.run(
        ["nvidia-smi", "-L"], stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL).returncode == 0


def _run(cmd, cwd=None, env=None, timeout=1800):
    logger.info("run: %s", " ".join(cmd))
    merged = dict(os.environ)
    if env:
        merged.update(env)
    subprocess.run(cmd, cwd=cwd, env=merged, check=True, timeout=timeout)


def _download_gguf(name, dest_dir):
    """Fetch one GGUF fresh from Hugging Face into the session dir.

    Matches the original VoxCPM behavior: the model downloads fresh
    inside Colab each session (/content/howard/gguf) and re-downloads
    on session change — Drive is never used for model files.
    """
    # NOTE (2026-12-05, verified live against the HF API): the GGUFs live
    # under the repo's gguf/ subfolder — the bare resolve URL
    # (.../resolve/main/<name>) 404s, and hf_hub_download needs the
    # gguf/ prefix too. Both paths below MUST use it, or a fresh
    # session fails at the download step (after the build).
    dest = os.path.join(dest_dir, name)
    if os.path.exists(dest) and os.path.getsize(dest) > 100_000_000:
        print(f"GGUF already present: {name}", flush=True)
        return dest
    # Visible in the cell like VoxCPM's download was: plain print lines
    # around the download (hf_hub_download itself also shows its tqdm
    # progress bar, exactly as VoxCPM's from_pretrained did).
    size_mb = {TALKER_GGUF: 993, CODEC_GGUF: 291}.get(name, 0)
    print(f"Downloading {name} ({size_mb} MB) from Hugging Face...",
          flush=True)
    try:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(repo_id=HF_REPO, filename="gguf/" + name,
                               local_dir=dest_dir)
        if path != dest:
            shutil.copyfile(path, dest)
        print(f"Downloaded {name}", flush=True)
    except Exception:
        import urllib.request
        url = f"https://huggingface.co/{HF_REPO}/resolve/main/gguf/{name}"
        print(f"Downloading {name} via plain GET: {url}", flush=True)
        urllib.request.urlretrieve(url, dest)
        print(f"Downloaded {name}", flush=True)
    return dest


# Prebuilt qwen-tts binaries (v4 2026-12-05, v5 GitHub 2026-12-05, v6
# auto-save 2026-12-05 — first Generate was 7+ min because it compiled
# the C++ engine every fresh session; ကိုကို asked for download-only like
# the original, token + Run only, no separate files). A prebuilt binary
# skips the clone + cmake + build entirely; GGUFs still download fresh
# from HF each session. NO Drive anywhere in this path (his DM 914/917
# ruling): the binaries live in the public GitHub repo below and download
# from raw.githubusercontent.
# - "cuda": built once on a Colab T4 from the patched source. GPU hosts
#   try it first; the URL is wired in — a 404 simply falls back to
#   compiling. After a fresh CUDA build, setup SAVES the binary to the
#   repo automatically (v6, see _upload_prebuilt_to_github) when a
#   GITHUB_TOKEN is available (Colab Secret, admin only, one-time) — no
#   separate save cell, no manual upload. Public users never need the
#   token: they only download.
# - "cpu": portable build (GGML_NATIVE=OFF, AVX2 baseline — a
#   -march=native binary SIGILLs on a different host, proven
#   2026-12-05), in the repo as qwen-tts-cpu. CPU-only hosts try it.
# A downloaded binary is smoke-tested (--help must run and print Usage);
# on any failure it is deleted and setup falls back to compiling from
# source, exactly as v3 did.
GITHUB_PREBUILT_REPO = "juniorleo2028/howard-prebuilt"
PREBUILT_URLS = {
    "cuda": "https://raw.githubusercontent.com/" + GITHUB_PREBUILT_REPO + "/main/qwen-tts-cuda",
    "cpu": "https://raw.githubusercontent.com/" + GITHUB_PREBUILT_REPO + "/main/qwen-tts-cpu",
}
PREBUILT_NAMES = {"cuda": "qwen-tts-cuda", "cpu": "qwen-tts-cpu"}


def _binary_ok(path):
    """Smoke test: the binary must run and print its usage banner.

    NOTE (2026-12-05): qwen-tts --help exits 1 — it prints usage, then
    errors on the missing --model. "Exit 0" is the WRONG check: it
    rejects every real binary (caught by test_prebuilt, 3 failures).
    Accept a clean exit (rc >= 0) WITH "Usage" in the output; reject
    signal deaths (rc < 0, e.g. SIGILL -4 on a -march=native binary)
    and exec failures (OSError on a non-binary file).
    """
    try:
        r = subprocess.run([path, "--help"], stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, timeout=30)
    except Exception:
        return False
    out = r.stdout or b""
    return r.returncode >= 0 and b"Usage" in out


def _try_prebuilt(kind, root):
    """Fetch a prebuilt qwen-tts binary; return its path or None.

    Order: a copy already in this session's root, then the public GitHub
    raw URL. NO Drive lookup (his ruling, DMs 914/917). Any binary that
    fails the smoke test is deleted so a stale/broken copy can never
    wedge a session.
    """
    name = PREBUILT_NAMES[kind]
    dest = os.path.join(root, name)
    if os.path.exists(dest):
        if _binary_ok(dest):
            print(f"Prebuilt qwen-tts already in session: {name}", flush=True)
            return dest
        os.remove(dest)
    url = PREBUILT_URLS.get(kind, "")
    if url:
        try:
            print(f"Downloading prebuilt qwen-tts ({kind}) from GitHub...",
                  flush=True)
            import urllib.request
            urllib.request.urlretrieve(url, dest)
            os.chmod(dest, 0o755)
            if _binary_ok(dest):
                print(f"Downloaded prebuilt qwen-tts ({kind})", flush=True)
                return dest
            os.remove(dest)
        except Exception as e:
            logger.info("prebuilt download failed (%s): %s", kind, e)
    return None


def _github_token():
    """The admin's GitHub token for the one-time binary upload, or None.

    Sources: GITHUB_TOKEN env var, else Colab Secrets (google.colab.
    userdata). Public users have no token — that is normal; they only
    download, never upload. Any failure here means "no upload", never
    an error.
    """
    tok = os.environ.get("GITHUB_TOKEN")
    if tok:
        return tok
    try:
        from google.colab import userdata
        return userdata.get("GITHUB_TOKEN") or None
    except Exception:
        return None


def _upload_prebuilt_to_github(kind, binary_path):
    """Save a freshly built binary to the public prebuilt repo.

    Best-effort, never raises: returns True on success, False on any
    failure (no token, network error, API error). Called only after a
    fresh CUDA build (v6) — the CPU binary is already in the repo and
    CPU hosts never upload. The file is ~440 KB, sent base64 via the
    GitHub Contents API (classic PAT with public_repo scope, or a
    fine-grained token with Contents read+write on this repo).
    """
    tok = _github_token()
    if not tok:
        logger.info("no GITHUB_TOKEN — skipping prebuilt upload (%s)", kind)
        return False
    try:
        import base64
        import json as _json
        import urllib.request
        name = PREBUILT_NAMES[kind]
        with open(binary_path, "rb") as f:
            content = base64.b64encode(f.read()).decode("ascii")
        body = _json.dumps({
            "message": f"Add prebuilt qwen-tts ({kind})",
            "content": content,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"https://api.github.com/repos/{GITHUB_PREBUILT_REPO}/contents/{name}",
            data=body, method="PUT",
            headers={"Authorization": f"Bearer {tok}",
                     "Accept": "application/vnd.github+json",
                     "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            r.read()
        print(f"Saved prebuilt qwen-tts ({kind}) to GitHub — future "
              "sessions download it, no more compiling.", flush=True)
        return True
    except Exception as e:
        logger.info("prebuilt upload failed (%s): %s", kind, e)
        return False


def setup_howard(root="/content/howard"):
    """Locate the qwen-tts binary and the two GGUFs (build once if needed).

    Returns (binary_path, talker_path, codec_path). Safe to call twice;
    a finished build is reused. Fast path (v4/v5/v6): a prebuilt binary
    (GitHub raw URL) is smoke-tested and used as-is — no clone,
    no compile. Slow path (v3): clone qwentts.cpp, apply the ICL patch,
    cmake -DGGML_CUDA=ON when nvidia-smi finds a GPU, else a plain CPU
    build. A CUDA-enabled build still runs on CPU-only runtimes (ggml
    falls back to the CPU backend), so one build covers both.
    """
    os.makedirs(root, exist_ok=True)
    src = os.path.join(root, "qwentts.cpp")
    binary = os.path.join(src, "build", "qwen-tts")
    gguf_dir = os.path.join(root, "gguf")
    os.makedirs(gguf_dir, exist_ok=True)
    talker = os.path.join(gguf_dir, TALKER_GGUF)
    codec = os.path.join(gguf_dir, CODEC_GGUF)

    if not (os.path.exists(binary) and os.path.exists(talker) and os.path.exists(codec)):
        kind = "cuda" if _has_gpu() else "cpu"
        prebuilt = _try_prebuilt(kind, root)
        if prebuilt is not None:
            print(f"Using prebuilt qwen-tts ({kind}) — no compile needed.",
                  flush=True)
            binary = prebuilt
        else:
            print("No prebuilt qwen-tts found — building from source "
                  "(one time, takes a few minutes)...", flush=True)
            if not os.path.isdir(os.path.join(src, ".git")):
                print("Cloning qwentts.cpp...", flush=True)
                _run(["git", "clone", QWENTTS_REPO, src])
            _run(["git", "-C", src, "checkout", QWENTTS_REV])
            _run(["git", "-C", src, "submodule", "update", "--init", "--recursive"])
            patch_path = os.path.join(root, "nonstreaming-icl.patch")
            with open(patch_path, "w", encoding="utf-8") as f:
                f.write(_ICL_PATCH)
            applied = subprocess.run(
                ["git", "-C", src, "apply", "--check", patch_path],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
            if applied == 0:
                _run(["git", "-C", src, "apply", patch_path])
            else:
                logger.info("ICL patch already applied (or check skipped)")
            build_dir = os.path.join(src, "build")
            os.makedirs(build_dir, exist_ok=True)
            use_gpu = _has_gpu()
            print(f"Building qwentts.cpp (GPU={use_gpu}) — this is the slow "
                  "part, a few minutes...", flush=True)
            cmake_cmd = ["cmake", ".."]
            if use_gpu:
                cmake_cmd.append("-DGGML_CUDA=ON")
            _run(cmake_cmd, cwd=build_dir)
            _run(["cmake", "--build", ".", "-j", str(os.cpu_count() or 4)],
                 cwd=build_dir)
            if not os.path.exists(binary):
                raise RuntimeError(f"qwen-tts binary not built at {binary}")
            print("Build done.", flush=True)
            # v6 (DM 926: token + Run only, no separate save file): after
            # a fresh CUDA build, save the binary to the public repo
            # automatically when the admin token is present. Best-effort
            # — a failed upload never blocks this Generate; the next
            # session simply builds again. CPU hosts never upload.
            if kind == "cuda" and _binary_ok(binary):
                _upload_prebuilt_to_github(kind, binary)
        _download_gguf(TALKER_GGUF, gguf_dir)
        _download_gguf(CODEC_GGUF, gguf_dir)
    return binary, talker, codec


# =====================================================================
# Engine: drop-in replacement for the VoxCPM model object
# =====================================================================
class _TtsModel:
    sample_rate = HOWARD_SAMPLE_RATE


def _read_wav_float32(path):
    import wave
    with wave.open(path, "rb") as w:
        n = w.getnframes()
        sr = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        raw = w.readframes(n)
    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise RuntimeError(f"unsupported sample width {sw} in {path}")
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    if sr != HOWARD_SAMPLE_RATE:
        raise RuntimeError(f"qwen-tts returned {sr} Hz, expected {HOWARD_SAMPLE_RATE}")
    return data


class HowardEngine:
    """generate() mirrors the old VoxCPM call sites in bot_core."""

    def __init__(self, binary, talker, codec, work_dir=None):
        self.binary = binary
        self.talker = talker
        self.codec = codec
        self.work_dir = work_dir or tempfile.mkdtemp(prefix="howard_")
        os.makedirs(self.work_dir, exist_ok=True)
        self.tts_model = _TtsModel()
        self._ref_wav_cache = {}  # (path, mtime, size) -> 24k mono wav path
        self._ref_text_cache = {}  # sha1(text) -> txt path

    def _normalize_ref_wav(self, src_path):
        key = (os.path.abspath(src_path), os.path.getmtime(src_path),
               os.path.getsize(src_path))
        cached = self._ref_wav_cache.get(key)
        if cached and os.path.exists(cached):
            return cached
        out = os.path.join(
            self.work_dir,
            "ref_" + hashlib.sha1(os.path.abspath(src_path).encode()).hexdigest()[:12] + ".wav")
        # Howard's clone mode expects a 24 kHz mono reference.
        proc = subprocess.run(
            ["ffmpeg", "-y", "-i", src_path, "-ar", "24000", "-ac", "1", out],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if proc.returncode != 0 or not os.path.exists(out):
            import soundfile as sf
            import librosa
            y, sr = librosa.load(src_path, sr=HOWARD_SAMPLE_RATE, mono=True)
            sf.write(out, y, HOWARD_SAMPLE_RATE)
        self._ref_wav_cache[key] = out
        return out

    def _ref_text_file(self, ref_text):
        key = hashlib.sha1(ref_text.encode("utf-8")).hexdigest()
        cached = self._ref_text_cache.get(key)
        if cached and os.path.exists(cached):
            return cached
        path = os.path.join(self.work_dir, "reftext_" + key[:12] + ".txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(ref_text)
        self._ref_text_cache[key] = path
        return path

    def generate(self, text, prompt_wav_path=None, prompt_text=None,
                 reference_wav_path=None, seed=DEFAULT_SEED, **kwargs):
        """Synthesise one chunk. VoxCPM-only kwargs (cfg_value,
        inference_timesteps, normalize, denoise) are accepted and ignored.

        prompt_text = the user-typed exact transcript of the reference
        voice (required for Howard's ICL clone mode). Returns a float32
        numpy array at 24 kHz with the first 150 ms (onset click) zeroed.
        """
        if not reference_wav_path:
            raise RuntimeError("Howard generate() needs reference_wav_path")
        if not prompt_text or not str(prompt_text).strip():
            raise RuntimeError(
                "Howard generate() needs prompt_text — the exact transcript "
                "of the reference voice, typed by the user")
        ref_wav = self._normalize_ref_wav(reference_wav_path)
        ref_txt = self._ref_text_file(str(prompt_text).strip())
        wav = self._run_once(text, ref_wav, ref_txt, seed)
        # Quality guard (measured 2026-12-05: 3/5 story chunks came back
        # with ~9 s of leading silence and 1/5 came back effectively
        # silent, peak 0.003 vs 0.43-0.63 normal; the seed-123 retry of
        # the silent chunk came back 23 s of speech for 149 chars —
        # too long / repeated). The bot's librosa trim removes leading
        # silence, but a silent chunk would survive trim (its near-silence
        # sits above -20 dB of its own tiny peak) and get amplified to
        # noise. So: if the first attempt is not usable, retry once with
        # a different seed (123, or 7 when the caller already used 123)
        # and keep the attempt whose speech span is closest to expected;
        # raise if every attempt is silent.
        if not _chunk_usable(wav, text):
            retry_seed = RETRY_SEED if seed != RETRY_SEED else THIRD_SEED
            logger.warning("Howard chunk unusable (silent/too short/too "
                           "long), retrying with seed %s", retry_seed)
            wav2 = self._run_once(text, ref_wav, ref_txt, retry_seed)
            if _span_closeness(wav2, text) < _span_closeness(wav, text):
                wav = wav2
            if _peak(wav) < 0.01:
                raise RuntimeError(
                    "Howard generated near-silence twice for this chunk; "
                    "try a shorter text or a different reference voice")
        return wav

    def _run_once(self, text, ref_wav, ref_txt, seed):
        """One CLI run; returns float32 wav with the onset transient cut."""
        out_path = os.path.join(
            self.work_dir,
            "chunk_" + hashlib.sha1(
                (text + "|" + str(seed)).encode("utf-8")).hexdigest()[:12] + ".wav")
        env = dict(os.environ)
        env["QWENTTS_ICL_NONSTREAMING"] = "1"
        cmd = [
            self.binary,
            "--model", self.talker,
            "--codec", self.codec,
            "--lang", "auto",
            "--ref-wav", ref_wav,
            "--ref-text", ref_txt,
            "--seed", str(int(seed)),
            "--temp", str(DEFAULT_TEMP),
            "--top-p", str(DEFAULT_TOP_P),
            "--sub-temp", str(DEFAULT_SUB_TEMP),
            "-o", out_path,
        ]
        logger.info("Howard chunk: %d chars, seed %s", len(text), seed)
        proc = subprocess.run(cmd, input=text.encode("utf-8"), env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              timeout=1800)
        if proc.returncode != 0 or not os.path.exists(out_path):
            err = proc.stderr.decode("utf-8", "replace")[-2000:]
            raise RuntimeError(f"qwen-tts failed (rc={proc.returncode}): {err}")
        wav = _read_wav_float32(out_path)
        cut = int(ONSET_TRIM_SEC * HOWARD_SAMPLE_RATE)
        if len(wav) > cut:
            wav[:cut] = 0.0
        return wav


def _peak(wav):
    return float(np.max(np.abs(wav))) if len(wav) else 0.0


def _speech_span_sec(wav):
    """Length of the audible span, same -20 dB rule as the bot's librosa
    trim: first/last sample within 20 dB of the peak."""
    if len(wav) == 0:
        return 0.0
    peak = _peak(wav)
    if peak <= 0:
        return 0.0
    above = np.where(np.abs(wav) > peak * 0.1)[0]
    if len(above) == 0:
        return 0.0
    return float(above[-1] - above[0] + 1) / HOWARD_SAMPLE_RATE


def _chunk_usable(wav, text):
    """A chunk is usable when it is not silent (peak >= 0.01; normal
    chunks peak 0.43-0.63, the silent failure peaked 0.003) and its
    speech span is in the normal band 0.035-0.12 s/char (measured normal
    0.048-0.070; the truncated para3 was 0.031; a 23 s span for 149
    chars was 0.157 — a too-long/repeated chunk)."""
    if _peak(wav) < 0.01:
        return False
    span = _speech_span_sec(wav)
    return (len(text) * TOO_SHORT_SEC_PER_CHAR <= span
            <= len(text) * TOO_LONG_SEC_PER_CHAR)


def _span_closeness(wav, text):
    """Distance of the speech span from the expected span (0.055 s/char).
    Used to pick the better of two attempts. Silent attempts score worst."""
    if _peak(wav) < 0.01:
        return float("inf")
    return abs(_speech_span_sec(wav) - len(text) * EXPECTED_SEC_PER_CHAR)


def get_engine(root="/content/howard"):
    """Lazy singleton: build/download on first call, reuse afterwards."""
    global _ENGINE
    if _ENGINE is None:
        binary, talker, codec = setup_howard(root)
        _ENGINE = HowardEngine(binary, talker, codec)
        logger.info("✨ Howard 0.6B engine ready (qwen-tts: %s)", binary)
    return _ENGINE

# The VoxCPM2 AudioVAE's "snake" activation is torch.compile'd inside the
# library itself (independent of the optimize= flag passed to
# from_pretrained), so it JIT-compiles a fused CUDA kernel via nvrtc the
# first time it runs. On environments where the installed nvrtc-builtins
# library doesn't match torch's expected CUDA version (e.g. Colab drifting
# to a CUDA 13 build without the matching libnvrtc-builtins.so.13.0), that
# compile step throws and crashes the whole generation. suppress_errors
# makes Dynamo fall back to plain eager execution for that function instead
# of raising — same numerical result, just without the fused-kernel speedup
# — so a chunk that used to hard-fail with "nvrtc: error: failed to open
# libnvrtc-builtins.so..." now completes normally.
try:
    import torch._dynamo
    torch._dynamo.config.suppress_errors = True
except Exception:
    pass

from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup, ReplyKeyboardRemove
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    MessageHandler,
    CallbackQueryHandler,
    ContextTypes,
    filters,
    ConversationHandler,
)
from telegram.request import HTTPXRequest
from telegram.error import NetworkError, RetryAfter, TimedOut

nest_asyncio.apply()

logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
logger = logging.getLogger(__name__)
# basicConfig is a no-op if another module already configured logging,
# which silently drops our INFO lines (that is why the Howard setup
# showed nothing in the cell while VoxCPM's tqdm download did). Force
# our own stdout handler so INFO always reaches the notebook cell.
if not logger.handlers:
    _h = logging.StreamHandler(sys.stdout)
    _h.setFormatter(logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    logger.addHandler(_h)
    logger.setLevel(logging.INFO)

# =====================================================================
# CONFIG — edit these before compiling. All of this ends up inside the
# .so, hidden from the notebook the customer sees.
# =====================================================================
ADMIN_CHAT_ID = 1653773876

# NOTE: no bot token here anymore. Each user supplies their own token at
# runtime (see run()), so one compiled .so can run many different bots —
# User A's token drives User A's bot, User B's token drives User B's bot.
# The token's own bot_id segment (before the ":") is what gets checked
# against the HF access dataset below.
TOKEN = None  # populated inside run()

def _runtime_secret(name):
    """A secret supplied at runtime: env var first, then a Colab Secret
    of the same name. Never hardcoded — this file ships in a public repo."""
    v = os.environ.get(name)
    if v:
        return v.strip()
    try:
        from google.colab import userdata
        v = userdata.get(name)
        if v:
            return str(v).strip()
    except Exception:
        pass
    return ""


HF_TOKEN = _runtime_secret("HF_TOKEN")  # <-- write token for HF_DATASET_REPO; set it in Colab Secrets (Notebook access ON) or as an env var          # <-- fill in
HF_DATASET_REPO = "thantzinmin/voiceclone-access"           # <-- private dataset repo id
HF_DATASET_FILE = "access.json"
_ACCESS_CACHE_TTL = 300  # seconds; how often to re-pull the dataset

GITHUB_REPO_URL = "https://github.com/hanmyoaung848495-designer/voice-clone"
REPO_DIR = "/content/voice-clone"

LOCAL_MODEL_DIR = "/content/VoiceClone_Models_local"

_RUNTIME_PIP_PACKAGES = (
    "python-telegram-bot librosa soundfile torch torchaudio transformers "
    "einops inflect addict wetext modelscope datasets huggingface-hub "
    "pydantic tqdm simplejson sortedcontainers nest_asyncio pypdf pyrubberband"
)

# Conversation states
(
    WAITING_FOR_REF_VOICE,
    WAITING_FOR_REF_TEXT,
    WAITING_FOR_TEXT_OR_FILE,
    WAITING_FOR_PRONUNCIATION,
    WAITING_FOR_SETTINGS,
) = range(5)

# Built-in pronunciation overrides — edit this dict directly in code to fix
# words the model mispronounces by default (e.g. "အံ့ဩ" -> "အံ့အော"). Applied
# to every generation before per-user aliases. If a user sets their own
# alias for the same word (via the bot's pronunciation-editor), the user's
# version wins — see generate_voice(), which merges this dict with
# context.user_data['aliases'] and lets the latter override on conflict.
DEFAULT_PRONUNCIATION_DICT = {
    "ဦးထုပ်": "အုပ်ထုပ်",
     "ဥဩ": "အုတ်အော",
     "ဥသြ": "အုတ်အော",
     "ဩ": "အော",
     "သြ": "အော",
     "တန်ဆောင်မုန်း": "တဇောင်မုန်း",
     "နတ်တော်": "နဒေါ်",
     "သီတင်းကျွတ်": "သတင်းကျွတ်",
     "တန်ခူး": "ဒဂူး",
     "ပန်းရန်": "ပရန်",
     "ပန်းပု": "ဗဘု",
     "ပန်းချီ": "ဗဂျီ",
     "ပန်းထိမ်": "ဗဒိမ်",
     "ပန်းပဲ": "ဗဘဲ",
     "စားဖိုမှူး": "စဖိုမှူး",
}

MODEL = None
PROCESSING_LOCK = asyncio.Lock()
_JOB_COUNTER = {"n": 0}
_JOB_QUEUE = []  # list of (job_id, user_id) — registered when a generate request starts, removed when it finishes (success or error)
_JOBS = {}  # job_id -> immutable input snapshot and cancellation signals
_ACCESS_CACHE = {"data": None, "ts": 0.0}
LOCAL_API_BASE = None  # set by run(); None means the standard 50MB cloud Bot API limit applies
RUBBERBAND_OK = False  # set by _install_requirements(); False means pyrubberband is unusable and pitch/speed falls back to librosa
_LAST_PITCH_PATH = None  # "rubberband" / "librosa" / None — which engine the most recent pitch/speed adjustment actually used
_DRIVE_SERVICE = {"svc": None}  # lazily built Drive API client (operator's own Google account) — see _get_drive_service()
_DRIVE_CREDS = {"creds": None}  # credentials the Drive client was built from — see _save_drive_credentials()


# =====================================================================
# Hidden environment setup: repo clone, dependency install, Drive cache
# =====================================================================
def _setup_model_cache():
    # The model cache does not use Drive (Ethan, 2026-11-15) — it lives
    # in local Colab storage and re-downloads each session. Drive itself
    # is set up separately (see _init_drive) and is used only by the
    # delivery fallback, never for the model cache.
    try:
        model_dir = LOCAL_MODEL_DIR
        os.makedirs(model_dir, exist_ok=True)
        os.environ["HF_HOME"] = model_dir
        os.environ["HF_HUB_CACHE"] = os.path.join(model_dir, "hub")
        logger.info(f"Model cache directed to {model_dir}")
    except Exception as e:
        logger.error(f"Model cache setup error: {e}")


# =====================================================================
# Drive setup — used ONLY by the delivery fallback (uploading a
# finished file to the operator's own Google Drive when Telegram
# cannot take it). Ported from Ethan's older bot_core (2026-11-18):
# mount + API pre-auth once at startup, lazy service builder, native
# upload. On top of the original: "ask once" credential persistence —
# after a successful interactive auth, the credentials are saved to
# the operator's Drive so later sessions can build the Drive client
# silently instead of prompting again on every run.
# OPT-IN (Option A, 2026-11-19): none of this machinery runs unless
# the fallback config explicitly enables the Drive stage — the
# default bot never mounts Drive and never prompts for a Google
# permission (see _init_drive).
# =====================================================================
DRIVE_CREDS_DRIVE_PATH = "/content/drive/MyDrive/VoxClone/vox_credentials.json"
_DRIVE_SCOPES = ["https://www.googleapis.com/auth/drive"]


def _save_drive_credentials(creds):
    """Persists Drive credentials (incl. the refresh token) to the
    operator's own Drive so the next session can reuse them silently.
    Only runs when Drive is mounted and the credentials actually carry
    a refresh token; any failure is logged and ignored — persistence
    is a convenience, never a startup requirement.
    """
    try:
        refresh_token = getattr(creds, "refresh_token", None)
        if not refresh_token:
            return
        if not os.path.ismount("/content/drive"):
            return
        data = {
            "token": getattr(creds, "token", None),
            "refresh_token": refresh_token,
            "token_uri": getattr(creds, "token_uri", None),
            "client_id": getattr(creds, "client_id", None),
            "client_secret": getattr(creds, "client_secret", None),
            "scopes": list(getattr(creds, "scopes", None) or _DRIVE_SCOPES),
        }
        os.makedirs(os.path.dirname(DRIVE_CREDS_DRIVE_PATH), exist_ok=True)
        with open(DRIVE_CREDS_DRIVE_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f)
        logger.info("Drive credentials saved — later sessions can reuse them without prompting.")
    except Exception as e:
        logger.warning(f"Saving Drive credentials failed (non-fatal): {e}")


def _load_saved_drive_credentials(cfg):
    """Builds the Drive service from previously saved credentials,
    without any interactive prompt. Candidate files, in order: the
    path from the fallback config / VOXCLONE_DRIVE_CREDENTIALS env,
    then the standard location on the operator's Drive (reachable
    only when Drive is already mounted). Returns the service, or
    None when no candidate loads — the caller then falls back to
    the interactive mount/auth path. Never raises.
    """
    if _DRIVE_SERVICE["svc"] is not None:
        return _DRIVE_SERVICE["svc"]
    candidates = []
    configured = (cfg or {}).get("drive_credentials_file") or os.environ.get("VOXCLONE_DRIVE_CREDENTIALS")
    if configured:
        candidates.append(configured)
    candidates.append(DRIVE_CREDS_DRIVE_PATH)
    for path in candidates:
        try:
            if not path or not os.path.exists(path):
                continue
            from google.oauth2.credentials import Credentials
            from google.auth.transport.requests import Request
            creds = Credentials.from_authorized_user_file(path, scopes=_DRIVE_SCOPES)
            if not creds.valid:
                if creds.expired and creds.refresh_token:
                    creds.refresh(Request())
                else:
                    logger.warning(f"Saved Drive credentials at {path} are not usable — skipping.")
                    continue
            from googleapiclient.discovery import build
            svc = build('drive', 'v3', credentials=creds)
            _DRIVE_SERVICE["svc"] = svc
            _DRIVE_CREDS["creds"] = creds
            logger.info(f"Drive API client built from saved credentials ({path}) — no prompt needed.")
            return svc
        except Exception as e:
            logger.warning(f"Saved Drive credentials at {path} could not be loaded ({e}) — trying the next option.")
    return None


def _build_drive_service():
    """Builds the Drive API client from the ambient Google auth (i.e.
    after auth.authenticate_user()), capturing the credentials for
    ask-once persistence. Raises on failure — callers treat Drive as
    optional and catch."""
    import google.auth
    from googleapiclient.discovery import build
    creds = None
    try:
        creds, _project = google.auth.default()
    except Exception:
        creds = None
    if creds is not None:
        svc = build('drive', 'v3', credentials=creds)
        _DRIVE_CREDS["creds"] = creds
        _save_drive_credentials(creds)
    else:
        svc = build('drive', 'v3')
    _DRIVE_SERVICE["svc"] = svc
    return svc


def _try_drive_api_auth():
    # Authorize the Drive API scope now (used later for the >50MB
    # fallback upload) so the permission prompt happens once, right
    # at startup, instead of surprising the operator mid-generation.
    # Saved credentials from an earlier run are tried first — when
    # they load, no prompt happens at all. Optional throughout: the
    # bot works without Drive, just without that one fallback route.
    try:
        if _load_saved_drive_credentials(_load_fallback_config()) is not None:
            return
        from google.colab import auth
        auth.authenticate_user()
        _build_drive_service()
    except Exception as auth_err:
        logger.warning(f"Drive API pre-auth skipped: {auth_err}")


def _mount_drive():
    try:
        from google.colab import drive
    except ImportError:
        logger.warning("Not running in Colab — skipping Drive mount.")
        return

    if os.path.ismount("/content/drive"):
        _try_drive_api_auth()
        return

    # drive.mount() can hang indefinitely if the operator never clicks
    # "Allow" on the permission popup — running it with a timeout means
    # the bot still starts up and works (just without Drive-dependent
    # features) instead of getting stuck forever waiting for a click
    # that may not come.
    import concurrent.futures
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            ex.submit(drive.mount, "/content/drive").result(timeout=90)
    except concurrent.futures.TimeoutError:
        logger.warning(
            "Drive permission not granted within 90s — continuing without "
            "Drive. The >50MB Drive-link fallback will be unavailable, "
            "but the bot itself will still run normally."
        )
        return
    except Exception as e:
        logger.warning(f"Drive mount failed — continuing without Drive: {e}")
        return

    _try_drive_api_auth()


def _get_drive_service():
    """Lazily builds a Drive API client using the same Google account
    the operator already authenticated with for drive.mount(). Normally
    this was already done at startup (see _try_drive_api_auth) — this
    is just a safety-net retry for the case that pre-auth was skipped
    or timed out. Saved credentials are tried first, so a service that
    can be built silently never triggers a prompt mid-generation; the
    interactive retry is bounded by a timeout so a stuck permission
    prompt here can't hang the bot the way an un-timeboxed
    drive.mount() could."""
    if _DRIVE_SERVICE["svc"] is None:
        if _load_saved_drive_credentials(_load_fallback_config()) is not None:
            return _DRIVE_SERVICE["svc"]
        import concurrent.futures
        from google.colab import auth
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            ex.submit(auth.authenticate_user).result(timeout=60)
        _build_drive_service()
    return _DRIVE_SERVICE["svc"]


def _init_drive():
    """One-time Drive wiring at startup — OPT-IN only (Option A,
    2026-11-19). The Drive delivery-fallback stage is disabled by
    default (fallback config key `fallback_use_drive`, env
    VOXCLONE_FALLBACK_USE_DRIVE), and with it off this returns
    immediately: no Drive mount, no auth prompt, no saved-credential
    reads — a plain "paste token, Run All" notebook never touches
    Google Drive at all. When an operator explicitly enables the
    stage: a configured credentials file that loads cleanly makes
    Drive ready with no mount and no prompt; otherwise the classic
    mount + pre-auth path runs (one prompt, at startup only).
    Never raises — Drive is an optional fallback route."""
    try:
        cfg = _load_fallback_config()
        if not _cfg_flag(cfg, "fallback_use_drive", False):
            logger.info("Drive fallback stage disabled (default) — skipping Drive setup entirely.")
            return
        configured = cfg.get("drive_credentials_file") or os.environ.get("VOXCLONE_DRIVE_CREDENTIALS")
        if configured and _load_saved_drive_credentials(cfg) is not None:
            return
        _mount_drive()
    except Exception as e:
        logger.warning(f"Drive setup failed — continuing without Drive: {e}")


def _ensure_repo():
    marker = os.path.join(REPO_DIR, "src", "voxcpm", "core.py")
    if not os.path.exists(marker):
        logger.info("Fetching engine dependency...")
        subprocess.run(
            ["git", "clone", "-q", GITHUB_REPO_URL, REPO_DIR],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    return REPO_DIR


def _install_requirements():
    global RUBBERBAND_OK
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q"] + _RUNTIME_PIP_PACKAGES.split(),
        check=False,
    )
    subprocess.run(["apt-get", "install", "-y", "-qq", "ffmpeg"], check=False)
    # pyrubberband (pip package above) is just a Python wrapper — it shells
    # out to the "rubberband" CLI binary, which was never being installed.
    # Every pitch/speed adjustment was therefore silently throwing inside
    # _adjust_pitch_speed() and falling back to the librosa phase-vocoder
    # path, which is the "watery/robotic" quality loss away from 1.0x speed.
    # Installing the apt package makes pyrubberband actually usable.
    subprocess.run(["apt-get", "install", "-y", "-qq", "rubberband-cli"], check=False)
    if shutil.which("rubberband") is None:
        # A first apt attempt in a fresh runtime can land before the
        # package lists are fully usable — retry once before condemning
        # every pitch/speed change this session to the librosa path.
        logger.warning("rubberband-cli not found after first attempt — retrying install once.")
        subprocess.run(["apt-get", "install", "-y", "-qq", "rubberband-cli"], check=False)
    RUBBERBAND_OK = shutil.which("rubberband") is not None
    if not RUBBERBAND_OK:
        logger.warning(
            "rubberband-cli did not install correctly — pitch/speed changes "
            "will keep falling back to the lower-quality librosa path."
        )
    else:
        logger.info("rubberband-cli available — pyrubberband will be used for pitch/speed.")


def _fix_path():
    search_roots = [f"{REPO_DIR}/src", "/home/ubuntu/voice-clone/src", os.getcwd()]
    for path in search_roots:
        if os.path.exists(os.path.join(path, "voxcpm", "core.py")):
            if path not in sys.path:
                sys.path.insert(0, path)
            return True
    return False


def setup_environment():
    """Everything the plain-text runner notebook is NOT allowed to see."""
    _init_drive()
    _setup_model_cache()
    _install_requirements()
    _ensure_repo()
    _fix_path()


# =====================================================================
# Access control (Hugging Face private dataset, dual-verification)
# =====================================================================
def _load_access_dataset(force: bool = False):
    now = time.time()
    if not force and _ACCESS_CACHE["data"] is not None and (now - _ACCESS_CACHE["ts"]) < _ACCESS_CACHE_TTL:
        return _ACCESS_CACHE["data"]
    try:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(
            repo_id=HF_DATASET_REPO,
            filename=HF_DATASET_FILE,
            repo_type="dataset",
            token=HF_TOKEN,
            force_download=force,
        )
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        _ACCESS_CACHE["data"] = data
        _ACCESS_CACHE["ts"] = now
        return data
    except Exception as e:
        logger.error(f"HF access dataset fetch error: {e}")
        # fall back to last known-good copy if the pull fails
        return _ACCESS_CACHE["data"] or []


def _save_access_dataset(records: list) -> bool:
    """Pushes the updated records list back to the HF private dataset.
    HF_TOKEN must have WRITE access to HF_DATASET_REPO for this to work.

    NOTE: this is last-write-wins. If two admin commands (or two bot
    instances sharing the same dataset) write at nearly the same moment,
    one write can be overwritten by the other. Fine for occasional admin
    edits; not meant for high-concurrency use.
    """
    try:
        import io
        from huggingface_hub import HfApi
        api = HfApi(token=HF_TOKEN)
        buf = io.BytesIO(json.dumps(records, ensure_ascii=False, indent=2).encode("utf-8"))
        api.upload_file(
            path_or_fileobj=buf,
            path_in_repo=HF_DATASET_FILE,
            repo_id=HF_DATASET_REPO,
            repo_type="dataset",
            token=HF_TOKEN,
        )
        _ACCESS_CACHE["data"] = records
        _ACCESS_CACHE["ts"] = time.time()
        return True
    except Exception as e:
        logger.error(f"HF access dataset save error: {e}")
        return False


def _get_bot_id():
    try:
        return int(TOKEN.split(":")[0])
    except Exception:
        return None


def _is_admin(user_id: int) -> bool:
    return user_id == ADMIN_CHAT_ID


async def _require_admin(update: Update) -> bool:
    if not _is_admin(update.effective_user.id):
        await update.message.reply_text("⛔ Admin command သာအသုံးပြုနိုင်ပါသည်။")
        return False
    return True


def _resolve_token(bot_token):
    """Get the Telegram bot token from an explicit arg, an env var, or
    interactive input — in that priority order. This is what lets the
    same compiled module run a different bot per user."""
    token = bot_token or os.environ.get("VOICECLONE_BOT_TOKEN")
    if not token:
        try:
            token = input("🔑 Telegram Bot Token ကို ထည့်ပါ: ").strip()
        except (EOFError, OSError):
            token = None
    if not token or ":" not in token:
        raise ValueError("Valid Telegram bot token ထည့်ရန် လိုအပ်ပါသည် (format: 123456:ABC-...).")
    return token


def check_access(user_id: int, bot_id: int):
    """Returns (allowed: bool, deny_message: str|None, expiry: datetime|None).

    expiry is returned even for admins as None (unlimited), and for allowed
    users so callers (e.g. /start) can show it to them.
    """
    if user_id == ADMIN_CHAT_ID:
        return True, None, None

    records = _load_access_dataset()
    match = next(
        (r for r in records if r.get("user_id") == user_id and r.get("bot_id") == bot_id),
        None,
    )

    if match is None:
        return False, (
            "VoiceClone ကိုအသုံးပြုခွင့်မရှိပါ။\n"
            "@kcteamofficialbot\n"
            "@smartcreatortools ကိုဆက်သွယ်ဝယ်ယူပါ"
        ), None

    try:
        expiry = datetime.fromisoformat(match["expiry_date"])
    except Exception:
        logger.error(f"Bad expiry_date for user {user_id}: {match.get('expiry_date')}")
        return False, "❌ Access record error. Please contact admin.", None

    if datetime.now() > expiry:
        return False, (
            "သက်တမ်းကုန်ဆုံးပါပြီ။ @kcteamofficialbot\n"
            "@smartcreatortools ကိုဆက်သွယ်ပြီးသက်တမ်းတိုးပါ"
        ), expiry

    return True, None, expiry


# =====================================================================
# Admin-only commands (manage the HF access dataset for THIS bot_id)
# =====================================================================
async def cmd_adduser(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await _require_admin(update):
        return
    args = context.args
    if len(args) < 4:
        await update.message.reply_text("Usage: /adduser <user_id> <bot_id> <days> <name>")
        return
    try:
        uid, bid, days = int(args[0]), int(args[1]), int(args[2])
    except ValueError:
        await update.message.reply_text("❌ user_id, bot_id, days အားလုံး ဂဏန်းဖြစ်ရပါမည်။")
        return
    name = " ".join(args[3:]).strip()

    records = _load_access_dataset(force=True)
    if any(r.get("user_id") == uid and r.get("bot_id") == bid for r in records):
        await update.message.reply_text("⚠️ ရှိပြီးသား user ဖြစ်ပါသည်။ /edituser သုံးပါ။")
        return

    expiry = datetime.now() + timedelta(days=days)
    records.append({"user_id": uid, "bot_id": bid, "expiry_date": expiry.isoformat(), "role": "user", "name": name})

    if _save_access_dataset(records):
        await update.message.reply_text(f"✅ User {uid} ({name}, Bot {bid}) ကို {expiry.strftime('%d %b %Y')} အထိ ခွင့်ပြုလိုက်ပါပြီ။")
    else:
        await update.message.reply_text("❌ Dataset update မအောင်မြင်ပါ — log ကြည့်ပါ (HF_TOKEN write access ရှိမရှိ စစ်ပါ)။")


async def cmd_edituser(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await _require_admin(update):
        return
    args = context.args
    if len(args) < 3:
        await update.message.reply_text(
            "Usage: /edituser <user_id> <bot_id> <days> [uid=NEW_USER_ID] [bid=NEW_BOT_ID] [name=NEW_NAME]\n\n"
            "ဥပမာ — သက်တမ်းတိုးရုံ: /edituser 123456 987654 30\n"
            "ဥပမာ — User ID ပြင်ရင်: /edituser 123456 987654 30 uid=999999\n"
            "ဥပမာ — Name ပြင်ရင် (name= ပြီးနောက် ကျန်တာအားလုံးကို နာမည်အဖြစ်ယူသည်): "
            "/edituser 123456 987654 30 name=Ko Aung"
        )
        return
    try:
        uid, bid, days = int(args[0]), int(args[1]), int(args[2])
    except ValueError:
        await update.message.reply_text("❌ user_id, bot_id, days အားလုံး ဂဏန်းဖြစ်ရပါမည်။")
        return

    new_uid, new_bid, new_name = None, None, None
    extra_args = args[3:]
    i = 0
    while i < len(extra_args):
        extra = extra_args[i]
        if extra.startswith("name="):
            # name can contain spaces, so everything from here to the end
            # of the command counts as the name.
            new_name = " ".join([extra.split("=", 1)[1]] + extra_args[i + 1:]).strip()
            break
        try:
            if extra.startswith("uid="):
                new_uid = int(extra.split("=", 1)[1])
            elif extra.startswith("bid="):
                new_bid = int(extra.split("=", 1)[1])
        except ValueError:
            await update.message.reply_text(f"❌ '{extra}' ကို ဂဏန်းအဖြစ် နားမလည်ပါ။")
            return
        i += 1

    records = _load_access_dataset(force=True)
    match = next((r for r in records if r.get("user_id") == uid and r.get("bot_id") == bid), None)
    if match is None:
        await update.message.reply_text("❌ ဒီ user_id/bot_id တွဲကို dataset ထဲမတွေ့ပါ။ /adduser သုံးပါ။")
        return

    expiry = datetime.now() + timedelta(days=days)
    match["expiry_date"] = expiry.isoformat()
    if new_uid is not None:
        match["user_id"] = new_uid
    if new_bid is not None:
        match["bot_id"] = new_bid
    if new_name is not None:
        match["name"] = new_name

    if _save_access_dataset(records):
        detail = f"⏰ Expiry → {expiry.strftime('%d %b %Y')}"
        if new_uid is not None:
            detail += f"\n👤 User ID → {new_uid}"
        if new_bid is not None:
            detail += f"\n🤖 Bot ID → {new_bid}"
        if new_name is not None:
            detail += f"\n📛 Name → {new_name}"
        await update.message.reply_text(f"✅ Update ပြီးပါပြီ။\n{detail}")
    else:
        await update.message.reply_text("❌ Dataset update မအောင်မြင်ပါ။")


async def cmd_deluser(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await _require_admin(update):
        return
    args = context.args
    if len(args) != 2:
        await update.message.reply_text("Usage: /deluser <user_id> <bot_id>")
        return
    try:
        uid, bid = int(args[0]), int(args[1])
    except ValueError:
        await update.message.reply_text("❌ user_id, bot_id ဂဏန်းဖြစ်ရပါမည်။")
        return

    records = _load_access_dataset(force=True)
    new_records = [r for r in records if not (r.get("user_id") == uid and r.get("bot_id") == bid)]
    if len(new_records) == len(records):
        await update.message.reply_text("⚠️ ဒီ user_id/bot_id တွဲကို dataset ထဲမတွေ့ပါ။")
        return

    if _save_access_dataset(new_records):
        await update.message.reply_text(f"🗑️ User {uid} (Bot {bid}) ကို ဖျက်လိုက်ပါပြီ။")
    else:
        await update.message.reply_text("❌ Dataset update မအောင်မြင်ပါ။")


async def cmd_broadcast(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await _require_admin(update):
        return
    if not context.args:
        await update.message.reply_text("Usage: /broadcast <message>")
        return
    message = " ".join(context.args)

    bot_id = _get_bot_id()
    records = _load_access_dataset(force=True)
    # Only message users provisioned for THIS bot instance, not every bot
    # sharing the same dataset file.
    target_ids = {r["user_id"] for r in records if r.get("bot_id") == bot_id and "user_id" in r}

    status = await update.message.reply_text(f"📢 {len(target_ids)} user(s) ဆီ ပို့နေပါသည်...")
    sent, failed = 0, 0
    for uid in target_ids:
        try:
            await context.bot.send_message(chat_id=uid, text=message)
            sent += 1
        except Exception as e:
            logger.warning(f"Broadcast failed for {uid}: {e}")
            failed += 1
        await asyncio.sleep(0.05)  # gentle pacing to avoid Telegram flood limits

    await status.edit_text(f"✅ ပို့ပြီး: {sent}   ❌ မအောင်မြင်: {failed}")


async def cmd_stats(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await _require_admin(update):
        return
    bot_id = _get_bot_id()
    records = _load_access_dataset(force=True)
    bot_records = [r for r in records if r.get("bot_id") == bot_id]

    now = datetime.now()
    active, expired, bad = 0, 0, 0
    for r in bot_records:
        try:
            if datetime.fromisoformat(r["expiry_date"]) > now:
                active += 1
            else:
                expired += 1
        except Exception:
            bad += 1

    text = (
        "📊 **Stats (ဒီ Bot အတွက်)**\n\n"
        f"👥 Total: {len(bot_records)}\n"
        f"✅ Active: {active}\n"
        f"⏰ Expired: {expired}\n"
    )
    if bad:
        text += f"⚠️ Bad records: {bad}\n"
    await update.message.reply_text(text, parse_mode="Markdown")


async def cmd_userlist(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not await _require_admin(update):
        return
    bot_id = _get_bot_id()
    records = _load_access_dataset(force=True)
    bot_records = [r for r in records if r.get("bot_id") == bot_id]

    now = datetime.now()
    active, expired, bad = 0, 0, 0
    rows = []
    for r in bot_records:
        uid = r.get("user_id")
        bid = r.get("bot_id")
        name = r.get("name") or "-"
        raw_expiry = r.get("expiry_date")
        try:
            exp = datetime.fromisoformat(raw_expiry)
            if exp > now:
                active += 1
                status = "OK"
            else:
                expired += 1
                status = "EXP"
            exp_str = exp.strftime('%d %b %Y')
        except Exception:
            bad += 1
            status = "BAD"
            exp_str = str(raw_expiry)
        rows.append((status, uid, bid, name, exp_str))

    header = (
        "📋 **User List (ဒီ Bot)**\n"
        f"👥 Total: {len(bot_records)}   ✅ Active: {active}   ⏰ Expired: {expired}"
    )
    if bad:
        header += f"   ⚠️ Bad: {bad}"
    await update.message.reply_text(header, parse_mode="Markdown")

    if not rows:
        await update.message.reply_text("```\nuser မရှိသေးပါ။\n```", parse_mode="Markdown")
        return

    # Fixed-width monospace table — user_id / bot_id line up and are easy
    # to select/copy since the whole block is one code-formatted chunk.
    name_w = max(4, min(16, max(len(str(n)) for _, _, _, n, _ in rows)))
    col_header = f"{'#':<4}{'Status':<6}{'UserID':<12}{'BotID':<12}{'Name':<{name_w}}  Expiry"
    lines = [col_header, "-" * len(col_header)]
    for idx, (status, uid, bid, name, exp_str) in enumerate(rows, start=1):
        name_disp = (name[:name_w - 1] + "…") if len(str(name)) > name_w else name
        lines.append(f"{idx:<4}{status:<6}{uid:<12}{bid:<12}{name_disp:<{name_w}}  {exp_str}")

    # Telegram caps messages at 4096 chars — chunk on line boundaries, and
    # wrap each chunk in its own ``` fence so every message renders as a
    # complete code block.
    chunks, current, current_len = [], [], 0
    for line in lines:
        if current_len + len(line) + 1 > 3800:
            chunks.append("\n".join(current))
            current, current_len = [], 0
        current.append(line)
        current_len += len(line) + 1
    if current:
        chunks.append("\n".join(current))

    for chunk in chunks:
        await update.message.reply_text(f"```\n{chunk}\n```", parse_mode="Markdown")


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if _is_admin(update.effective_user.id):
        text = (
            "🛠️ **Admin Commands**\n\n"
            "/adduser <user_id> <bot_id> <days> <name> — access အသစ်ပေးမည်\n"
            "/edituser <user_id> <bot_id> <days> [uid=NEW] [bid=NEW] [name=NEW] — သက်တမ်းတိုး / ID / Name ပြင်\n"
            "/deluser <user_id> <bot_id> — access ဖျက်\n"
            "/userlist — user list အပြည့်အစုံ (Total/Active/Expired + နံပါတ်စဉ်)\n"
            "/broadcast <message> — ဒီ Bot သုံးနေသူ user အားလုံးဆီ message ပို့\n"
            "/stats — ဒီ Bot ရဲ့ user statistics\n\n"
            "🎙️ **Bot Commands**\n"
            "/start — Voice clone စတင်\n"
            "/cancel — လက်ရှိလုပ်ဆောင်ချက် ရပ်"
        )
    else:
        text = (
            "ℹ️ **Commands**\n\n"
            "/start — Voice clone စတင်မည်\n"
            "/cancel — လက်ရှိလုပ်ဆောင်ချက် ရပ်မည်"
        )
    await update.message.reply_text(text, parse_mode="Markdown")


# =====================================================================
# Model loading
# =====================================================================
def load_model():
    global MODEL
    if MODEL is None:
        # Howard 0.6B (qwentts.cpp) replaces VoxCPM2. The engine builds
        # itself on first call (GPU build when a GPU is present, CPU
        # otherwise) and is then reused for every job, as before.
        MODEL = get_engine()
        logger.info("✨ Howard 0.6B model ready.")
    return MODEL


def split_myanmar_text(text, max_len=200):
    sentences = re.split(r'([။၊\n])', text)
    chunks = []
    current = ""
    for s in sentences:
        if len(current) + len(s) <= max_len:
            current += s
        else:
            if current.strip():
                chunks.append(current.strip())
            current = s
    if current.strip():
        chunks.append(current.strip())
    return chunks if chunks else [text]


_MM_ONES = ["", "တစ်", "နှစ်", "သုံး", "လေး", "ငါး", "ခြောက်", "ခုနစ်", "ရှစ်", "ကိုး"]
_MM_DIGIT_MAP = {ord(chr(0x1040 + i)): str(i) for i in range(10)}  # ၀-၉ → 0-9
_EN_TO_MM_DIGIT_MAP = {ord(str(i)): chr(0x1040 + i) for i in range(10)}  # 0-9 → ၀-၉, for display (not spelled words)


def _to_mm_digits(n):
    """Renders an integer using Myanmar digit characters, e.g. 12 -> "၁၂" —
    for UI text like job/queue numbers, not for TTS (which needs the fully
    spelled-out word form from _mm_int_to_words instead)."""
    return str(n).translate(_EN_TO_MM_DIGIT_MAP)
_MM_NUMBER_RE = re.compile(r'([၀-၉]{1,3}(?:,[၀-၉]{3})+(?:\.[၀-၉]+)?|[၀-၉]+(?:\.[၀-၉]+)?)(%)?')  # Myanmar digits only, optional trailing % — Arabic 0-9 is left for the model's own English reading
_EN_PERCENT_RE = re.compile(r'(?<![၀-၉])([0-9]+(?:\.[0-9]+)?)%')  # Arabic-digit number directly followed by %
# Only these two place-value words take the "့" creaky-tone shift when more
# digits follow (e.g. ‌ထောင်→ ‌ထောင့်, ရာ→ရာ့) — သောင်း/သိန်း/သန်း/ကုဋေ don't.
_MM_CONNECT_PLACES = {"ထောင်", "ရာ"}


def _mm_int_to_words(n):
    """Converts a non-negative integer to spoken Myanmar words following
    Burmese numeral tone-shift rules (e.g. 2100 -> "နှစ်ထောင့်တစ်ရာ",
    2700 -> "နှစ်ထောင့်ခုနစ်ရာ", 2000 -> "နှစ်ထောင်" with no shift since
    it's an exact multiple)."""
    if n == 0:
        return "သုည"
    scale = [
        (10**7, "ကုဋေ"),
        (10**6, "သန်း"),
        (10**5, "သိန်း"),
        (10**4, "သောင်း"),
        (10**3, "ထောင်"),
        (10**2, "ရာ"),
    ]
    chosen = []
    remainder = n
    for value, name in scale:
        if remainder >= value:
            count = remainder // value
            remainder %= value
            count_word = _mm_int_to_words(count) if count > 9 else _MM_ONES[count]
            chosen.append((count_word + name, name))

    tail = ""
    if remainder > 0:
        if remainder < 10:
            tail = _MM_ONES[remainder]
        else:
            tens_digit, ones_digit = divmod(remainder, 10)
            tens_word = "ဆယ်" if tens_digit == 1 else _MM_ONES[tens_digit] + "ဆယ်"
            tail = tens_word if ones_digit == 0 else f"{tens_word}့{_MM_ONES[ones_digit]}"

    result = ""
    for i, (word, name) in enumerate(chosen):
        is_last_overall = (i == len(chosen) - 1) and not tail
        if is_last_overall or name not in _MM_CONNECT_PLACES:
            result += word
        else:
            result += word + "့"
    result += tail
    return result


def _mm_number_token_to_words(token):
    token = token.translate(_MM_DIGIT_MAP).replace(",", "")
    if "." in token:
        int_part, dec_part = token.split(".", 1)
        int_words = _mm_int_to_words(int(int_part)) if int_part else "သုည"
        # Decimal digits are read one at a time after "ဒတ်သမ", not as a
        # combined number (e.g. .14 -> "ဒတ်သမ တစ် လေး", not "ဒတ်သမ တစ်ဆယ့်လေး").
        dec_words = "".join(_MM_ONES[int(d)] for d in dec_part)
        return f"{int_words}ဒတ်သမ{dec_words}"
    return _mm_int_to_words(int(token)) if token else ""


def normalize_myanmar_numbers(text):
    """Rewrites digit runs (Myanmar or Arabic numerals, comma-grouped or
    plain, with an optional decimal point) into fully spelled-out Myanmar
    words so the TTS model reads them in Burmese instead of English.
    A Myanmar-digit number followed by "%" reads as "...ရာခိုင်နှုန်း";
    an Arabic-digit number followed by "%" keeps its digits (for the
    model's own English reading) but the "%" becomes " percent" so it's
    read out clearly instead of relying on the model's own (buggy) percent
    handling."""
    def _mm_repl(m):
        number_word = _mm_number_token_to_words(m.group(1))
        return f"{number_word}ရာခိုင်နှုန်း" if m.group(2) else number_word

    text = _MM_NUMBER_RE.sub(_mm_repl, text)
    text = _EN_PERCENT_RE.sub(lambda m: f"{m.group(1)} percent", text)
    return text


def _apply_fade(wav, sr, fade_ms=20):
    """Short linear fade in/out at segment edges — prevents the audible
    click/pop that happens when two independently-generated chunks are
    concatenated directly (a sudden jump from non-zero amplitude to the
    silence gap, and back, sounds like an extra "pop" between segments)."""
    n = int(sr * fade_ms / 1000)
    if wav.size < 2 * n or n <= 0:
        return wav
    wav = wav.copy()
    wav[:n] *= np.linspace(0.0, 1.0, n, dtype=np.float32)
    wav[-n:] *= np.linspace(1.0, 0.0, n, dtype=np.float32)
    return wav


def _normalize_loudness(wav, target_rms_db=-14.0, peak_limit=0.98):
    """Boosts audio to a consistent, louder perceived volume. Peak-only
    normalization can still sound quiet if the signal has a soft average
    level with only brief loud peaks — this targets RMS (average loudness)
    instead, then applies a peak safety limit so the boost doesn't clip
    into distortion. Used per-chunk so each chunk starts from a similar
    baseline before final assembly."""
    if wav.size == 0:
        return wav
    rms = float(np.sqrt(np.mean(np.square(wav))))
    if rms > 1e-8:
        target_rms = 10 ** (target_rms_db / 20)
        wav = wav * (target_rms / rms)
    peak = float(np.max(np.abs(wav)))
    if peak > peak_limit:
        wav = wav * (peak_limit / peak)
    return np.clip(wav, -1.0, 1.0)


def _apply_agc(wav, sr, target_rms_db=-14.0, window_ms=300, max_gain_db=12.0, peak_limit=0.98):
    """Windowed automatic gain control over the whole final clip. Per-chunk
    normalization alone only equalizes each chunk's *average* level — it
    doesn't correct a volume ramp that happens gradually across the full
    clip (within a chunk, or building up over several chunks). This
    computes a short-window loudness envelope and continuously adjusts
    gain to flatten it, smoothing the gain curve itself so the correction
    doesn't pump/breathe audibly."""
    if wav.size == 0:
        return wav
    try:
        from scipy.ndimage import uniform_filter1d
    except Exception:
        # scipy should already be present (librosa depends on it), but
        # fall back to a single global normalize if it's ever missing.
        return _normalize_loudness(wav, target_rms_db, peak_limit)

    window = max(1, int(sr * window_ms / 1000))
    if wav.size < window:
        return _normalize_loudness(wav, target_rms_db, peak_limit)

    local_ms = uniform_filter1d(np.square(wav.astype(np.float64)), size=window, mode='nearest')
    local_rms = np.sqrt(np.maximum(local_ms, 1e-12))
    target_rms = 10 ** (target_rms_db / 20)
    max_gain = 10 ** (max_gain_db / 20)
    gain = np.clip(target_rms / local_rms, 1.0 / max_gain, max_gain)
    gain = uniform_filter1d(gain, size=window, mode='nearest')  # smooth to avoid audible pumping

    out = (wav.astype(np.float64) * gain).astype(np.float32)
    peak = float(np.max(np.abs(out)))
    if peak > peak_limit:
        out = out * (peak_limit / peak)
    return np.clip(out, -1.0, 1.0)


async def _compress_for_telegram(wav_path, target_mb=45, job=None):
    """Convert a wav to a compressed mp3 so long outputs fit Telegram's
    ~50MB single-file upload limit without splitting into multiple files.
    Steps the bitrate down until the mp3 is under target_mb, or gives up
    and returns the smallest one it managed to produce.
    """
    mp3_path = wav_path.rsplit('.', 1)[0] + ".mp3"
    target_bytes = target_mb * 1024 * 1024
    last_path = None
    for bitrate in ("128k", "96k", "64k", "48k", "32k"):
        if job is not None:
            _check_cancel(job)
        proc = await asyncio.create_subprocess_exec(
            "ffmpeg", "-y", "-i", wav_path, "-vn", "-ac", "1", "-ar", "44100",
            "-b:a", bitrate, mp3_path,
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
        )
        await proc.wait()
        if proc.returncode == 0 and os.path.exists(mp3_path):
            last_path = mp3_path
            if os.path.getsize(mp3_path) <= target_bytes:
                return mp3_path
    # Either ffmpeg isn't available or even 32k is still too big — fall back
    # to whatever we produced (or the original wav if ffmpeg failed outright).
    return last_path or wav_path


TELEGRAM_SAFE_UPLOAD_BYTES = 49 * 1024 * 1024  # stay under the 50MB cloud API ceiling


async def _send_with_retry(send_factory, description="send", attempts=3):
    """Runs one Telegram send, retrying transient network failures.

    Colab's route to api.telegram.org drops often enough that a single
    attempt is not reliable — a finished generation used to be lost to
    one TimedOut at the final hop. NetworkError/TimedOut are retried up
    to `attempts` times with a short backoff; RetryAfter (flood control)
    is honoured by waiting as long as Telegram asks. Any other error
    (bad request, bot blocked, ...) is raised immediately — retrying it
    would never succeed. `send_factory` is a zero-arg callable that must
    return a FRESH coroutine on every call (a coroutine object cannot be
    re-awaited, and a half-uploaded file object cannot be rewound).
    """
    backoff = (2.0, 5.0)
    last_exc = None
    for attempt in range(1, attempts + 1):
        try:
            return await send_factory()
        except RetryAfter as e:
            last_exc = e
            if attempt < attempts:
                wait = float(getattr(e, "retry_after", 0) or 0) + 1.0
                logger.warning(f"{description}: flood control (RetryAfter) — waiting {wait:.0f}s before attempt {attempt + 1}/{attempts}")
                await asyncio.sleep(wait)
        except (NetworkError, TimedOut) as e:
            last_exc = e
            if attempt < attempts:
                wait = backoff[min(attempt - 1, len(backoff) - 1)]
                logger.warning(f"{description}: network error on attempt {attempt}/{attempts} ({e}) — retrying in {wait:.0f}s")
                await asyncio.sleep(wait)
    raise last_exc


class FileDownloadFailed(Exception):
    """A user-sent file could not be downloaded after every retry.
    Carries the last underlying error. Kept distinct from other intake
    failures so the handlers can tell the user the truth — the download
    failed, please send the file directly — instead of blaming the file
    itself (the old catch-all claimed "what you sent is not an audio
    file" for ANY error, including a Telegram-side "Not Found")."""

    def __init__(self, file_id, last_error):
        super().__init__(f"download of Telegram file {file_id} failed: {last_error}")
        self.file_id = file_id
        self.last_error = last_error


async def _download_telegram_file(bot, file_id, dest_path):
    """Downloads one user-sent Telegram file to dest_path, resiliently.

    A single get_file + download used to be enough on the cloud Bot API,
    but against a Local Bot API server the file may still be in transit
    into the server's own storage when the message arrives — the first
    get_file then answers "Not Found" for a perfectly good file (this is
    what bit forwarded reference voices in the field: file ids and paths
    are bound to the API server that issued them). So: up to 3 attempts
    with a short backoff, on ANY exception. When the returned file_path
    is an absolute path AND that path exists on this machine (bot
    co-located with its Local Bot API server, --local mode), the file is
    copied straight off disk instead of being fetched over HTTP.
    Returns dest_path; raises FileDownloadFailed after the last attempt.
    """
    backoff = (1.5, 3.0)
    last_exc = None
    for attempt in range(1, 4):
        try:
            tg_file = await bot.get_file(file_id)
            src_path = getattr(tg_file, "file_path", None)
            if src_path and os.path.isabs(src_path) and os.path.exists(src_path):
                shutil.copyfile(src_path, dest_path)
            else:
                await tg_file.download_to_drive(dest_path)
            return dest_path
        except Exception as e:
            last_exc = e
            if attempt < 3:
                wait = backoff[attempt - 1]
                logger.warning(f"file download: attempt {attempt}/3 failed ({e}) — retrying in {wait:.1f}s")
                await asyncio.sleep(wait)
    raise FileDownloadFailed(file_id, last_exc)


# =====================================================================
# Delivery fallback — used only when Telegram itself cannot take the
# finished file (over the 50MB cloud ceiling, or the send keeps
# failing after retries). Copies are kept under FALLBACK_DIR_ROOT
# inside the Colab runtime, then, in order: a Gradio download link
# for the kept copy; split-and-send — the audio cut into
# Telegram-sized parts and sent right in the chat; and, ONLY when
# the operator explicitly opted in, a native upload to the
# operator's OWN Google Drive (see _get_drive_service) returning a
# share link. The Drive stage is OFF by default (Option A,
# 2026-11-19): end users only ever paste a token and press Run All,
# so the default chain never mounts Drive and never asks for a
# Google permission. Nothing about the fallback is baked into the
# .so: with no config present it tries Gradio, then split-and-send,
# and finally degrades to "kept in runtime"; the job cleanup (which
# only removes work-dir originals) never touches the fallback copies.
# =====================================================================
FALLBACK_DIR_ROOT = "/content/voxclone_fallback"
_FALLBACK_CONFIG = {"loaded": False, "data": {}}
_GRADIO_APP = {"base_url": None, "root": None, "attempted": False}

_FALLBACK_ENV_KEYS = {
    "drive_credentials_file": "VOXCLONE_DRIVE_CREDENTIALS",
    "gradio_base_url": "VOXCLONE_GRADIO_BASE_URL",
    "download_link_template": "VOXCLONE_DOWNLOAD_LINK_TEMPLATE",
    "fallback_dir": "VOXCLONE_FALLBACK_DIR",
    "fallback_use_gradio": "VOXCLONE_FALLBACK_USE_GRADIO",
    "fallback_use_drive": "VOXCLONE_FALLBACK_USE_DRIVE",
}


def _cfg_flag(cfg, key, default=True):
    """Boolean stage toggle from the fallback config: JSON booleans
    pass through; strings count as False when 0/false/no/off."""
    value = (cfg or {}).get(key)
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() not in ("0", "false", "no", "off")


def _load_fallback_config():
    """Reads voxclone_fallback.json (cwd first, then this module's
    directory); environment variables override individual JSON keys.
    Cached after the first read. Returns {} when nothing is configured.
    """
    if _FALLBACK_CONFIG["loaded"]:
        return _FALLBACK_CONFIG["data"]
    data = {}
    for candidate in (
        os.path.join(os.getcwd(), "voxclone_fallback.json"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "voxclone_fallback.json"),
    ):
        try:
            if os.path.exists(candidate):
                with open(candidate, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    data = loaded
                break
        except Exception as e:
            logger.warning(f"Fallback config {candidate} could not be read: {e}")
    for key, env_name in _FALLBACK_ENV_KEYS.items():
        value = os.environ.get(env_name)
        if value:
            data[key] = value
    _FALLBACK_CONFIG["data"] = data
    _FALLBACK_CONFIG["loaded"] = True
    return data


_FALLBACK_MIME_TYPES = {".mp3": "audio/mpeg", ".wav": "audio/wav", ".srt": "text/plain"}


def _start_gradio_server_sync(root_dir):
    """Starts (once per process) a minimal Gradio app that serves the
    fallback directory and returns its public base URL, or None on
    any failure. Gradio is imported — and, if missing, pip-installed —
    only here, the first time a fallback actually needs it, so normal
    runs pay nothing for the feature. The share=True tunnel makes the
    kept copies downloadable by link ({base}/file=<path>) for as long
    as this Colab session lives. A failed first attempt is not
    retried on later fallbacks in the same session (install + tunnel
    setup are slow); split-and-send is the next stage anyway.
    Blocking — call via run_in_executor.
    """
    if _GRADIO_APP["base_url"]:
        return _GRADIO_APP["base_url"]
    if _GRADIO_APP["attempted"]:
        return None
    _GRADIO_APP["attempted"] = True
    try:
        try:
            import gradio as gr
        except ImportError:
            logger.info("Gradio not installed — installing it for the delivery fallback.")
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "gradio"],
                check=False,
            )
            import gradio as gr
        demo = gr.Blocks(title="VoxClone")
        with demo:
            gr.Markdown("# VoxClone — delivery files")
        result = demo.launch(
            share=True,
            prevent_thread_lock=True,
            allowed_paths=[root_dir],
            quiet=True,
        )
        base_url = getattr(demo, "share_url", None) or getattr(demo, "local_url", None)
        if not base_url and isinstance(result, tuple):
            # Older Gradio releases return (local_url, share_url).
            for part in result:
                if isinstance(part, str) and part.startswith("http"):
                    base_url = part
        if base_url:
            _GRADIO_APP["base_url"] = base_url.rstrip("/")
            _GRADIO_APP["root"] = root_dir
            logger.info(f"Gradio fallback server up at {_GRADIO_APP['base_url']}")
            return _GRADIO_APP["base_url"]
        logger.warning("Gradio fallback server started without a public URL.")
    except Exception as e:
        logger.warning(f"Gradio fallback server failed to start: {e}")
    return None


def _upload_to_drive_sync(file_path, cfg):
    """Uploads one file to the operator's OWN Google Drive via the
    Drive API and returns an anyone-with-link share URL, or None on
    any failure. The file lands in the Drive of the Google account
    the operator authenticated with in this Colab (see
    _get_drive_service) — there is no central upload endpoint and no
    credential compiled into the .so. Blocking — call via
    run_in_executor. `cfg` is accepted for signature compatibility
    with the fallback chain and is currently unused.
    """
    try:
        from googleapiclient.http import MediaFileUpload
        service = _get_drive_service()
        uploaded = service.files().create(
            body={'name': os.path.basename(file_path)},
            media_body=MediaFileUpload(
                file_path,
                mimetype=_FALLBACK_MIME_TYPES.get(os.path.splitext(file_path)[1].lower()),
                resumable=True,
            ),
            fields='id',
        ).execute()
        file_id = uploaded['id']
        # Anyone with the link can view/download — there's no Telegram
        # user email to share it to directly, so this is the narrowest
        # sharing level that still lets the requester open the link.
        service.permissions().create(
            fileId=file_id,
            body={'type': 'anyone', 'role': 'reader'},
        ).execute()
        return f"https://drive.google.com/file/d/{file_id}/view?usp=sharing"
    except Exception as e:
        logger.warning(f"Drive fallback upload of {file_path} failed: {e}")
    return None


# Per-part ceiling for the split-and-send stage: the same 45MB target
# _compress_for_telegram aims at, comfortably under the 50MB cloud API
# ceiling (TELEGRAM_SAFE_UPLOAD_BYTES).
SPLIT_PART_TARGET_BYTES = 45 * 1024 * 1024


def _split_audio_file_sync(file_path, dest_dir):
    """Cuts one audio file into sequential parts of at most
    SPLIT_PART_TARGET_BYTES each and returns their paths in play
    order ([] on any failure — the caller then moves to the next
    fallback stage). Blocking — call via run_in_executor.

    The duration comes from soundfile (the project's usual probe);
    the part count is ceil(size / target) and the file is cut into
    equal-length segments, which keeps every part at ~size/parts:
    the deliverable at this point is the CBR mp3 produced by
    _compress_for_telegram (constant bitrate — equal time means
    equal bytes), and even the rare uncompressed-wav deliverable is
    constant-rate PCM. ffmpeg's segment muxer with -c copy cuts on
    frame boundaries without re-encoding. A file already under the
    target needs no split and returns [] (a single "part" would just
    be the file itself). Every produced part is size-checked against
    TELEGRAM_SAFE_UPLOAD_BYTES afterwards — a part that still comes
    out too big fails the whole stage rather than dying inside a
    Telegram send.
    """
    try:
        size = os.path.getsize(file_path)
        if size <= SPLIT_PART_TARGET_BYTES:
            return []
        duration = float(sf.info(file_path).duration)
        if duration <= 0:
            return []
        parts_count = -(-size // SPLIT_PART_TARGET_BYTES)  # ceil
        segment_time = duration / parts_count
        stem, ext = os.path.splitext(os.path.basename(file_path))
        pattern = os.path.join(dest_dir, f"{stem}_part%02d{ext}")
        proc = subprocess.run(
            [
                "ffmpeg", "-y", "-i", file_path,
                "-f", "segment", "-segment_time", f"{segment_time:.3f}",
                "-c", "copy", pattern,
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        if proc.returncode != 0:
            logger.warning(f"Split of {file_path} failed (ffmpeg rc={proc.returncode}).")
            return []
        parts = sorted(
            os.path.join(dest_dir, name)
            for name in os.listdir(dest_dir)
            if name.startswith(f"{stem}_part") and name.endswith(ext)
        )
        if len(parts) < 2:
            logger.warning(f"Split of {file_path} produced {len(parts)} part(s) — abandoning the split route.")
            return []
        for part in parts:
            if os.path.getsize(part) > TELEGRAM_SAFE_UPLOAD_BYTES:
                logger.warning(f"Split part {part} is still over the Telegram ceiling — abandoning the split route.")
                return []
        return parts
    except Exception as e:
        logger.warning(f"Split of {file_path} failed: {e}")
        return []


async def _send_audio_parts(context, chat_id, parts):
    """Sends pre-cut audio parts in order, each captioned
    "အပိုင်း i/N" so the user can play them back sequentially.
    Returns True only when EVERY part went out — a half-delivered
    set would leave the user with an unplayable fragment, so any
    failure abandons the route and the caller falls through to the
    next fallback stage for the whole file.
    """
    total = len(parts)
    for idx, part_path in enumerate(parts, start=1):
        label = f"အပိုင်း {_to_mm_digits(idx)}/{_to_mm_digits(total)}"

        def _make_send(p=part_path, caption_text=label):
            async def _send():
                # Re-open per attempt, same as the main delivery path:
                # a half-uploaded file object cannot be rewound.
                with open(p, 'rb') as audio_f:
                    return await context.bot.send_audio(
                        chat_id=chat_id, audio=audio_f, caption=caption_text
                    )
            return _send

        try:
            await _send_with_retry(_make_send(), f"split part {idx}/{total}")
        except Exception as e:
            logger.error(f"Split delivery failed at part {idx}/{total}: {e}")
            return False
    return True


async def _deliver_via_fallback(context, chat_id, user_id, file_stamp, items):
    """Last-resort delivery for finished files Telegram could not take.

    `items` is a list of {"path", "filename", "label"} dicts. Each file
    is copied into <fallback_dir>/<user_id>_<file_stamp>/ — those copies
    are deliberately NOT touched by the job cleanup (which only removes
    the work-dir originals), so they survive for later retrieval. Then
    the delivery routes are tried in order: a Gradio download link
    for the kept copy (an externally configured link template / base
    URL when present, otherwise the lazily started built-in Gradio
    server); split-and-send — the audio cut into Telegram-sized
    parts and sent in this chat; a native upload to the operator's
    own Google Drive (ONLY when that stage was explicitly opted into
    — it is off by default, see _init_drive); and finally the kept
    copy itself. The user is told whatever route actually worked.
    Returns a short tag for the admin report — the route kinds joined
    with "+", e.g. "gradio", "split (3 parts)", "drive", "link", or
    "kept". Never raises — a fallback failure must not mask the fact
    that generation itself succeeded.
    """
    cfg = _load_fallback_config()
    root = cfg.get("fallback_dir") or FALLBACK_DIR_ROOT
    dest_dir = os.path.join(root, f"{user_id}_{file_stamp}")
    loop = asyncio.get_event_loop()
    kept = []
    try:
        os.makedirs(dest_dir, exist_ok=True)
        for item in items:
            dest = os.path.join(dest_dir, item["filename"])
            shutil.copy2(item["path"], dest)
            kept.append({"label": item["label"], "filename": item["filename"], "path": dest, "link": None, "link_kind": None})
    except Exception as e:
        logger.error(f"Fallback copy failed: {e}")

    # Stage 2 — Gradio download link for the kept copies. An external
    # link template / Gradio base URL from the config wins when set
    # (that deployment already serves the files itself); otherwise the
    # built-in Gradio server is started lazily, once per session.
    if kept and _cfg_flag(cfg, "fallback_use_gradio", True):
        template = cfg.get("download_link_template")
        gradio_base = cfg.get("gradio_base_url")
        if template:
            for entry in kept:
                entry["link"] = template.replace("{path}", entry["path"])
                entry["link_kind"] = "link"
        elif gradio_base:
            for entry in kept:
                entry["link"] = f"{gradio_base.rstrip('/')}/file={entry['path']}"
                entry["link_kind"] = "link"
        else:
            base_url = await loop.run_in_executor(None, _start_gradio_server_sync, root)
            if base_url:
                for entry in kept:
                    entry["link"] = f"{base_url}/file={entry['path']}"
                    entry["link_kind"] = "gradio"

    # Stage 3 — split-and-send: cut the kept audio copy into
    # Telegram-sized parts and send them right here in the chat.
    # Needs no external service and no Google permission, so it
    # outranks the (opt-in) Drive stage. It applies only to the
    # audio entry — an SRT is far too small to ever need splitting —
    # and only while the audio still has no download link.
    split_parts = 0
    audio_entry = next((e for e in kept if e["label"] == "အသံဖိုင်"), None)
    if audio_entry is not None and not audio_entry["link"]:
        parts = await loop.run_in_executor(None, _split_audio_file_sync, audio_entry["path"], dest_dir)
        if parts and await _send_audio_parts(context, chat_id, parts):
            audio_entry["link_kind"] = "split"
            audio_entry["split_parts"] = len(parts)
            split_parts = len(parts)

    # Stage 4 — native Drive upload for anything still without a
    # link. OPT-IN (Option A, 2026-11-19): off unless the fallback
    # config explicitly enables it, so the default bot never mounts
    # Drive or asks for a Google permission (see _init_drive).
    if kept and _cfg_flag(cfg, "fallback_use_drive", False):
        for entry in kept:
            if entry["link"] or entry["link_kind"] == "split":
                continue
            link = await loop.run_in_executor(None, _upload_to_drive_sync, entry["path"], cfg)
            if link:
                entry["link"] = link
                entry["link_kind"] = "drive"

    has_audio = any(entry["label"] == "အသံဖိုင်" for entry in kept)
    if has_audio:
        lines = ["⚠️ ချိတ်ဆက်မှု ပြဿနာ (သို့) ဖိုင်အရွယ်အစား ကြီးလွန်းတာကြောင့် အသံဖိုင်ကို Telegram ကနေ တိုက်ရိုက် မပို့နိုင်ခဲ့ပါ။"]
    else:
        lines = ["⚠️ ချိတ်ဆက်မှု ပြဿနာကြောင့် ဖိုင်ကို Telegram ကနေ တိုက်ရိုက် မပို့နိုင်ခဲ့ပါ။"]
    if not kept:
        lines.append("🗂 ဖိုင်ကို Runtime ထဲမှာ သိမ်းထားရန် မအောင်မြင်ခဲ့ပါ။")
    for entry in kept:
        if entry.get("split_parts"):
            lines.append(f"✂️ {entry['label']}: ဖိုင်အရွယ်အစား ကြီးလွန်းလို့ အပိုင်း {_to_mm_digits(entry['split_parts'])} ပိုင်း ခွဲပြီး Telegram ကနေပဲ ပို့ပေးထားပါတယ်။")
        elif entry["link"] and entry["link_kind"] == "drive":
            lines.append(f"☁️ {entry['label']} (Drive): {entry['link']}")
        elif entry["link"]:
            lines.append(f"🔗 {entry['label']} (Download): {entry['link']}")
        else:
            lines.append(f"🗂 {entry['label']}: Colab Runtime ထဲမှာ {entry['filename']} အမည်နဲ့ သိမ်းထားပါတယ်။")
    lines.append("👉 Runtime မပိတ်ခင် Download ဆွဲထားပါ။ အဆင်မပြေပါက @kcteamofficialbot ကို ဆက်သွယ်ပါ။")
    try:
        await _send_with_retry(
            lambda: context.bot.send_message(chat_id=chat_id, text="\n".join(lines)),
            "fallback notification",
        )
    except Exception as e:
        logger.error(f"Fallback notification could not be sent: {e}")

    kinds = []
    if any(entry["link_kind"] == "gradio" for entry in kept):
        kinds.append("gradio")
    if split_parts:
        kinds.append(f"split ({split_parts} parts)")
    for kind in ("drive", "link"):
        if any(entry["link_kind"] == kind for entry in kept):
            kinds.append(kind)
    if kinds:
        return "+".join(kinds)
    return "kept"


def _adjust_pitch_speed(wav, sr, pitch_shift, speed_rate):
    """librosa's phase-vocoder pitch/time-stretch (used previously) tends to
    sound watery/robotic, especially away from 1.0x. pyrubberband (a Python
    wrapper around the Rubber Band library) gives noticeably cleaner results
    for both operations — used when available, with a librosa fallback so
    this doesn't break on a Colab that hasn't installed the rubberband-cli
    apt package yet."""
    global _LAST_PITCH_PATH
    if pitch_shift == 0 and speed_rate == 1.0:
        _LAST_PITCH_PATH = None
        return wav
    try:
        import pyrubberband as pyrb
        if pitch_shift != 0:
            wav = pyrb.pitch_shift(wav, sr, pitch_shift)
        if speed_rate != 1.0:
            wav = pyrb.time_stretch(wav, sr, speed_rate)
        _LAST_PITCH_PATH = "rubberband"
        return wav
    except Exception as e:
        logger.warning(f"pyrubberband unavailable, falling back to librosa: {e}")
        _LAST_PITCH_PATH = "librosa"
        if pitch_shift != 0:
            wav = librosa.effects.pitch_shift(wav, sr=sr, n_steps=pitch_shift)
        if speed_rate != 1.0:
            wav = librosa.effects.time_stretch(wav, rate=speed_rate)
        return wav


async def convert_to_wav(input_path):
    output_path = input_path.rsplit('.', 1)[0] + "_std.wav"
    # ffmpeg covers far more input formats/codecs than librosa/soundfile
    # alone (mp3, m4a/aac, ogg/opus, flac, wma, amr, even a voice note
    # muxed inside a video container) — so reference-voice uploads of
    # "any audio type" actually work rather than failing on exotic codecs.
    try:
        proc = await asyncio.create_subprocess_exec(
            "ffmpeg", "-y", "-i", input_path, "-ac", "1", output_path,
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
        )
        await proc.wait()
        if proc.returncode == 0 and os.path.exists(output_path):
            return output_path
    except Exception as e:
        logger.warning(f"ffmpeg conversion failed, falling back to librosa: {e}")
    # Fallback for the rare case ffmpeg itself is missing/fails.
    try:
        y, sr = librosa.load(input_path, sr=None)
        sf.write(output_path, y, sr)
        return output_path
    except Exception as e:
        logger.error(f"Conversion error: {e}")
        return input_path


# =====================================================================
# Handlers
# =====================================================================
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    bot_id = _get_bot_id()
    allowed, deny_msg, expiry = await asyncio.get_event_loop().run_in_executor(
        None, check_access, user_id, bot_id
    )
    if not allowed:
        await update.message.reply_text(deny_msg)
        return ConversationHandler.END

    next_text_version = context.user_data.get('text_version', 0) + 1
    context.user_data.clear()
    context.user_data['text_version'] = next_text_version
    context.user_data['pitch'] = 0
    context.user_data['speed'] = 1.0
    context.user_data['aliases'] = {}

    expiry_line = ""
    if expiry is not None:
        expiry_line = f"သင့်အကောင့်သက်တမ်းကုန်ဆုံးရက်မှာ {expiry.strftime('%d %b %Y')} ဖြစ်ပါတယ်။\n\n"

    queue_line = ""
    if PROCESSING_LOCK.locked():
        queue_line = (
            "⏳ အသံထုတ်နေဆဲဖြစ်ပါတယ်။ "
            "အသံနမူနာနဲ့စာသားကို ညွှန်ကြားချက်အတိုင်းအစဉ်လိုက် ပေးပို့ထားလိုက်ပါ၊ "
            "ရှေ့က job ပြီးတာနဲ့ သင့် Generate ကို auto စတင်ပေးပါလိမ့်မယ်။\n\n"
        )

    await update.message.reply_text(
        "🎙️ **Vox Clone  Bot** မှ ကြိုဆိုပါတယ်။\n\n"
        f"{expiry_line}{queue_line}"
        "၁။ အရင်ဆုံး ၁၀ စက္ကန့်မှ ၃၀ စက္ကန့်အတွင်းရှိ ရ‌ှင်းလင်းပြတ်သားသည့်နမူနာအသံဖိုင်ကို ပို့ပေးပါ။ Video ဖိုင်မရပါ။\nmp3, wav, m4a, Voice Message အဆင်ပြေရာပို့နိုင်ပါတယ်။\n 🔔အသုံးပြုသည့်အသံအတွက် အသုံးပြုသူတွင်သာတာဝန်ရှိပါသည်။",
        parse_mode="Markdown"
    )
    return WAITING_FOR_REF_VOICE


async def handle_ref_voice(update: Update, context: ContextTypes.DEFAULT_TYPE):
    voice = update.message.voice or update.message.audio or update.message.document
    if not voice:
        await update.message.reply_text("❌ ကျေးဇူးပြု၍ အသံဖိုင် ပို့ပေးပါ။")
        return WAITING_FOR_REF_VOICE

    status_msg = await update.message.reply_text("အသံဖိုင်ကို စစ်ဆေးနေပါသည်... ⏳")

    try:
        ext = voice.file_name.split('.')[-1] if hasattr(voice, 'file_name') and voice.file_name else 'ogg'
        raw_path = f"ref_{update.message.from_user.id}.{ext}"
        await _download_telegram_file(context.bot, voice.file_id, raw_path)

        wav_path = await convert_to_wav(raw_path)

        duration_sec = await asyncio.get_event_loop().run_in_executor(
            None, lambda: sf.info(wav_path).duration
        )
        # Reference voice-sample rule (owner's order): users 10-30 s;
        # 1-2 s beyond either bound is quietly accepted (handled
        # silently by ref_duration_ok); admin has no limit, as before.
        accepted, reject_msg = ref_duration_ok(
            duration_sec, _is_admin(update.message.from_user.id))
        if not accepted:
            for p in (raw_path, wav_path):
                try:
                    if p and os.path.exists(p):
                        os.remove(p)
                except Exception:
                    pass
            await status_msg.edit_text(reject_msg)
            return WAITING_FOR_REF_VOICE

        context.user_data['ref_voice_path'] = wav_path

        await status_msg.edit_text(
            "✅ မူလအသံ ရပါပြီ။\n\n"
            "အခု ဒီအသံထဲမှာ **ပြောထားတဲ့ စာသားအတိအကျ** ကို ရိုက်ပို့ပေးပါ။\n"
            "အသံနဲ့ စာသား တူရပါမယ် — စာသားမှားရင် အသံတူမှာ မဟုတ်ပါဘူး။"
        )
        return WAITING_FOR_REF_TEXT
    except FileDownloadFailed:
        await status_msg.edit_text("❌ ပို့လိုက်တဲ့ဖိုင်ကို download ဆွဲလို့ မရပါ။ ဖိုင်ကို Forward မလုပ်ဘဲ တိုက်ရိုက် ပြန်ပို့ပေးပါ။ /start နှိပ်ပြီးပြန်စပါ။")
        return WAITING_FOR_REF_VOICE
    except Exception as e:
        await status_msg.edit_text(f"❌ အသံဖိုင်ကို လုပ်ဆောင်ရာတွင် အမှားတစ်ခု ဖြစ်ပွားခဲ့ပါသည်။ /start နှိပ်ပြီးပြန်စပါ။{e}")
        return WAITING_FOR_REF_VOICE


async def handle_ref_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    # Howard's clone mode needs the EXACT transcript of the reference
    # voice — the user types it (owner's order; no auto-transcription).
    text = (update.message.text or "").strip()
    if not text:
        await update.message.reply_text(
            "❌ စာသား မရှိပါ။ နမူနာအသံထဲမှာ ပြောထားတဲ့ စာသားအတိအကျကို ရိုက်ပို့ပေးပါ။")
        return WAITING_FOR_REF_TEXT
    context.user_data['ref_text'] = text
    await update.message.reply_text(
        "✅ နမူနာစာသား ရပါပြီ။\n\nအခု ဤအသံဖြင့် ပြောစေချင်တဲ့ **စာသား (Text)** သို့မဟုတ် **File (.txt, .md)** ကို ပို့ပေးပါ။\n "
        "စာလုံးရေ ၄၀၀၀‌‌ေကျာ်ပါကဖိုင်အဖြစ်‌ပေးပို့ပါ \n\n ဖိုင်လုပ်နည်းကို ဒီလင့်မှာကြည့်ပါ \n https://t.me/c/4485540732/7 (VIP Only)"
    )
    return WAITING_FOR_TEXT_OR_FILE


TEXT_DEBOUNCE_SECONDS = 2.5  # how long to wait for more Telegram-auto-split parts before treating the text as complete


async def handle_text_or_file(update: Update, context: ContextTypes.DEFAULT_TYPE):
    # Once the pronunciation-edit prompt has been sent, further text from
    # this user is pronunciation input, not new material to generate —
    # route it there instead of treating it as a fresh raw_text submission.
    if context.user_data.get('awaiting_pronunciation'):
        return await handle_pronunciation_text(update, context)

    text = ""
    if update.message.text:
        text = update.message.text
    elif update.message.document:
        doc = update.message.document
        ext = doc.file_name.split('.')[-1].lower()
        file_path = f"input_{update.message.from_user.id}.{ext}"
        try:
            await _download_telegram_file(context.bot, doc.file_id, file_path)
        except FileDownloadFailed:
            await update.message.reply_text("❌ ပို့လိုက်တဲ့ဖိုင်ကို download ဆွဲလို့ မရပါ။ ဖိုင်ကို Forward မလုပ်ဘဲ တိုက်ရိုက် ပြန်ပို့ပေးပါ။")
            return WAITING_FOR_TEXT_OR_FILE

        try:
            if ext in ['txt', 'md']:
                with open(file_path, 'r', encoding='utf-8') as f:
                    text = f.read()
            elif ext == 'pdf':
                import pypdf
                reader = pypdf.PdfReader(file_path)
                text = "".join([page.extract_text() + "\n" for page in reader.pages])
            else:
                await update.message.reply_text("❌ .txt, .pdf, .md သာ ပို့ပေးပါ။")
                return WAITING_FOR_TEXT_OR_FILE
        except Exception as e:
            await update.message.reply_text(f"❌ File Error: {e}")
            return WAITING_FOR_TEXT_OR_FILE
        finally:
            if os.path.exists(file_path):
                os.remove(file_path)

    if not text.strip():
        await update.message.reply_text("❌ စာသား မရှိပါ။ ပြန်ပို့ပေးပါ။")
        return WAITING_FOR_TEXT_OR_FILE

    # Telegram itself auto-splits a very long paste into several sequential
    # messages before sending them — buffer each part here and only move on
    # once no further part has arrived for a short debounce window, joining
    # everything back into one continuous text in the order it arrived.
    parts = context.user_data.setdefault('text_parts', [])
    parts.append(text)
    my_version = context.user_data.get('text_version', 0) + 1
    context.user_data['text_version'] = my_version
    chat_id = update.effective_chat.id

    async def _finalize_after_debounce():
        await asyncio.sleep(TEXT_DEBOUNCE_SECONDS)
        if context.user_data.get('text_version') != my_version:
            return  # a newer part arrived meanwhile — that call's timer will finalize instead
        full_text = "".join(context.user_data.pop('text_parts', []))
        context.user_data['raw_text'] = full_text
        context.user_data['awaiting_pronunciation'] = True
        keyboard = [[InlineKeyboardButton("အသံထွက်ပြင်ဆင်မည်", callback_data="pron_edit"),
                     InlineKeyboardButton("ကျော်မည်", callback_data="pron_skip")]]
        await context.bot.send_message(
            chat_id=chat_id,
            text="🎙️အချို့သောစကားလုံးများကိုအသံထွက်ပြင်ဆင်ပေးပါက အသံပိုမိုပီသနိုင်ပါတယ်။ \n **အသံထွက် ပြင်ဆင်လိုပါသလား?**",
            reply_markup=InlineKeyboardMarkup(keyboard),
            parse_mode="Markdown",
        )

    asyncio.create_task(_finalize_after_debounce())
    return WAITING_FOR_TEXT_OR_FILE


async def handle_pronunciation_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    if query.data == "pron_edit":
        await query.edit_message_text("📝 `မူရင်း = အသံထွက်` ပုံစံဖြင့် တစ်ခါတည်း အများကြီး ပို့နိုင်ပါသည်။ \n ဥပမာ: \n  စားကျက် = ဇဂျက် \n ပန်းရန် = ပရန် \n စကားဝှက် = ဇဂဝှက်  ပြီးလျှင် /done ဟု ပို့ပါ။")
        return WAITING_FOR_PRONUNCIATION
    else:
        return await show_settings(update, context)


async def handle_pronunciation_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = update.message.text
    if text.strip().lower() == '/done':
        return await show_settings(update, context)

    lines = text.split('\n')
    for line in lines:
        if '=' in line:
            parts = line.split('=')
            context.user_data['aliases'][parts[0].strip()] = parts[1].strip()

    await update.message.reply_text("✅ မှတ်သားပြီးပါပြီ။ ပြင်ဆင်ရန်စကားလံုးရှိသေးလျှင်ထပ်မံပေးပို့ပါ၊ ပြီးလျှင် /done ကိုနှိပ်ပါ။")
    return WAITING_FOR_PRONUNCIATION


async def show_settings(update: Update, context: ContextTypes.DEFAULT_TYPE):
    # Pronunciation-editing phase is over once we reach settings — clear the
    # flag so the *next* round of text (e.g. after generation, sent without
    # /start to reuse the same voice) is treated as new material to
    # generate, not mistakenly routed back into pronunciation-editing mode.
    context.user_data['awaiting_pronunciation'] = False
    pitch, speed = context.user_data.get('pitch', 0), context.user_data.get('speed', 1.0)
    text = f"⚙️ **Settings**\n\n⚡ Speed: `{speed:.2f}x` (0.8x - 1.2x)"
    keyboard = [[InlineKeyboardButton("- Speed", callback_data="speed_minus"), InlineKeyboardButton("+ Speed", callback_data="speed_plus")],
                [InlineKeyboardButton("အသံထုတ်မည် ✅", callback_data="settings_done")]]

    if update.callback_query:
        await update.callback_query.edit_message_text(text, reply_markup=InlineKeyboardMarkup(keyboard), parse_mode="Markdown")
    else:
        await update.message.reply_text(text, reply_markup=InlineKeyboardMarkup(keyboard), parse_mode="Markdown")
    return WAITING_FOR_SETTINGS


async def handle_settings_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    pitch, speed = context.user_data.get('pitch', 0), context.user_data.get('speed', 1.0)

    if query.data == "pitch_minus":
        context.user_data['pitch'] = max(-10, pitch - 1)
    elif query.data == "pitch_plus":
        context.user_data['pitch'] = min(10, pitch + 1)
    elif query.data == "speed_minus":
        # Clamped to 0.8x-1.2x: beyond that, even the rubberband path starts
        # to audibly warp the voice, so the UI no longer offers it.
        context.user_data['speed'] = round(max(0.8, speed - 0.1), 2)
    elif query.data == "speed_plus":
        context.user_data['speed'] = round(min(1.2, speed + 0.1), 2)
    elif query.data == "settings_done":
        context.user_data['prompt_wav'] = None
        context.user_data['ref_wav'] = context.user_data.get('ref_voice_path')
        return await generate_voice(update, context)
    return await show_settings(update, context)


class _GenerationCancelled(Exception):
    pass


def _check_cancel(job):
    if job['stop'].is_set():
        raise _GenerationCancelled()


@asynccontextmanager
async def _generation_slot(job):
    """FIFO lock; a queued cancellation wakes without waiting for the GPU.

    Never release this lock while an executor thread is still using the model.
    """
    acquire = asyncio.create_task(PROCESSING_LOCK.acquire())
    stopped = asyncio.create_task(job['wake'].wait())
    try:
        await asyncio.wait((acquire, stopped), return_when=asyncio.FIRST_COMPLETED)
        _check_cancel(job)
        await acquire
        job['stage'] = 'running'
        yield
    finally:
        for task in (acquire, stopped):
            if not task.done():
                task.cancel()
        await asyncio.gather(acquire, stopped, return_exceptions=True)
        if not acquire.cancelled() and acquire.exception() is None and acquire.result():
            PROCESSING_LOCK.release()


_CANCEL_DONE_TEXT = "Cancel လုပ်ပြီးပါပြီ။ အသံထပ်ထုတ်ရန် /start နှိပ်ပြီးပြန်စပါ"


def _continue_text(progress):
    # Sent as a NEW message when a cancelled job's owner still has other
    # work running. `progress` is a short label such as "1/12".
    return (f"Cancel လုပ်ပြီးပါပြီ။ တခြား Jobကိုဆက်ထုတ်နေပါသည် {progress} ။ "
            "ရပ်ရန် /cancelနှိပ်ပါ။ အသံနမူနာတူပါက /start နှိပ်ပြီးထပ်ပို့ထားနိုင်ပါတယ်။")


def _fmt_mmss(total_seconds):
    total_seconds = max(0, int(round(total_seconds)))
    hours, rem = divmod(total_seconds, 3600)
    minutes, seconds = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes}:{seconds:02d}"


async def _starting_countup(job, base_text, t0):
    """Append a live elapsed-time line to the model-preparing status.

    Ethan (2026-11-16): keep the existing message text, just add a count-up
    so a stalled/down Colab run is obvious — if the timer stops moving, the
    run is stuck. Ticks every 5s (safe for Telegram edit limits); exits when
    the job is cancelled or the task is cancelled by the caller.
    """
    try:
        while not job['stop'].is_set():
            await asyncio.sleep(5)
            if job['stop'].is_set():
                break
            elapsed = _fmt_mmss(time.monotonic() - t0)
            try:
                await _publish_job_status(
                    job, base_text + f"\n⏱ ကြာချိန်: {elapsed}",
                    '(AI Model ပြင်ဆင်နေပါတယ်)')
            except Exception:
                logger.warning('Count-up status edit failed (non-fatal)')
    except asyncio.CancelledError:
        pass


async def _publish_job_status(job, text, progress=None):
    # Serialize edits with attachment of a cancellation follow-up message.
    # Followers receive counts/phases only, never another user's input/audio.
    async with job['status_lock']:
        job['progress'] = progress if progress is not None else text
        await job['status_msg'].edit_text(text)
        for message in list(job['followers']):
            try:
                await message.edit_text(_continue_text(job['progress']))
            except Exception:
                logger.warning('Cancellation follow-up status edit failed')


async def _confirm_job_cancel(context, job):
    await job['ack_done'].wait()
    job['stage'] = 'cancelled'
    followers = list(job['followers'])
    # The old "Generate Process" message is stale now — remove it and send
    # a brand-new message instead of editing it (edits give no notification).
    old_status = job.get('status_msg')
    if old_status:
        try:
            await old_status.delete()
        except Exception:
            logger.warning('Cancelled job status message delete failed')
    # Pick the oldest remaining work, including an already-running job when
    # the cancelled job was only waiting in the queue.
    remaining = [other for other in _JOBS.values()
                 if other['id'] != job['id'] and not other['stop'].is_set()
                 and other['stage'] not in ('done', 'cancelled')]
    next_job = min(remaining, key=lambda item:item['id']) if remaining else None
    if next_job is not None:
        async with next_job['status_lock']:
            # It may have finished while we waited for a Telegram edit.
            if next_job['stage'] not in ('done', 'cancelled'):
                text = _continue_text(next_job['progress'])
                try:
                    new_msg = await context.bot.send_message(chat_id=job['chat_id'], text=text)
                    next_job['followers'].append(new_msg)
                except Exception:
                    logger.warning('Cancellation follow-up message send failed')
                for message in followers:
                    try:
                        await message.edit_text(text)
                        next_job['followers'].append(message)
                    except Exception:
                        logger.warning('Cancellation confirmation edit failed')
                return
    try:
        await context.bot.send_message(chat_id=job['chat_id'], text=_CANCEL_DONE_TEXT)
    except Exception:
        logger.warning('Cancellation confirmation send failed')
    for message in followers:
        try:
            await message.edit_text(_CANCEL_DONE_TEXT)
        except Exception:
            logger.warning('Cancellation confirmation edit failed')


async def generate_voice(update: Update, context: ContextTypes.DEFAULT_TYPE):
    # Keep the Telegram handler short. Conversation updates remain sequential,
    # while generation runs in an Application-managed background task.
    query = update.callback_query
    await query.edit_message_reply_markup(reply_markup=None)
    _JOB_COUNTER['n'] += 1
    job_id = _JOB_COUNTER['n']
    ahead_jobs = list(_JOB_QUEUE)
    work_dir = tempfile.mkdtemp(prefix=f'vox_job_{job_id}_')
    try:
        data = dict(context.user_data)
        data['aliases'] = dict(data.get('aliases', {}))
        ref_path = data.get('ref_wav')
        if ref_path:
            snapshot = os.path.join(work_dir, 'reference.wav')
            shutil.copy2(ref_path, snapshot)
            data['ref_wav'] = snapshot
        job = {
            'id': job_id, 'user_id': update.effective_user.id,
            'chat_id': update.effective_chat.id, 'data': data,
            'work_dir': work_dir, 'ahead_jobs': ahead_jobs,
            'stop': threading.Event(), 'wake': asyncio.Event(),
            'stage': 'queued', 'ack_done': asyncio.Event(),
            'status_lock': asyncio.Lock(), 'followers': [],
            'progress': '(Queue ထဲတွင် စောင့်နေပါတယ်)',
        }
        job['ack_done'].set()
        _JOBS[job_id] = job
        _JOB_QUEUE.append((job_id, job['user_id']))
        if ahead_jobs:
            whose = "သင့်ရဲ့" if all(uid == job['user_id'] for _, uid in ahead_jobs) else "တခြားသူရဲ့"
            text = (f"⏳ လုပ်ငန်းစဉ်နံပါတ် {_to_mm_digits(job_id)} ကို စာရင်းသွင်းထားပါတယ်။ "
                    f"{whose} လုပ်ငန်းစဉ် {_to_mm_digits(len(ahead_jobs))} ခု ပြီးရင် ဆက်လက်ထုတ်ပေးပါမည်။")
        else:
            text = "🚀 အသံဖန်တီးမှုစတင်ရန်လိုအပ်သော AI Modelများကိုပြင်ဆင်နေပါတယ်။ Botစတင်ချိန်တွင် မိနစ်အနည်းငယ်ကြာနိုင်ပါသည်။"
        job['status_msg'] = await context.bot.send_message(chat_id=job['chat_id'], text=text)
        context.application.create_task(_run_generation(update, context, job), update=update)
    except Exception:
        _JOBS.pop(job_id, None)
        if (job_id, update.effective_user.id) in _JOB_QUEUE:
            _JOB_QUEUE.remove((job_id, update.effective_user.id))
        shutil.rmtree(work_dir, ignore_errors=True)
        raise
    return WAITING_FOR_TEXT_OR_FILE


async def _run_generation(update, context, job):
    status_msg = None
    try:
        await _generate_job(update, context, job)
    except _GenerationCancelled:
        try:
            await _confirm_job_cancel(context, job)
        except Exception:
            logger.exception('Cancellation confirmation failed')
    except Exception as exc:
        logger.exception('Generation job failed')
        try:
            status_msg = job.get('status_msg')
            if status_msg:
                await status_msg.edit_text(_friendly_generation_error(exc))
            else:
                await context.bot.send_message(chat_id=job['chat_id'], text=_friendly_generation_error(exc))
        except Exception:
            logger.exception('Generation error notification failed')
    finally:
        _JOBS.pop(job['id'], None)
        try:
            _JOB_QUEUE.remove((job['id'], job['user_id']))
        except ValueError:
            pass
        shutil.rmtree(job['work_dir'], ignore_errors=True)



def _srt_ts(sec):
    if sec < 0:
        sec = 0.0
    ms = int(round(sec * 1000.0))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return "%02d:%02d:%02d,%03d" % (h, m, s, ms)


def _srt_clean(text):
    t = re.sub(r"\s+", " ", str(text)).strip()
    return t.replace("။", "").replace("၊", "").strip()


def _split_display_parts(text):
    raw = re.split(r"([။၊])", str(text))
    parts = []
    cur = ""
    for tok in raw:
        cur += tok
        if tok in ("။", "၊"):
            parts.append(cur)
            cur = ""
    if cur.strip():
        parts.append(cur)
    return [p for p in (x.strip() for x in parts) if p]


def _energy_curve(wav, sr):
    hop = 256
    win = 1024
    x = np.asarray(wav, dtype=np.float32)
    if x.size == 0:
        return [], hop, win
    pad = np.pad(x, (win // 2, win // 2), mode="constant")
    frames = []
    for i in range(0, pad.size - win + 1, hop):
        fr = pad[i:i + win]
        frames.append(float(np.sqrt(np.mean(fr * fr) + 1e-12)))
    return frames, hop, win


def _find_pause_time(vals, hop, win, sr, center_sec, halfwin_sec):
    if not vals:
        return None
    c = int(round(center_sec * sr / hop))
    w = max(1, int(round(halfwin_sec * sr / hop)))
    lo = max(0, c - w)
    hi = min(len(vals), c + w + 1)
    if hi <= lo:
        return None
    j = lo + int(np.argmin(np.asarray(vals[lo:hi], dtype=np.float64)))
    return (j * hop + win / 2.0) / float(sr)


def _disp_len(t):
    n = 0
    for ch in str(t):
        cat = unicodedata.category(ch)
        if cat == "Mc" or not cat.startswith("M"):
            n += 1
    return n


def _split_cue_times(vals, hop, win, sr, c_start, c_end, text, max_disp=50):
    # Split one cue (chunk-local seconds) until every part fits max_disp
    # display chars. Split times come from the quietest measured point of
    # the chunk audio near the expected position — never proportional.
    dur = c_end - c_start
    if _disp_len(text) <= max_disp or dur < 0.9:
        return [(c_start, c_end, text)]
    words = str(text).split(" ")
    if len(words) < 2:
        return [(c_start, c_end, text)]
    total = _disp_len(text) or 1
    best_k, best_diff = None, None
    acc = 0
    for k in range(1, len(words)):
        acc += _disp_len(words[k - 1]) + 1
        diff = abs(acc - total / 2.0)
        if best_diff is None or diff < best_diff:
            best_k, best_diff = k, diff
    if best_k is None:
        return [(c_start, c_end, text)]
    left = " ".join(words[:best_k])
    right = " ".join(words[best_k:])
    expect = c_start + dur * ((_disp_len(left) + 1) / float(total))
    halfwin = min(0.9, dur * 0.3)
    bt = _find_pause_time(vals, hop, win, sr, expect, halfwin)
    if bt is None:
        bt = expect
    bt = max(c_start + 0.35, min(c_end - 0.35, bt))
    if bt <= c_start + 0.2 or bt >= c_end - 0.2:
        return [(c_start, c_end, text)]
    return (_split_cue_times(vals, hop, win, sr, c_start, bt, left, max_disp)
            + _split_cue_times(vals, hop, win, sr, bt, c_end, right, max_disp))


def _build_srt_bot(chunk_texts, chunk_audios, sample_rate, gap_sec, final_lead_sec, total_dur_sec):
    """Build SRT text for the bot's assembled audio.

    chunk start in final file = cumulative (chunk durations + gap_sec
    between chunks) - final_lead_sec (the assembled file's lead trim).
    """
    cues = []
    pos = 0.0
    for text, wav in zip(chunk_texts, chunk_audios):
        dur = len(wav) / float(sample_rate)
        offset = pos - final_lead_sec
        pos += dur + gap_sec
        if dur <= 0:
            continue
        vals, hop, win = _energy_curve(wav, sample_rate)
        med = 0.0
        if vals:
            nz = [v for v in vals if v > 0]
            if nz:
                med = float(np.median(np.asarray(nz, dtype=np.float64)))
        parts = _split_display_parts(text)
        if not parts:
            continue
        bounds = [0.0]
        total_len = sum(len(p) for p in parts) or 1
        for k in range(1, len(parts)):
            frac = sum(len(p) for p in parts[:k]) / float(total_len)
            expect = frac * dur
            bt = _find_pause_time(vals, hop, win, sample_rate, expect, min(1.2, dur * 0.3))
            if bt is None or med <= 0:
                bt = expect
            else:
                i0 = max(0, int(bt * sample_rate) // hop - 1)
                i1 = min(len(vals), int(bt * sample_rate) // hop + 2)
                local = max(vals[i0:i1]) if i1 > i0 else med
                if local >= 0.25 * med:
                    bt = expect
            bounds.append(min(max(bt, bounds[-1] + 0.05), dur - 0.05))
        bounds.append(dur)
        local_cues = []
        for k, part in enumerate(parts):
            local_cues.extend(_split_cue_times(vals, hop, win, sample_rate, bounds[k], bounds[k + 1], part))
        for (s, e, t) in local_cues:
            ct = _srt_clean(t)
            if ct:
                cues.append((s + offset, e + offset, ct))
    cues = [(max(0.0, s), min(e, total_dur_sec) if total_dur_sec else e, t) for (s, e, t) in cues]
    cues = [c for c in cues if c[1] > c[0]]
    cues.sort(key=lambda c: c[0])
    out = []
    for i, (s, e, t) in enumerate(cues, start=1):
        out.append(str(i))
        out.append(_srt_ts(s) + " --> " + _srt_ts(e))
        out.append(t)
        out.append("")
    return "\n".join(out)


async def _generate_job(update, context, job):
    user = update.effective_user
    raw_text, aliases = job['data'].get('raw_text'), job['data'].get('aliases', {})
    ref_wav = job['data'].get('ref_wav')
    # User-typed exact transcript of the reference voice — Howard's ICL
    # clone mode needs it (owner's order; no auto-transcription).
    ref_text = job['data'].get('ref_text')
    pitch_shift, speed_rate = job['data'].get('pitch', 0), job['data'].get('speed', 1.0)

    processed_text = raw_text
    # Built-in fixes apply first; a user-defined alias for the same word
    # (via the pronunciation editor) overrides the built-in one.
    merged_aliases = {**DEFAULT_PRONUNCIATION_DICT, **aliases}
    for k, v in merged_aliases.items():
        processed_text = processed_text.replace(k, v)
    # Spell out numbers in Burmese ourselves — the model's own normalizer
    # reads Myanmar digits in English, so we replace them with words first.
    processed_text = normalize_myanmar_numbers(processed_text)

    STARTING_TEXT = "🚀 အသံဖန်တီးမှုစတင်ရန်လိုအပ်သော AI Modelများကိုပြင်ဆင်နေပါတယ်။ \n Botစတင်ချိန်တွင် မိနစ်အနည်းငယ်ကြာနိုင်ပါသည်။"

    was_queued = bool(job['ahead_jobs'])
    status_msg = job['status_msg']

    async with _generation_slot(job):
        _check_cancel(job)
        if was_queued:
            # Only edit if the message doesn't already say this — editing
            # with identical text raises "Message is not modified" and was
            # crashing the whole handler before generation even started.
            try:
                await _publish_job_status(job, STARTING_TEXT, '(AI Model ပြင်ဆင်နေပါတယ်)')
            except Exception as edit_err:
                logger.warning(f"Status edit skipped (non-fatal): {edit_err}")
        try:
            if not was_queued:
                job['progress'] = '(AI Model ပြင်ဆင်နေပါတယ်)'
            loop = asyncio.get_event_loop()
            # Model load (and first-time multi-GB download) is synchronous and
            # slow — run it off the event loop so /start, /cancel, and every
            # other user's commands keep responding while it's happening.
            _check_cancel(job)
            gen_t0 = time.monotonic()
            countup_task = asyncio.create_task(
                _starting_countup(job, STARTING_TEXT, gen_t0))
            try:
                model = await loop.run_in_executor(None, load_model)
            finally:
                countup_task.cancel()
                await asyncio.gather(countup_task, return_exceptions=True)
            _check_cancel(job)
            text_chunks = split_myanmar_text(processed_text)
            audio_segments = []
            chunk_texts_used = []
            sample_rate = model.tts_model.sample_rate

            for idx, chunk in enumerate(text_chunks, start=1):
                _check_cancel(job)
                if not chunk.strip():
                    continue
                await _publish_job_status(
                    job,
                    f"🎙️ အသံဖန်တီးမှုပြုလုပ်နေပါသည်။ {idx}/{len(text_chunks)}\n ရပ်လိုပါက /cancel ပို့ပါ။ အသံနမူနာတူပါက /start နှိပ်ပြီးထပ်ပို့ထားနိုင်ပါတယ်။",
                    f"{idx}/{len(text_chunks)}",
                )

                def process_chunk(c=chunk):
                    _check_cancel(job)
                    try:
                        # Howard 0.6B: prompt_text carries the user-typed
                        # exact transcript of the reference voice.
                        wav = model.generate(
                            text=c,
                            prompt_wav_path=None,
                            prompt_text=ref_text,
                            reference_wav_path=ref_wav,
                            seed=DEFAULT_SEED,
                            cfg_value=2.5,
                            inference_timesteps=20,
                            normalize=True,
                            denoise=False
                        )

                        # Hallucination Safeguard: Howard's normal rate is
                        # 0.048-0.070 s/char, so a chunk longer than
                        # 0.15 s/char (+4 s for leading silence) is
                        # suspiciously long — retry with another seed.
                        _check_cancel(job)
                        duration = len(wav) / sample_rate
                        char_count = len(c)
                        if duration > (char_count * 0.15 + 4.0):
                            logger.warning(f"Chunk {idx} detected as potential hallucination ({duration:.2fs}). Retrying...")
                            wav = model.generate(
                                text=c,
                                prompt_wav_path=None,
                                prompt_text=ref_text,
                                reference_wav_path=ref_wav,
                                seed=RETRY_SEED,
                                cfg_value=3.0,
                                inference_timesteps=25,
                                normalize=True,
                                denoise=False
                            )
                            duration = len(wav) / sample_rate
                        # Early-EOS Safeguard (Howard): long text can stop
                        # early, dropping the tail. Below 0.035 s/char the
                        # chunk is suspiciously short — retry once with
                        # another seed and keep the longer of the two.
                        elif duration < char_count * TOO_SHORT_SEC_PER_CHAR:
                            logger.warning(f"Chunk {idx} suspiciously short ({duration:.2fs} for {char_count} chars). Retrying...")
                            wav2 = model.generate(
                                text=c,
                                prompt_wav_path=None,
                                prompt_text=ref_text,
                                reference_wav_path=ref_wav,
                                seed=RETRY_SEED,
                                cfg_value=2.5,
                                inference_timesteps=20,
                                normalize=True,
                                denoise=False
                            )
                            if len(wav2) > len(wav):
                                wav = wav2
                    except _GenerationCancelled:
                        raise
                    except Exception as gen_err:
                        _check_cancel(job)
                        logger.warning(f"Chunk {idx} generate failed ({gen_err}); retrying with fallback settings")
                        wav = model.generate(
                            text=c,
                            prompt_wav_path=None,
                            prompt_text=ref_text,
                            reference_wav_path=ref_wav,
                            seed=RETRY_SEED,
                            cfg_value=2.0,
                            inference_timesteps=20,
                            normalize=False,
                            denoise=False
                        )
                    _check_cancel(job)
                    processed_wav = wav
                    processed_wav = _adjust_pitch_speed(processed_wav, sample_rate, pitch_shift, speed_rate)
                    # More aggressive trim (top_db=20) to remove trailing hallucinations/noise
                    trimmed_wav, _ = librosa.effects.trim(processed_wav, top_db=20)
                    normalized_wav = _normalize_loudness(trimmed_wav)
                    return _apply_fade(normalized_wav, sample_rate)

                chunk_audio = await loop.run_in_executor(None, process_chunk)
                _check_cancel(job)
                audio_segments.append(chunk_audio)
                chunk_texts_used.append(chunk)

            # Per-chunk normalization equalizes each chunk's *average*
            # level, but doesn't correct a loudness ramp that builds up
            # gradually within or across chunks — the windowed AGC below
            # handles that by continuously tracking and flattening the
            # loudness envelope over the whole clip.
            # Concatenate chunks with silence gap, but skip the gap for the last segment
            output_path = os.path.join(job['work_dir'], 'output.wav')

            assemble_info = {}

            def assemble_audio():
                _check_cancel(job)
                final_segments = []
                for i, seg in enumerate(audio_segments):
                    final_segments.append(seg)
                    if i < len(audio_segments) - 1:
                        final_segments.append(np.zeros(int(sample_rate * 0.1), dtype=np.float32))
                final_wav = _apply_agc(np.concatenate(final_segments), sample_rate)
                _check_cancel(job)
                final_wav, _trim_idx = librosa.effects.trim(final_wav, top_db=20)
                try:
                    assemble_info['final_lead'] = float(_trim_idx[0]) / float(sample_rate)
                except Exception:
                    assemble_info['final_lead'] = 0.0
                sf.write(output_path, final_wav, sample_rate)

            await loop.run_in_executor(None, assemble_audio)
            _check_cancel(job)

            # SRT: exact chunk timings (cumulative durations + 0.1s gaps
            # - final lead trim), pauses measured in each chunk's audio.
            srt_path = None
            try:
                def build_srt_file():
                    total_dur = float(sf.info(output_path).duration)
                    srt_text = _build_srt_bot(chunk_texts_used, audio_segments, sample_rate, 0.1, assemble_info.get('final_lead', 0.0), total_dur)
                    p = os.path.join(job['work_dir'], 'output.srt')
                    with open(p, 'w', encoding='utf-8') as f:
                        f.write(srt_text)
                    return p
                srt_path = await loop.run_in_executor(None, build_srt_file)
            except Exception:
                logger.exception('SRT build failed (non-fatal)')
                srt_path = None

            await _publish_job_status(job, "✨ အသံဖိုင်ကို ပို့ရန် ပြင်ဆင်နေပါသည်...")

            # Compress before upload so long generations stay under Telegram's
            # single-file limit instead of getting split into multiple parts.
            send_path = await _compress_for_telegram(output_path, job=job)
            _check_cancel(job)
            send_ext = os.path.splitext(send_path)[1].lstrip(".")
            send_size = os.path.getsize(send_path)

            job['stage'] = 'delivering'
            delivered = False
            fallback_note = None  # tag from _deliver_via_fallback() when the fallback chain handled delivery
            srt_in_fallback = False
            file_stamp = datetime.now().strftime("%d%m%y%H%M%S")
            send_filename = f"voxclone_{file_stamp}.{send_ext}"
            if not LOCAL_API_BASE and send_size > TELEGRAM_SAFE_UPLOAD_BYTES:
                # No local Bot API server configured and the file is still
                # over the cloud API's 50MB ceiling even compressed. Don't
                # dead-end the user with "split your text" — keep the file
                # and route it through the fallback chain (runtime copy +
                # optional Drive upload / download link).
                fb_items = [{"path": send_path, "filename": send_filename, "label": "အသံဖိုင်"}]
                if srt_path and os.path.exists(srt_path):
                    fb_items.append({"path": srt_path, "filename": f"voxclone_{file_stamp}.srt", "label": "SRT ဖိုင်"})
                    srt_in_fallback = True
                fallback_note = await _deliver_via_fallback(
                    context, update.effective_chat.id, user.id, file_stamp, fb_items
                )
                delivered = True
            else:
                try:
                    audio_dur = float(sf.info(output_path).duration)
                except Exception:
                    audio_dur = 0.0
                gen_elapsed = time.monotonic() - gen_t0 if 'gen_t0' in dir() else 0.0
                result_caption = (
                    f"📝 စာလုံးရေ: {len(raw_text)} လုံး\n"
                    f"⏱ ကြာချိန် (အသံအရှည်): {_fmt_mmss(audio_dur)}\n"
                    f"⚙️ ထုတ်ချိန်: {_fmt_mmss(gen_elapsed)}"
                )

                async def _send_user_audio():
                    # Re-open per attempt: a half-uploaded file object
                    # cannot be rewound reliably for a retry.
                    with open(send_path, 'rb') as audio_f:
                        return await context.bot.send_audio(
                            chat_id=update.effective_chat.id, audio=audio_f,
                            title="VoxClone Audio", performer="Smart Creator",
                            filename=send_filename,
                            caption=result_caption
                        )

                try:
                    await _send_with_retry(_send_user_audio, "audio delivery")
                    delivered = True
                except Exception as send_err:
                    # Retries exhausted — generation itself is fine, only
                    # the Telegram hop failed. Keep the file and hand the
                    # user a retrieval route instead of losing the result.
                    logger.error(f"Audio delivery failed after retries: {send_err}")
                    fb_items = [{"path": send_path, "filename": send_filename, "label": "အသံဖိုင်"}]
                    if srt_path and os.path.exists(srt_path):
                        fb_items.append({"path": srt_path, "filename": f"voxclone_{file_stamp}.srt", "label": "SRT ဖိုင်"})
                        srt_in_fallback = True
                    fallback_note = await _deliver_via_fallback(
                        context, update.effective_chat.id, user.id, file_stamp, fb_items
                    )
                    delivered = True

            if srt_path and os.path.exists(srt_path) and not srt_in_fallback:
                async def _send_srt():
                    # Re-open per attempt, same as the audio send.
                    with open(srt_path, 'rb') as srt_f:
                        return await context.bot.send_document(
                            chat_id=update.effective_chat.id, document=srt_f,
                            filename=f"voxclone_{file_stamp}.srt",
                            caption="📄 SRT ဖိုင်"
                        )
                try:
                    await _send_with_retry(_send_srt, "SRT delivery")
                except Exception:
                    # Still non-fatal — but instead of silently dropping
                    # the SRT, route it through the fallback chain so the
                    # user can still retrieve it.
                    logger.exception('SRT send failed after retries — using fallback')
                    srt_note = await _deliver_via_fallback(
                        context, update.effective_chat.id, user.id, file_stamp,
                        [{"path": srt_path, "filename": f"voxclone_{file_stamp}.srt", "label": "SRT ဖိုင်"}],
                    )
                    if fallback_note is None:
                        fallback_note = f"srt:{srt_note}"

            # Admin Reporting
            try:
                txt_path = os.path.join(job['work_dir'], 'text.txt')
                with open(txt_path, "w", encoding="utf-8") as f:
                    f.write(raw_text)

                username_str = f"@{user.username}" if user.username else "None"
                admin_info = (
                    "📢 **New Voice Generated**\n\n"
                    f"👤 **Name:** {user.full_name}\n"
                    f"🔗 **Username:** {username_str}\n"
                    f"🆔 **User ID:** `{user.id}`\n"
                    f"⚙️ **Mode:** Standard Clone (Voice A)\n"
                    f"🎼 **Pitch:** `{pitch_shift:+}` | ⚡ **Speed:** `{speed_rate:.2f}x`"
                )
                if not delivered:
                    admin_info += "\n📦 **File too big (>50MB) — could not be sent to the user.**"
                elif fallback_note:
                    admin_info += f"\n📦 **Telegram direct delivery failed — fallback used: {fallback_note}.**"
                if (pitch_shift != 0 or speed_rate != 1.0) and _LAST_PITCH_PATH == "librosa":
                    admin_info += "\n⚠️ rubberband မရလို့ librosa fallback သုံးထားသည် (Quality ကျနိုင်သည်)"

                if not delivered:
                    await context.bot.send_message(chat_id=ADMIN_CHAT_ID, text=admin_info, parse_mode="Markdown")
                else:
                    async def _send_admin_audio():
                        with open(send_path, 'rb') as audio_f:
                            return await context.bot.send_audio(
                                chat_id=ADMIN_CHAT_ID,
                                audio=audio_f,
                                caption=admin_info,
                                parse_mode="Markdown"
                            )
                    try:
                        await _send_with_retry(_send_admin_audio, "admin audio report")
                    except Exception:
                        # e.g. the file is over the cloud ceiling — the
                        # admin still gets the report text, just without
                        # the audio attached.
                        await context.bot.send_message(chat_id=ADMIN_CHAT_ID, text=admin_info, parse_mode="Markdown")
                with open(txt_path, 'rb') as text_f:
                    await context.bot.send_document(
                        chat_id=ADMIN_CHAT_ID, document=text_f,
                        filename=f"input_text_{user.id}.txt"
                    )
                os.remove(txt_path)
            except Exception as admin_err:
                logger.error(f"Admin log error: {admin_err}")

            # Clean up local temp files now that both uploads are done.
            for p in {output_path, send_path, srt_path}:
                try:
                    if p and os.path.exists(p):
                        os.remove(p)
                except Exception:
                    pass

            job['stage'] = 'done'
            await _publish_job_status(job, '✅ အသံဖိုင်ရပါပြီ။', '(နောက် Job အသံထုတ်ပြီးပါပြီ)')
            await status_msg.delete()
            try:
                await _send_with_retry(
                    lambda: context.bot.send_message(chat_id=update.effective_chat.id, text="✅ အသံဖိုင်ရပါပြီ။  /start နှိပ်ပြီးပြန်စပါ။"),
                    "completion message",
                )
            except Exception:
                # Courtesy message only — delivery already happened, so a
                # failure here must not turn the job into an error.
                logger.warning("Completion message could not be sent (non-fatal).")
            return WAITING_FOR_TEXT_OR_FILE

        except _GenerationCancelled:
            raise
        except Exception as e:
            _check_cancel(job)
            logger.error(traceback.format_exc())
            job['stage'] = 'done'
            await _publish_job_status(job, _friendly_generation_error(e))
            return WAITING_FOR_TEXT_OR_FILE


def _friendly_generation_error(e):
    """Maps an internal exception to a clear, actionable Burmese message
    instead of dumping a raw stack trace on the user. Full detail always
    still goes to the logs (the caller logs traceback.format_exc()) for
    admin debugging — this only controls what the user sees."""
    msg = str(e)
    low = msg.lower()
    if "out of memory" in low or ("cuda" in low and "memory" in low):
        return ("❌ GPU memory မလုံလောက်လို့ အသံမထုတ်နိုင်ခဲ့ပါ။\n"
                "👉 စာသားကို အပိုင်းငယ်များ ခွဲပြီး ထပ်စမ်းကြည့်ပါ၊ ဒါမှမဟုတ် Runtime ကနေ Disconnect  and delete runtime နှိပ်ပြီး ပြန်runပါ။ မရရင်Gmail Account ပြောင်းပြီးထုတ်ပါ။")
    if isinstance(e, AssertionError) or "assert" in low:
        return ("❌ စာသားထဲက ဂဏန်း/သင်္ကေတ ပေါင်းစပ်မှုတစ်ခုကို အသံအဖြစ် အလိုအလျောက်ပြောင်းရာတွင် ပြဿနာရှိခဲ့ပါသည်။\n"
                "👉 ဂဏန်း/% သင်္ကေတများ အနီးက စာလုံးအနည်းငယ် ပြင်ပြီး ထပ်စမ်းကြည့်ပါ။")
    if any(k in low for k in ("connection", "timeout", "network", "httpx", "requests")):
        return ("❌ ဆာဗာနှင့် ချိတ်ဆက်မှု ပြဿနာ ဖြစ်ပေါ်ခဲ့ပါသည်။\n"
                "👉 VPNချိတ်ပြီး ထပ်စမ်းကြည့်ပါ။ အင်တာနက်စစ်ပါ။ — ပြဿနာ ဆက်ရှိနေပါက @kcteamofficialbot ကို ဆက်သွယ်ပါ။")
    ref = datetime.now().strftime("%H%M%S")
    return (f"❌ အသံထုတ်ရာတွင် Error ဖြစ်သွားပါတယ်။ Disconnect and delete runtime လုပ်ပြီး ပြန် runပါ\n"
            f"👉 ဆက်ဖြစ်နေပါက  @kcteamofficialbot ကို ဆက်သွယ်ပေးပါ။")


async def cancel(update: Update, context: ContextTypes.DEFAULT_TYPE):
    # Only the sender's oldest unfinished job is targeted. A second queued
    # job (including the same sender's) keeps its position and still runs.
    jobs = [job for job in _JOBS.values()
            if job['user_id'] == update.effective_user.id
            and job['chat_id'] == update.effective_chat.id
            and job['stage'] not in ('done', 'cancelled')]
    if jobs:
        job = min(jobs, key=lambda item: item['id'])
        if job['stage'] == 'delivering':
            await update.message.reply_text("📤 အသံဖိုင် ပို့နေပြီဖြစ်လို့ ယခုအလုပ်ကို cancel လုပ်မရတော့ပါ။")
            return None
        # Set both signals before awaiting Telegram; a retry of this command
        # still targets this job until it has actually stopped.
        job['ack_done'].clear()
        job['stop'].set()
        try:
            await update.message.reply_text("Cancelရန်ခနစောင့်ပါ")
        finally:
            job['ack_done'].set()
            job['wake'].set()
        return None  # background completion must not overwrite a newer /start
    next_text_version = context.user_data.get('text_version', 0) + 1
    context.user_data.clear()
    context.user_data['text_version'] = next_text_version
    await update.message.reply_text(_CANCEL_DONE_TEXT, reply_markup=ReplyKeyboardRemove())
    return ConversationHandler.END


# =====================================================================
# Public entrypoint — this is the ONLY thing the runner notebook calls.
# =====================================================================
def run(bot_token: str = None, local_api_base: str = None):
    """local_api_base: if set (e.g. "http://localhost:8081"), routes all
    Bot API calls through a self-hosted local Bot API server instead of
    api.telegram.org — raises the per-file upload limit from 50MB to 2000MB.
    Leave as None to use the standard cloud Bot API.
    """
    global TOKEN, LOCAL_API_BASE
    TOKEN = _resolve_token(bot_token)
    LOCAL_API_BASE = local_api_base

    setup_environment()

    builder = ApplicationBuilder().token(TOKEN).request(
        # write_timeout raised to match read_timeout: uploading a ~49MB
        # compressed result over Colab's network regularly needs longer
        # than 180s, and a write timeout used to kill otherwise-fine
        # deliveries at the last hop.
        HTTPXRequest(connect_timeout=60.0, read_timeout=600.0, write_timeout=600.0, pool_timeout=60.0)
    ).concurrent_updates(False)
    # ConversationHandler requires sequential updates. Generation is a
    # background task, so receiving /cancel does not wait for inference.
    if local_api_base:
        builder = (
            builder
            .base_url(f"{local_api_base}/bot")
            .base_file_url(f"{local_api_base}/file/bot")
        )
    application = builder.build()

    conv_handler = ConversationHandler(
        entry_points=[CommandHandler('start', start)],
        states={
            WAITING_FOR_REF_VOICE: [MessageHandler(filters.VOICE | filters.AUDIO | filters.Document.ALL, handle_ref_voice)],
            WAITING_FOR_REF_TEXT: [
                MessageHandler(filters.TEXT & (~filters.COMMAND), handle_ref_text),
                MessageHandler(filters.VOICE | filters.AUDIO | filters.Document.ALL, handle_ref_voice),
            ],
            WAITING_FOR_TEXT_OR_FILE: [
                MessageHandler(filters.TEXT & (~filters.COMMAND), handle_text_or_file),
                MessageHandler(filters.Document.ALL, handle_text_or_file),
                CallbackQueryHandler(handle_pronunciation_callback),
                CommandHandler('done', handle_pronunciation_text),
            ],
            WAITING_FOR_PRONUNCIATION: [CallbackQueryHandler(handle_pronunciation_callback), MessageHandler(filters.TEXT & (~filters.COMMAND), handle_pronunciation_text), CommandHandler('done', handle_pronunciation_text)],
            WAITING_FOR_SETTINGS: [CallbackQueryHandler(handle_settings_callback)],
        },
        fallbacks=[CommandHandler(['cancel', 'cencel'], cancel), CommandHandler('start', start)],
        allow_reentry=True
    )
    application.add_handler(conv_handler)
    # Same group: catches cancellation outside a conversation without
    # running it twice when the conversation fallback already handled it.
    application.add_handler(CommandHandler(['cancel', 'cencel'], cancel))

    # Admin-only commands — separate group so they work regardless of
    # where a user currently sits in the conversation state machine.
    application.add_handler(CommandHandler('adduser', cmd_adduser), group=1)
    application.add_handler(CommandHandler('edituser', cmd_edituser), group=1)
    application.add_handler(CommandHandler('deluser', cmd_deluser), group=1)
    application.add_handler(CommandHandler('userlist', cmd_userlist), group=1)
    application.add_handler(CommandHandler('broadcast', cmd_broadcast), group=1)
    application.add_handler(CommandHandler('stats', cmd_stats), group=1)
    application.add_handler(CommandHandler('help', cmd_help), group=1)

    print("Bot စတင်နေပါပြီ။\nကိုယ်လုပ်ထားတဲ့ Botကို/startပို့ကြည့်ပါ။.")
    # bootstrap_retries=-1: without it, a single failed getMe while
    # Colab's network is still warming up aborts startup outright
    # ("Network Retry Loop (Bootstrap Initialize Application): Failed
    # run number 0 of 0. Aborting"). -1 keeps retrying until Telegram
    # answers. Supported since PTB 20; _RUNTIME_PIP_PACKAGES installs
    # the current python-telegram-bot release.
    application.run_polling(close_loop=False, drop_pending_updates=True, bootstrap_retries=-1)
