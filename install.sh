#!/usr/bin/env bash
# qwen4 installer for Linux x64.
#
#   curl -fsSL https://raw.githubusercontent.com/leviaai/qwen4-laptop/main/install.sh | bash
#
# 1. checks the CPU (AVX2 + FMA + F16C), RAM (8 GB+), free disk and whether the disk is an SSD
# 2. downloads the engine binary and repack tools from GitHub Releases, SHA-256 checked
# 3. gets the model: the packed folder from Hugging Face if QWEN4_MODEL_REPO names one, otherwise the
#    Unsloth UD-Q4_K_M GGUF (resumable, SHA-256 checked) repacked locally with tools/repack.py
# 4. runs `qwen4 doctor` and prints the command to start chatting
#
# Environment:
#   QWEN4_HOME        install folder (default ~/.qwen4): bin/qwen4, model/
#   QWEN4_VERSION     release tag (default v0.9.1-linux)
#   QWEN4_REPO        GitHub repo (default leviaai/qwen4-laptop)
#   QWEN4_BIN         use this local binary instead of downloading one
#   QWEN4_MODEL_REPO  Hugging Face repo holding a packed model folder (skips the repack)
#   QWEN4_KEEP_GGUF=1 keep the downloaded GGUF after repacking (same as --keep-gguf)
#
# Options (curl ... | bash -s -- --keep-gguf):  --keep-gguf  keep the GGUF after a successful repack
set -euo pipefail
for arg in "$@"; do
  case "$arg" in
    --keep-gguf) QWEN4_KEEP_GGUF=1 ;;
    -h|--help) sed -n '2,24p' "$0" 2>/dev/null || true; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 1 ;;
  esac
done

QWEN4_HOME=${QWEN4_HOME:-$HOME/.qwen4}
VERSION=${QWEN4_VERSION:-v0.9.1-linux}
REPO=${QWEN4_REPO:-leviaai/qwen4-laptop}
GGUF_REPO=unsloth/Qwen4-35B-A3B-GGUF
# the Hugging Face commit the checksums below belong to: downloading from this commit instead of main
# keeps installs working when Unsloth re-uploads the files
GGUF_REV=3260a77d6f04ad2a5b227b1915b6a1d148140fad
GGUF_DIR=UD-Q4_K_M
GGUF1=Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
GGUF2=Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf
GGUF1_SHA=d37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433
GGUF2_SHA=419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4

say()  { printf '\033[1m%s\033[0m\n' "$*"; }
warn() { printf 'warning: %s\n' "$*" >&2; }
die()  { printf 'error: %s\n' "$*" >&2; exit 1; }

# ------------------------------------------------------------------ 1. machine checks
say "Checking this machine"
[ "$(uname -s)" = Linux ] || die "this installer is for Linux; on Windows use install.ps1 (see the README)"
[ "$(uname -m)" = x86_64 ] || die "qwen4 needs an x86-64 CPU (found $(uname -m))"
flags=$(grep -m1 '^flags' /proc/cpuinfo || true)
for f in avx2 fma f16c; do
  grep -qw "$f" <<<"$flags" || die "this CPU lacks $f. qwen4 needs AVX2 + FMA (Intel Haswell 2013+, AMD Zen 2017+)"
done
echo "  CPU   $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ //')  (AVX2 + FMA ok)"

mem_kb=$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)
mem_gb=$((mem_kb / 1024 / 1024))
echo "  RAM   ${mem_gb} GB"
[ "$mem_kb" -ge $((7500 * 1024)) ] || die "qwen4 needs at least 8 GB of RAM"

mkdir -p "$QWEN4_HOME/bin" "$QWEN4_HOME/model"
free_gb=$(df -Pk "$QWEN4_HOME" | awk 'NR==2 {print int($4 / 1024 / 1024)}')
# peak use: packed download ~35 GB; repack path: 36 GB GGUF + 35 GB packed before the GGUF is deleted
need_gb=$([ -n "${QWEN4_MODEL_REPO:-}" ] && echo 40 || echo 75)
[ -n "${QWEN4_MODEL_REPO:-}" ] || [ "${QWEN4_KEEP_GGUF:-0}" != 1 ] || need_gb=75
have_model=$([ -f "$QWEN4_HOME/model/manifest.json" ] && echo 1 || echo 0)
echo "  Disk  ${free_gb} GB free at $QWEN4_HOME"
if [ "$have_model" = 0 ] && [ "$free_gb" -lt "$need_gb" ]; then
  if [ -z "${QWEN4_MODEL_REPO:-}" ]; then
    die "need ~${need_gb} GB free: the 36 GB GGUF download plus the 35 GB packed model (the GGUF is deleted afterwards). Set QWEN4_HOME to a bigger drive."
  fi
  die "need ~${need_gb} GB free for the model. Set QWEN4_HOME to a bigger drive."
fi

# the physical disks under QWEN4_HOME: lsblk -s walks down through LUKS, LVM and RAID (dm-*, md*)
dev=$(df -P "$QWEN4_HOME" | awk 'NR==2 {print $1}')
rota=$(lsblk -snro TYPE,ROTA "$dev" 2>/dev/null | awk '$1 == "disk" {print $2}' | sort -u | tr '\n' ' ' || true)
case "$rota" in
  "1 ")
    # virtual disks (WSL, many cloud VMs) report "rotational" even on an SSD: there, doctor decides
    if grep -qw hypervisor <<<"$flags"; then
      warn "$dev reports a spinning disk, as virtual machines often do for SSDs too; qwen4 doctor measures its real speed at the end"
    else
      die "$QWEN4_HOME is on a hard disk. qwen4 streams the model from storage and needs an SSD"
    fi ;;
  "") warn "could not tell whether $dev is an SSD; qwen4 doctor measures its speed at the end" ;;
esac

# ------------------------------------------------------------------ 2. engine binary and repack tools
BIN="$QWEN4_HOME/bin/qwen4"
SRC="$QWEN4_HOME/src"
mkdir -p "$SRC"
here=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" 2>/dev/null && pwd || true)
ASSETS=(qwen4-linux-x64 repack.py gguflib.py SHA256SUMS)
say "Downloading qwen4 $VERSION"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
base="https://github.com/$REPO/releases/download/$VERSION"
got=1
for a in "${ASSETS[@]}"; do curl -fsSL --retry 3 -o "$tmp/$a" "$base/$a" 2>/dev/null || { got=0; break; }; done
if [ $got = 0 ] && command -v gh >/dev/null; then
  echo "  not public (private repo?): trying the GitHub CLI login"
  # private repo: gh uses the user's GitHub login
  pats=(); for a in "${ASSETS[@]}"; do pats+=(-p "$a"); done
  gh release download "$VERSION" -R "$REPO" -D "$tmp" --clobber "${pats[@]}" 2>/dev/null && got=1
fi
if [ $got = 1 ]; then
  (cd "$tmp" && sha256sum -c --quiet SHA256SUMS) || die "download checksum mismatch"
  install -m 644 "$tmp/repack.py" "$tmp/gguflib.py" "$SRC/"
  [ -n "${QWEN4_BIN:-}" ] || install -m 755 "$tmp/qwen4-linux-x64" "$BIN"
elif [ -n "$here" ] && [ -f "$here/tools/repack.py" ]; then
  echo "  release $VERSION not reachable; using the tools in $here"
  install -m 644 "$here/tools/repack.py" "$here/tools/gguflib.py" "$SRC/"
  [ -n "${QWEN4_BIN:-}" ] || die "no engine binary: set QWEN4_BIN or build one with make release"
else
  die "could not download qwen4 $VERSION from $base (if the repo is private, run 'gh auth login' first)"
fi
[ -z "${QWEN4_BIN:-}" ] || install -m 755 "$QWEN4_BIN" "$BIN"
echo "  installed $BIN"

# ------------------------------------------------------------------ 3. model
MODEL="$QWEN4_HOME/model"
if [ "$have_model" = 1 ]; then
  say "Model already installed at $MODEL"
elif [ -n "${QWEN4_MODEL_REPO:-}" ]; then
  say "Downloading the packed model from $QWEN4_MODEL_REPO (~35 GB, resumable)"
  url="https://huggingface.co/$QWEN4_MODEL_REPO/resolve/main"
  for f in manifest.json tokenizer.bin chat_template.jinja backbone.bin ngram.bin experts.bin; do
    curl -fL -C - --retry 10 --retry-delay 5 -o "$MODEL/$f.part" "$url/$f"
    mv "$MODEL/$f.part" "$MODEL/$f"
  done
  say "Verifying checksums"
  command -v python3 >/dev/null || die "python3 is needed to verify the model"
  python3 - "$MODEL" <<'EOF'
import hashlib, json, os, sys
d = sys.argv[1]
m = json.load(open(os.path.join(d, "manifest.json")))
for name, info in m["files"].items():
    want = info.get("sha256")
    if not want:
        continue
    h = hashlib.sha256()
    with open(os.path.join(d, name), "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    if h.hexdigest() != want:
        sys.exit(f"checksum mismatch: {name} (delete it and run the installer again)")
    print("  ok", name)
EOF
else
  command -v python3 >/dev/null || die "python3 is needed to repack the model (apt install python3)"
  GG="$QWEN4_HOME/gguf"
  mkdir -p "$GG"
  say "Downloading Qwen4-35B-A3B $GGUF_DIR from $GGUF_REPO (~36 GB, resumable)"
  for f in "$GGUF1:$GGUF1_SHA" "$GGUF2:$GGUF2_SHA"; do
    name=${f%%:*}; sha=${f##*:}
    if [ ! -f "$GG/$name" ]; then
      curl -fL -C - --retry 10 --retry-delay 5 -o "$GG/$name.part" \
        "https://huggingface.co/$GGUF_REPO/resolve/$GGUF_REV/$GGUF_DIR/$name"
      mv "$GG/$name.part" "$GG/$name"
    fi
    echo "  checking $name"
    echo "$sha  $GG/$name" | sha256sum -c --quiet - || { rm -f "$GG/$name"; die "$name is corrupt and was deleted; run the installer again"; }
  done
  say "Repacking for qwen4 (15 minutes or more on a laptop SSD: ~35 GB is read, written and hashed)"
  rm -rf "$MODEL.tmp"
  python3 "$SRC/repack.py" "$GG/$GGUF1" "$GG/$GGUF2" "$MODEL.tmp" || die "repack failed; the GGUF is kept in $GG"
  rm -rf "$MODEL" && mv "$MODEL.tmp" "$MODEL"
  # only after the checksums and the repack succeeded
  if [ "${QWEN4_KEEP_GGUF:-0}" = 1 ]; then echo "  kept the GGUF in $GG"; else rm -rf "$GG"; echo "  deleted the downloaded GGUF"; fi
fi

# ------------------------------------------------------------------ 4. check and finish
say "Checking the installation"
"$BIN" doctor -m "$MODEL" || die "qwen4 doctor reported a problem (see above)"

case ":$PATH:" in
  *":$QWEN4_HOME/bin:"*) run=qwen4 ;;
  *) run="$BIN"; echo; echo "Tip: add it to your PATH:  echo 'export PATH=\"$QWEN4_HOME/bin:\$PATH\"' >> ~/.bashrc" ;;
esac
echo
say "Done. Start chatting with:"
echo "  $run chat"
