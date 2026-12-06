#!/usr/bin/env bash
# Cluster images may omit both tools. Keep package-manager libraries separate
# from Conda; the benchmark requires trusted binaries at these exact paths.
set -Eeuo pipefail
if [[ "${DRY_RUN:-0}" != 0 ]]; then
  echo '[smoke] dry run: skipped host dependency installation and namespace probe'
  exit 0
fi

frozen=0
[[ -n "${DCI_RUNTIME_CONFIG:-}" ]] && frozen=1
missing=()
[[ -x /usr/bin/bwrap ]] || missing+=(bubblewrap)
if (( ! frozen )); then
  [[ -x /usr/bin/rg ]] || missing+=(ripgrep)
fi
apt_install_with_options() {
  local extra_opts=("$@")
  "${elevate[@]}" env -u LD_LIBRARY_PATH -u LD_PRELOAD \
    apt-get update -o Acquire::Retries=3 -o Acquire::http::Timeout=30 -o Acquire::https::Timeout=30 ${extra_opts[@]+"${extra_opts[@]}"}
  "${elevate[@]}" env -u LD_LIBRARY_PATH -u LD_PRELOAD DEBIAN_FRONTEND=noninteractive \
    apt-get install -y --no-install-recommends -o DPkg::Lock::Timeout=180 \
    -o Acquire::Retries=3 -o Acquire::http::Timeout=30 -o Acquire::https::Timeout=30 ${extra_opts[@]+"${extra_opts[@]}"} "${missing[@]}"
}

apt_install_from_mirror() {
  local mirror_url="$1"
  local os_release="${DCI_OS_RELEASE_FILE:-/etc/os-release}"
  [[ -r "$os_release" ]] || return 1
  local id="" codename=""
  id="$(. "$os_release" && printf '%s' "${ID:-}")"
  codename="$(. "$os_release" && printf '%s' "${VERSION_CODENAME:-}")"
  [[ "$id" == ubuntu && -n "$codename" ]] || return 1
  local tmp_list rc=0
  tmp_list="$(mktemp)"
  cat > "$tmp_list" <<EOF
deb $mirror_url $codename main restricted universe multiverse
deb $mirror_url $codename-updates main restricted universe multiverse
deb $mirror_url $codename-security main restricted universe multiverse
EOF
  apt_install_with_options -o "Dir::Etc::sourcelist=$tmp_list" -o Dir::Etc::sourceparts=- || rc=$?
  rm -f "$tmp_list"
  return "$rc"
}

if (( ${#missing[@]} )); then
  echo "[smoke] Installing missing system dependencies: ${missing[*]}"
  if [[ "$(id -u)" == 0 ]]; then
    elevate=()
  elif command -v sudo >/dev/null && sudo -n true 2>/dev/null; then
    elevate=(sudo -n)
  else
    echo '[smoke] Missing bubblewrap/ripgrep and no root or passwordless sudo; request a cluster image with these system packages.' >&2
    exit 2
  fi
  if [[ "${#missing[@]}" == 1 && "${missing[0]}" == bubblewrap && -n "${DCI_BWRAP_DEB:-}" ]]; then
    [[ -r "$DCI_BWRAP_DEB" ]] || { echo "[smoke] DCI_BWRAP_DEB is not readable: $DCI_BWRAP_DEB" >&2; exit 2; }
    command -v dpkg >/dev/null || { echo '[smoke] dpkg is required to install DCI_BWRAP_DEB.' >&2; exit 2; }
    "${elevate[@]}" env -u LD_LIBRARY_PATH -u LD_PRELOAD dpkg -i "$DCI_BWRAP_DEB"
  elif command -v apt-get >/dev/null; then
    if [[ -n "${DCI_APT_MIRROR:-}" ]]; then
      apt_install_from_mirror "$DCI_APT_MIRROR"
    else
      rc=0
      apt_install_with_options || rc=$?
      if (( rc != 0 )); then
        recovered=0
        for mirror_url in http://mirrors.aliyun.com/ubuntu http://mirrors.tuna.tsinghua.edu.cn/ubuntu; do
          echo "[smoke] Default apt-get failed (exit $rc); retrying with mirror $mirror_url" >&2
          if apt_install_from_mirror "$mirror_url"; then
            recovered=1
            break
          fi
        done
        if (( ! recovered )); then
          exit "$rc"
        fi
      fi
    fi
  elif command -v dnf >/dev/null; then
    "${elevate[@]}" env -u LD_LIBRARY_PATH -u LD_PRELOAD dnf install -y "${missing[@]}"
  elif command -v yum >/dev/null; then
    "${elevate[@]}" env -u LD_LIBRARY_PATH -u LD_PRELOAD yum install -y "${missing[@]}"
  else
    echo '[smoke] No supported system package manager (apt-get/dnf/yum).' >&2
    exit 2
  fi
fi
executables=(/usr/bin/bwrap)
(( frozen )) || executables+=(/usr/bin/rg)
for executable in "${executables[@]}"; do
  [[ -x "$executable" ]] || { echo "[smoke] Required executable unavailable after install: $executable" >&2; exit 2; }
  env -u LD_LIBRARY_PATH -u LD_PRELOAD "$executable" --version
done
# Detect container-policy failures before model loading. Full Pi isolation and
# Inspect bridge acceptance still run in the Python preflight afterwards.
if ! env -u LD_LIBRARY_PATH -u LD_PRELOAD /usr/bin/bwrap \
    --unshare-user --uid 65534 --gid 65534 --unshare-pid --unshare-net \
    --unshare-ipc --unshare-uts --cap-drop ALL --ro-bind / / \
    --die-with-parent --new-session /bin/true; then
  echo '[smoke] bubblewrap is installed, but the container denied namespace creation. Enable the cluster container namespace/security permissions; GPU/model loading has not started.' >&2
  exit 2
fi
