#!/usr/bin/env bash
# Skrip idempoten untuk membuat swapfile 4 GB pada VPS Ubuntu/Debian (menunjang VPS 2 GB RAM).
# Pemakaian: sudo bash deploy/scripts/setup_swap.sh [SIZE_GB]
set -euo pipefail

SIZE_GB="${1:-4}"
SWAP_FILE="/swapfile"

if [[ "$(id -u)" -ne 0 ]]; then
  echo "Galat: jalankan skrip ini dengan hak root (sudo bash $0)." >&2
  exit 1
fi

if ! [[ "${SIZE_GB}" =~ ^[1-9][0-9]*$ ]]; then
  echo "Galat: parameter ukuran harus bilangan bulat positif dalam GB (contoh: 4)." >&2
  exit 1
fi

echo "=== Memeriksa status swap saat ini ==="
swapon --show || true
free -h

if swapon --show=NAME --noheadings | grep -qx "${SWAP_FILE}"; then
  echo "Swapfile ${SWAP_FILE} sudah aktif. Tidak membuat ulang."
else
  if [[ ! -f "${SWAP_FILE}" ]]; then
    echo "=== Membuat ${SWAP_FILE} berukuran ${SIZE_GB}G ==="
    if command -v fallocate >/dev/null 2>&1; then
      fallocate -l "${SIZE_GB}G" "${SWAP_FILE}" || dd if=/dev/zero of="${SWAP_FILE}" bs=1M count="$((SIZE_GB * 1024))" status=progress
    else
      dd if=/dev/zero of="${SWAP_FILE}" bs=1M count="$((SIZE_GB * 1024))" status=progress
    fi
  fi

  chmod 600 "${SWAP_FILE}"
  mkswap "${SWAP_FILE}"
  swapon "${SWAP_FILE}"
fi

if ! grep -qE "^${SWAP_FILE}[[:space:]]+none[[:space:]]+swap" /etc/fstab; then
  echo "=== Menambahkan entri persisten ke /etc/fstab ==="
  echo "${SWAP_FILE} none swap sw 0 0" >> /etc/fstab
fi

echo "=== Menyetel parameter kernel swappiness & vfs_cache_pressure ==="
cat > /etc/sysctl.d/99-irtdss-swap.conf <<'EOF'
vm.swappiness=20
vm.vfs_cache_pressure=50
EOF
sysctl -p /etc/sysctl.d/99-irtdss-swap.conf

echo "=== Status akhir memori & swap ==="
swapon --show
free -h
