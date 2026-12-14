#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PPTX="${1:-$HERE/specdec-poster.pptx}"
PDF="${2:-$HERE/specdec-poster.pdf}"

if command -v soffice >/dev/null 2>&1; then
  soffice --headless --convert-to pdf --outdir "$(dirname "$PDF")" "$PPTX"
  echo "wrote $PDF"
elif command -v libreoffice >/dev/null 2>&1; then
  libreoffice --headless --convert-to pdf --outdir "$(dirname "$PDF")" "$PPTX"
  echo "wrote $PDF"
else
  echo "No LibreOffice found. Install libreoffice, or run poster/export.ps1 on Windows." >&2
  exit 1
fi

if command -v pdftoppm >/dev/null 2>&1; then
  pdftoppm -png -r 100 -singlefile "$PDF" "$HERE/specdec-poster-preview"
  echo "wrote $HERE/specdec-poster-preview.png"
fi
