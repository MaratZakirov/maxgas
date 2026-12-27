#!/bin/sh
# Сборка статьи: ./build.sh
set -e
cd "$(dirname "$0")"
typst compile --root . --font-path fonts main.typ main.pdf
echo "Built: $(pwd)/main.pdf"
