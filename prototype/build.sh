#!/usr/bin/env bash
# Compile the EkkoFlex prototype against FreePastry 2.1 (lib/pastry.jar). Requires JDK 17+.
set -euo pipefail
cd "$(dirname "$0")"
rm -rf build && mkdir -p build
javac --release 17 -nowarn -cp "lib/*" -d build src/EkkoFlexProto.java
echo "built into $(pwd)/build"
