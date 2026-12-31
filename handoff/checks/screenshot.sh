#!/bin/bash
# Screenshot a page of the built site.
#   mkdocs build -d /tmp/rustmc-site && (cd /tmp/rustmc-site && python3 -m http.server 8913 &)
#   screenshot.sh home.png "" 1360 1100          # light, desktop
#   screenshot.sh runoff.png runoff/ 500 1100 dark
C="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
[ -x "$C" ] || C=$(command -v google-chrome-stable || command -v chromium)
scheme=1; [ "$5" = dark ] && scheme=0
"$C" --headless=new --disable-gpu --hide-scrollbars --user-data-dir="$(mktemp -d)" \
  --blink-settings=preferredColorScheme=$scheme --window-size="$3,$4" \
  --virtual-time-budget=4000 --screenshot="$1" "http://127.0.0.1:8913/$2"
