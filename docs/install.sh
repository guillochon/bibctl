#!/bin/sh
# Installs bibctl, or updates it. https://guillochon.github.io/bibctl/
#   curl -LsSf https://guillochon.github.io/bibctl/install.sh | sh
# To add search by meaning (a download of several GB):
#   curl -LsSf https://guillochon.github.io/bibctl/install.sh | BIBCTL_EXTRAS=semantic sh
set -eu

main() {
    if ! command -v uv >/dev/null 2>&1; then
        echo "Installing uv, which bibctl needs..."
        curl -LsSf https://astral.sh/uv/install.sh | sh
        PATH="${XDG_BIN_HOME:-$HOME/.local/bin}:$PATH"
        export PATH
    fi
    extras="${BIBCTL_EXTRAS:+[$BIBCTL_EXTRAS]}"
    source="${BIBCTL_SOURCE:-https://github.com/guillochon/bibctl/archive/refs/heads/main.zip}"
    # Only matters for the semantic extra: picks the PyTorch build that suits this GPU
    export UV_TORCH_BACKEND="${UV_TORCH_BACKEND:-auto}"
    uv tool install --force --refresh-package bibctl --reinstall-package bibctl "bibctl$extras @ $source"
    bin="$(uv tool dir --bin)"
    case ":$PATH:" in
        *":$bin:"*) ;;
        *) uv tool update-shell || true ;;
    esac
    echo
    echo "Installed bibctl $("$bin/bibctl" --version) at $bin/bibctl"
    echo "Next (open a new terminal if 'bibctl' is not found):"
    echo "  bibctl init path/to/library.bib --pdf-dir path/to/pdfs"
    echo "  bibctl index"
    echo "  bibctl connect          # lists the agents it can set up"
}

main
