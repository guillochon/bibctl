# Installs bibctl, or updates it. https://guillochon.github.io/bibctl/
#   powershell -ExecutionPolicy ByPass -c "irm https://guillochon.github.io/bibctl/install.ps1 | iex"
# To add search by meaning (a download of several GB), first set $env:BIBCTL_EXTRAS = 'semantic'
& {
    $ErrorActionPreference = 'Stop'
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        Write-Host 'Installing uv, which bibctl needs...'
        powershell -ExecutionPolicy ByPass -c 'irm https://astral.sh/uv/install.ps1 | iex'
        $env:Path = "$HOME\.local\bin;$env:Path"
    }
    $extras = if ($env:BIBCTL_EXTRAS) { "[$env:BIBCTL_EXTRAS]" } else { '' }
    $source = if ($env:BIBCTL_SOURCE) { $env:BIBCTL_SOURCE } else { 'https://github.com/guillochon/bibctl/archive/refs/heads/main.zip' }
    # Only matters for the semantic extra: picks the PyTorch build that suits this GPU
    if (-not $env:UV_TORCH_BACKEND) { $env:UV_TORCH_BACKEND = 'auto' }
    # uv reports progress on stderr, which must not count as an error
    $ErrorActionPreference = 'Continue'
    uv tool install --force --refresh-package bibctl --reinstall-package bibctl "bibctl$extras @ $source"
    if ($LASTEXITCODE) {
        Write-Host 'bibctl was not installed. If an agent is using it, close the agent and try again.'
        return
    }
    $bin = uv tool dir --bin
    if (($env:Path -split ';') -notcontains $bin) { uv tool update-shell }
    Write-Host ''
    Write-Host "Installed bibctl $(& "$bin\bibctl.exe" --version) at $bin\bibctl.exe"
    Write-Host "Next (open a new terminal if 'bibctl' is not found):"
    Write-Host '  bibctl init path\to\library.bib --pdf-dir path\to\pdfs'
    Write-Host '  bibctl index'
    Write-Host '  bibctl connect          # lists the agents it can set up'
}
