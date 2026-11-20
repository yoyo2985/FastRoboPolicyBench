# Configure only the project-local Python environments and simulator libraries.
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    python -c "import sys, torch, torchvision; assert sys.version_info[:2] == (3,12); assert torch.cuda.is_available() and (torch.ones(1,device='cuda')+1).item()==2"
    if ($LASTEXITCODE) { throw 'Use a compatible CUDA-enabled Python 3.12 binary first.' }

    function Install-LocalPackages($python, $packages) {
        & $python -m pip install --disable-pip-version-check --no-cache-dir @packages
        if ($LASTEXITCODE) { throw "Installation failed in $python" }
    }

    $environments = 'cps-bc-rnn','cps-act','cps-sdp'
    foreach ($environment in $environments) {
        if (!(Test-Path ".venv/$environment/Scripts/python.exe")) {
            python -m venv --system-site-packages ".venv/$environment"
            if ($LASTEXITCODE) { throw "Failed to create $environment" }
        }
    }
    $bc = '.venv/cps-bc-rnn/Scripts/python.exe'
    $act = '.venv/cps-act/Scripts/python.exe'
    $sdp = '.venv/cps-sdp/Scripts/python.exe'
    $wrapt = (curl.exe -fsSL --max-time 25 https://pypi.org/pypi/wrapt/1.17.3/json | ConvertFrom-Json).urls |
        Where-Object filename -Like '*cp312-cp312-win_amd64.whl'
    Install-LocalPackages $bc @('--no-deps', 'zarr==2.18.7','numcodecs==0.15.2','asciitree==1.0.0',
        'fasteners==0.20','Deprecated==3.0.1','termcolor==3.1.0',($wrapt.url+'#sha256='+$wrapt.digests.sha256))
    Install-LocalPackages $bc @('gym==0.26.2','pymunk==6.11.1','shapely==2.1.2','pygame==2.6.1',
        'imageio-ffmpeg==0.6.0','h5py==3.14.0','mujoco==3.2.7','robosuite==1.4.1')
    Install-LocalPackages $act @('--no-deps','lerobot==0.4.3','gymnasium==1.2.3','farama-notifications==0.0.4','diffusers==0.36.0')
    Install-LocalPackages $act @('draccus==0.11.6','deepdiff==8.6.1','jsonlines==4.0.0','pyserial==3.5')
    Install-LocalPackages $sdp @('--no-deps','diffusers==0.11.1','huggingface-hub==0.23.4','transformers==4.41.2','tokenizers==0.19.1')

    $shared = '.venv/cps-bc-rnn/Lib/site-packages'
    if (!(Test-Path "$shared/robosuite/utils/mujoco.dll")) {
        Copy-Item -LiteralPath "$shared/mujoco/mujoco.dll" -Destination "$shared/robosuite/utils/mujoco.dll"
    }
    if (!(Test-Path "$shared/robosuite/macros_private.py")) {
        'MUJOCO_GPU_RENDERING = False' | Set-Content -LiteralPath "$shared/robosuite/macros_private.py" -Encoding UTF8
    }
    $target = New-Item -ItemType Directory -Path local/cps_repro/pybullet -Force
    $packages = @(
        @('pybullet','3.25','pybullet-3.25-py312h3d6c809_5.conda'),
        @('bullet-cpp','3.25','bullet-cpp-3.25-hc128f0a_5.conda'),
        @('libzlib','1.3.1','libzlib-1.3.1-h2466b09_2.conda')
    )
    foreach ($package in $packages) {
        $name,$version,$filename = $package
        $response = curl.exe -fsSL --retry 2 --max-time 25 "https://api.anaconda.org/release/conda-forge/$name/$version" | ConvertFrom-Json
        if ($LASTEXITCODE) { throw "Unable to read the published digest for $name" }
        $member = $response.distributions | Where-Object basename -eq "win-64/$filename"
        $archive = Join-Path $target.FullName $filename
        if (!(Test-Path $archive)) {
            curl.exe -fsSL --retry 2 --max-time 150 -o $archive "https://conda.anaconda.org/conda-forge/win-64/$filename"
            if ($LASTEXITCODE) { throw "Unable to fetch $filename" }
        }
        if (!$member.sha256 -or (Get-FileHash -LiteralPath $archive).Hash -ne $member.sha256) {
            throw "SHA-256 mismatch for $filename"
        }
        $stage = New-Item -ItemType Directory -Path (Join-Path $target.FullName "packages_$name") -Force
        python -m zipfile -e $archive $stage.FullName
        if ($LASTEXITCODE) { throw "Unable to read $filename" }
        $tar = Get-ChildItem $stage.FullName -Filter 'pkg-*.tar.zst' | Select-Object -First 1
        tar.exe -xf $tar.FullName -C $target.FullName
        if ($LASTEXITCODE) { throw "Unable to unpack $filename" }
    }
    & $bc -m unittest discover -s reproductions/tests -v
    if ($LASTEXITCODE) { throw 'CPS data and evaluator checks failed' }
} finally {
    Pop-Location
}
