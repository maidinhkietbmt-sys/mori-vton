#Requires -Version 5.1
$ErrorActionPreference = 'Stop'

$venv = Join-Path $env:USERPROFILE '.venvs\mori-vton'
$weights = Join-Path $env:USERPROFILE 'mori-weights'
$python = Join-Path $venv 'Scripts\python.exe'
$source = Join-Path $venv 'fashn-src'
$repository = 'https://github.com/fashn-AI/fashn-vton-1.5'
$sample = Join-Path $PSScriptRoot '..\data\mau\model.webp'

function Invoke-Checked {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Program failed with exit code $LASTEXITCODE ($($Arguments[0]))."
    }
}

function Test-Native {
    param([string]$Program, [string[]]$Arguments)
    # PowerShell 5.1 converts redirected native stderr into error records.
    $ErrorActionPreference = 'Continue'
    & $Program @Arguments *> $null
    return $LASTEXITCODE -eq 0
}

if (!(Test-Path -LiteralPath $python -PathType Leaf)) {
    Invoke-Checked py @('-3.12', '-m', 'venv', $venv)
}
Invoke-Checked $python @('-c', 'import sys; assert sys.version_info[:2] == (3, 12)')

$pip = @('-m', 'pip', '--isolated', '--disable-pip-version-check')
$pypi = 'https://pypi.org/simple'
$cpuIndex = 'https://download.pytorch.org/whl/cpu'
$torchReady = 'import torch, torchvision; assert torch.version.cuda is None and torch.version.hip is None; assert torchvision.__version__.endswith(''+cpu'')'
if (!(Test-Native $python @('-c', $torchReady))) {
    Invoke-Checked $python ($pip + @('install', '--index-url', $cpuIndex, 'torch==2.7.1+cpu', 'torchvision==0.22.1+cpu'))
    Invoke-Checked $python @('-c', $torchReady)
}

$downloader = Join-Path $source 'scripts\download_weights.py'
if (!(Test-Path -LiteralPath $downloader -PathType Leaf)) {
    Invoke-Checked git @('clone', '--depth', '1', $repository, $source)
}

# Check metadata here so a broken ONNX Runtime import can reach the CPU fallback.
if (!(Test-Native $python @('-m', 'pip', '--disable-pip-version-check', 'show', 'fashn-vton'))) {
    Invoke-Checked $python ($pip + @('install', '--index-url', $pypi, $source))
}
Invoke-Checked $python @('-c', $torchReady)

# The upstream downloader caches the human parser under HF_HOME.
# Check the local files directly to avoid acquiring downloader locks on reruns.
$weightsReady = (Test-Path -LiteralPath (Join-Path $weights 'model.safetensors') -PathType Leaf) -and
    (Test-Path -LiteralPath (Join-Path $weights 'dwpose\yolox_l.onnx') -PathType Leaf) -and
    (Test-Path -LiteralPath (Join-Path $weights 'dwpose\dw-ll_ucoco_384.onnx') -PathType Leaf)
if ($weightsReady) {
    $oldOffline = $env:HF_HUB_OFFLINE
    try {
        $env:HF_HUB_OFFLINE = '1'
        $weightsReady = Test-Native $python @('-c', 'from fashn_human_parser import FashnHumanParser; FashnHumanParser(device=''cpu'')')
    } finally {
        $env:HF_HUB_OFFLINE = $oldOffline
    }
}
if (!$weightsReady) {
    Invoke-Checked $python @('-X', 'utf8', $downloader, '--weights-dir', $weights)
}

$checkPose = @'
import sys
from pathlib import Path
import cv2
import onnxruntime as ort
from fashn_vton.dwpose.wholebody import Wholebody

image = cv2.imread(sys.argv[2])
assert image is not None, 'Cannot read the DWPose smoke-test image'
pose = Wholebody(str(Path(sys.argv[1]) / 'dwpose'), device='cpu')
for session in (pose.session_det, pose.session_pose):
    assert session.get_providers() == ['CPUExecutionProvider']
keypoints, scores = pose(image)
assert keypoints.size and scores.size, 'DWPose did not detect the sample person'
print(f'DWPose OK: ONNX Runtime {ort.__version__}, CPUExecutionProvider')
'@
& $python -c $checkPose $weights $sample
if ($LASTEXITCODE -ne 0) {
    if (!(Test-Native $python @('-m', 'pip', '--disable-pip-version-check', 'show', 'onnxruntime-gpu'))) {
        throw 'DWPose failed with CPUExecutionProvider.'
    }
    # Both distributions install the onnxruntime module. Remove GPU before
    # installing CPU. FASHN metadata still declares onnxruntime-gpu.
    Invoke-Checked $python ($pip + @('uninstall', '-y', 'onnxruntime-gpu'))
    Invoke-Checked $python ($pip + @('install', '--index-url', $pypi, '--force-reinstall', '--no-deps', 'onnxruntime>=1.14.0'))
    Invoke-Checked $python @('-c', $checkPose, $weights, $sample)
}

Invoke-Checked git @('-C', $source, 'rev-parse', 'HEAD')
Invoke-Checked $python @('-m', 'pip', '--disable-pip-version-check', 'freeze')
