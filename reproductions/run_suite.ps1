param(
    [ValidateSet('pusht','blockpush','lift','can','square','tool_hang','transport')]
    [string[]]$Task = @('square','transport','blockpush','tool_hang','lift','can'),
    [ValidateSet('bc-rnn','bc-rnn-c2','act','sdp','sdp-c2','dp','rti','old10','new12')]
    [string[]]$Method = @('bc-rnn','act','sdp'),
    [Parameter(Mandatory)][ValidatePattern('^[A-Za-z0-9_-]+$')][string]$Tag,
    [ValidatePattern('^[A-Za-z0-9_-]+$')][string]$CheckpointTag,
    [switch]$Train,
    [switch]$Evaluate,
    [switch]$Batch10,
    [ValidateRange(0,50)][int]$QualityBatch = 0,
    [ValidateRange(-1,50)][int]$DevelopmentEpisodes = -1,
    [ValidateRange(0,50)][int]$HoldoutEpisodes = 50
)

$ErrorActionPreference = 'Stop'
if (!$Train -and !$Evaluate) { throw 'Select -Train, -Evaluate, or both.' }
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $rti = (Resolve-Path 'third_party/rti-2310c05f85c7eeabce9c31ee961ad0c7aac44fb6').Path
    $sdp = (Resolve-Path 'third_party/sdp-c4e78d6401a7972eddaf3ea89c36a6ff0cdeba29').Path
    $rb = (Resolve-Path 'third_party/robomimic-0.3.0').Path
    $shared = (Resolve-Path '.venv/cps-bc-rnn/Lib/site-packages').Path
    $bullet = (Resolve-Path 'local/cps_repro/pybullet/Lib/site-packages').Path
    $env:HF_HOME = (Resolve-Path 'local/cps_repro').Path + '\hf-cache'
    $env:PYTHONUNBUFFERED = '1'
    $env:MUJOCO_GL = 'glfw'
    $logDir = "runs/cps_repro/suite_$Tag"
    New-Item -ItemType Directory -Path $logDir -Force | Out-Null

    foreach ($m in $Method) {
        if ($m -in @('bc-rnn','bc-rnn-c2')) {
            $python = '.venv/cps-bc-rnn/Scripts/python.exe'
            $env:PYTHONPATH = "$rti;$rb;$bullet"
            $module = 'reproductions.train.bc_rnn_full'
            $config = 'reproductions/configs/bc_rnn/pusht_full.json'
        } elseif ($m -eq 'act') {
            $python = '.venv/cps-act/Scripts/python.exe'
            $env:PYTHONPATH = "$rti;$bullet;$shared"
            $module = 'reproductions.train.act_pusht'
            $config = 'reproductions/configs/act/pusht.json'
        } else {
            $python = '.venv/cps-sdp/Scripts/python.exe'
            $env:PYTHONPATH = if ($m -in @('sdp','sdp-c2')) { "$sdp;$rti;$rb;$bullet;$shared" } else { "$rti;$rb;$bullet;$shared" }
            $module = 'reproductions.train.sdp_pusht'
            $config = if ($m -eq 'sdp-c2') { 'reproductions/configs/sdp/pusht_c2.json' } else { 'reproductions/configs/sdp/pusht.json' }
        }
        foreach ($t in $Task) {
            $taskBatch = if ($QualityBatch -gt 0) { $QualityBatch } elseif ($t -in @('tool_hang','transport')) { 2 } else { 10 }
            $devCount = if ($DevelopmentEpisodes -ge 0) { $DevelopmentEpisodes } elseif ($t -eq 'pusht') { 50 } else { 0 }
            $dataset = switch ($t) {
                'pusht' { 'datasets/cps_repro/pusht-official.zip' }
                'blockpush' { 'datasets/cps_repro/block-pushing-official.zip' }
                default { "datasets/cps_repro/multibench/${t}_ph_low_dim_abs.hdf5" }
            }
            $original = $m -in @('dp','rti','old10','new12')
            $trainLabel = $m.Replace('-','_')
            if ($m -eq 'bc-rnn-c2') { $trainLabel = 'bc_rnn' }
            $run = "runs/cps_repro/${trainLabel}_${t}_full_$Tag"
            $checkpoint = if ($original) {
                "checkpoints/cps_repro/$t-train0-ema.ckpt"
            } elseif ($CheckpointTag) {
                "runs/cps_repro/${trainLabel}_${t}_full_$CheckpointTag/best.pt"
            } else { "$run/best.pt" }
            if ($Train -and !$original -and $m -ne 'bc-rnn-c2') {
                if (!(Test-Path "$run/summary.json")) {
                    if (Test-Path $run) { throw "Prior incomplete run $run, use a fresh tag" }
                    $trainingExtra = @()
                    if ($t -ne 'pusht') { $trainingExtra = @('--course-extension') }
                    $trainArgs = @('-m',$module,'--task',$t,'--archive',$dataset,'--config',$config,'--output',$run) + $trainingExtra
                    Write-Output "$python $($trainArgs -join ' ')"
                    & $python @trainArgs 2>&1 | Tee-Object -FilePath "$logDir/${m}_${t}_train.txt"
                    if ($LASTEXITCODE -ne 0) { throw "Training failed for $m on $t" }
                }
            }
            if ($Evaluate) {
                if (!(Test-Path $checkpoint)) { throw "Missing checkpoint $checkpoint" }
                foreach ($cohort in @(@('dev',$devCount,13000000),@('holdout',$HoldoutEpisodes,13100000))) {
                    if ($cohort[1] -eq 0) { continue }
                    $output = "runs/cps_repro/${m}_${t}_$($cohort[0])$($cohort[1])_$Tag"
                    if (Test-Path "$output/summary.json") { continue }
                    if (Test-Path $output) { throw "Prior incomplete run $output, use a fresh tag" }
                    $caseArgs = @('-m','reproductions.evaluation.pusht','--method',$m,'--task',$t,
                                  '--checkpoint',$checkpoint,'--dataset',$dataset,'--output',$output,
                                  '--episodes',$cohort[1],'--seed-start',$cohort[2],'--rollout-batch',$taskBatch)
                    if ($Batch10 -and $cohort[0] -eq 'holdout') { $caseArgs += @('--batch10','--model-trace') }
                    if ($original) { $caseArgs += '--baseline-cuda-graph' }
                    if ($m -in @('sdp','sdp-c2')) { $caseArgs += '--sdp-cuda-graph' }
                    Write-Output "$python $($caseArgs -join ' ')"
                    & $python @caseArgs 2>&1 | Tee-Object -FilePath "$logDir/${m}_${t}_$($cohort[0]).txt"
                    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed for $m on $t" }
                }
            }
        }
    }
} finally {
    Pop-Location
}
