#!/usr/bin/env pwsh
# run_and_publish.ps1 - Run ensemble monitoring and publish results to GitHub
# Keeps source code private, only pushes data to public dashboard

param(
    [string]$Date = "auto",
    # cayley 2026-11-02 (codex afb97398): the caller's EXPECTED scored day, passed to the runner as an ASSERTION
    # (--expect-date); it never sets the day and never selects the --date historical replay. Empty = no assertion.
    [string]$ExpectDate = "",
    # cayley 2026-12-20 (codex 8dc76c2e9; incident agent-framework a71f60c11): the most seconds step [2b] may spend
    # on the THD recalibration before it is stopped and the run continues on the baselines already on disk. This is
    # a budget inside the launcher's own window, not a quality setting: it must leave the rest of the run (scoring,
    # public commit, hosted publication) enough time. THE VALUE IS AN OWNER/CODEX DECISION -- see the delivery note.
    [int]$ThdRecalBudgetSeconds = 1200
)

$ErrorActionPreference = "Stop"
$RepoRoot = $PSScriptRoot

Write-Host "=" * 60 -ForegroundColor Cyan
Write-Host "  GeoSpec Ensemble Monitoring - Run & Publish" -ForegroundColor Cyan
Write-Host "=" * 60 -ForegroundColor Cyan
Write-Host ""

# 0. Self-heal FIRST: pull latest source BEFORE any generation, so this run uses current remote
#    code. Fix 2026-07-30 (cayley, per grassmann diagnosis e313db2): the generators (r4 scorer at
#    step 3, etc.) previously ran on whatever src was on disk, while the ONLY pull was the step-5
#    push block AFTER generation -- so code landing on the remote between a runner's last manual
#    pull and the run (e.g. R4 v3, 98b44f7) lagged one full run (v3 source pulled at step 5, but
#    the step-3 record already generated on v2 -> published commit had v3 source + v2 record).
#    Pulling here closes that same-run code-freshness gap. The step-5 pull is KEPT for
#    post-generation push-safety. A transient failure here is non-fatal (native git exit does not
#    trip Stop) -> degrades to "run on current src", which self-heals next run, rather than aborting.
Write-Host "[0/5] Self-heal: pull latest source before run..." -ForegroundColor Yellow
Push-Location $RepoRoot
try {
    # --autostash: the runner's tree is chronically dirty (tracked monitoring/dashboard/data.csv
    # is written but not committed until step 5); a plain pull --rebase aborts (exit 128) on
    # unstaged changes. Mirrors the step-5 pull invocation.
    git pull --rebase --autostash origin master
} finally {
    Pop-Location
}
Write-Host ""

# 1. Activate virtual environment
Write-Host "[1/5] Activating Python environment..." -ForegroundColor Yellow
$VenvPath = Join-Path $RepoRoot ".venv\Scripts\Activate.ps1"
if (Test-Path $VenvPath) {
    . $VenvPath
} else {
    Write-Host "  Virtual environment not found at $VenvPath" -ForegroundColor Red
    Write-Host "  Run: py -3.11 -m venv .venv && .venv\Scripts\pip install -r requirements.txt" -ForegroundColor Red
    exit 1
}

# 2. Run ensemble monitoring
Write-Host "[2/5] Running ensemble monitoring..." -ForegroundColor Yellow
$MonitoringDir = Join-Path $RepoRoot "monitoring"
Push-Location $MonitoringDir

# 2a. Rolling baseline recalibration (amendment R3, registered 2026-07-29 -- see
# docs/AMENDMENT_2026-07-29_rolling_baseline.md). The lambda_geo baseline was previously a
# manual one-shot and went stale (static winter baseline -> full seasonal drift carried into
# the live ratio). Now: recalibrate weekly from a 90-day window LAGGED 30 days (end = today-30d)
# so a genuine precursory buildup cannot be absorbed into its own baseline.
$BaselineFile = Join-Path $MonitoringDir "data\baselines\lambda_geo_baselines.json"
$NeedsRecal = $true
if (Test-Path $BaselineFile) {
    $AgeDays = ((Get-Date) - (Get-Item $BaselineFile).LastWriteTime).TotalDays
    $NeedsRecal = $AgeDays -gt 7
}
if ($NeedsRecal) {
    $LagEnd = (Get-Date).AddDays(-30).ToString('yyyy-MM-dd')
    Write-Host "  [2a] Recalibrating lambda_geo baselines (90d window ending $LagEnd, R3)..." -ForegroundColor Yellow
    python -m src.calibrate_lambda_geo_baselines --days 90 --end-date $LagEnd
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  Recalibration failed; continuing with existing baselines" -ForegroundColor Red
    }
} else {
    Write-Host "  [2a] Baselines fresh (<7d), skipping recalibration" -ForegroundColor Green
}

# [2b] seismic_thd baseline rolling recal (INCIDENT 2026-07-31, D1): extend R3 rolling-recalibration to the
# THD component baselines. The THD baselines were a frozen 2026-01 one-shot (IU.COLA z=26-on-noise artifact);
# now recalibrated weekly on the same R3 terms (90d window ending today-30d) to a dated file that
# station_baselines.py loads newest-first. Non-fatal: a recal failure must never stop the daily publish (the
# ensemble staleness guard keeps any stale baseline fail-safe on absolute thresholds meanwhile).
$ThdBaselineDir = Join-Path $MonitoringDir "data\baselines"
$ThdNewest = Get-ChildItem -Path $ThdBaselineDir -Filter "thd_baselines_*.json" -ErrorAction SilentlyContinue |
    Sort-Object Name -Descending | Select-Object -First 1
$ThdNeedsRecal = $true
if ($ThdNewest) {
    $ThdAge = ((Get-Date) - $ThdNewest.LastWriteTime).TotalDays
    $ThdNeedsRecal = $ThdAge -gt 7
}
# THD-RECAL-STEP-BEGIN  (the offline caller test executes the text between these two markers, unedited)
if ($ThdNeedsRecal) {
    Write-Host "  [2b] Recalibrating seismic_thd baselines (90d window ending today-30d, R3, incident 2026-07-31)..." -ForegroundColor Yellow
    # Bounded (cayley 2026-12-20; codex 8dc76c2e9, a89d024c9). The wrapper stops the recalibration's whole process
    # tree at the budget, renames aside any incomplete new file, and writes a receipt. THE EXIT CODE ALONE NEVER
    # LETS THE RUN GO ON: scoring is reached only when the receipt exists, parses, carries this call's token and the
    # exit code this script saw, and classifies the outcome CONTINUE (tree confirmed gone; every pre-existing
    # baseline byte-identical with the same modification time; the baseline in force for the scored day unchanged
    # unless a recalibration completed). Anything else -- 125, 126, a missing or unreadable or stale receipt --
    # HALTS HERE, before scoring and publication.
    $ThdToken = [guid]::NewGuid().ToString("N")
    $ThdReceiptPath = Join-Path ([System.IO.Path]::GetTempPath()) ("thd_recal_bounded_" + $ThdToken + ".json")
    $ThdBoundArgs = @("-m", "src.thd_recal_bounded_cayley_20261220", "--budget-seconds", "$ThdRecalBudgetSeconds", "--run-token", $ThdToken, "--receipt", $ThdReceiptPath)
    if ($ExpectDate) { $ThdBoundArgs += @("--scored-day", $ExpectDate) }
    $ThdBoundArgs += @("--", "python", "-m", "src.run_thd_recal", "--force")
    python @ThdBoundArgs
    $ThdExit = $LASTEXITCODE
    $ThdDecision = "HALT"
    $ThdClass = "NO_RECEIPT"
    if (Test-Path -LiteralPath $ThdReceiptPath) {
        try {
            $ThdReceipt = Get-Content -LiteralPath $ThdReceiptPath -Raw | ConvertFrom-Json
            if ([string]$ThdReceipt.schema -cne "geospec.thd-recal-bounded.v3") {
                $ThdClass = "RECEIPT_SCHEMA_UNKNOWN"
            } elseif ([string]$ThdReceipt.run_token -cne $ThdToken) {
                $ThdClass = "RECEIPT_TOKEN_MISMATCH"
            } elseif ([string]$ThdReceipt.exit_status -cne [string]$ThdExit) {
                $ThdClass = "RECEIPT_EXIT_STATUS_MISMATCH"
            } elseif ($ThdExit -eq 125 -or $ThdExit -eq 126) {
                $ThdClass = "EXIT_" + $ThdExit + "_IS_NEVER_SAFE"
            } elseif ([string]$ThdReceipt.continuation.decision -ceq "CONTINUE") {
                $ThdDecision = "CONTINUE"
                $ThdClass = [string]$ThdReceipt.continuation.class
            } else {
                $ThdClass = "RECEIPT_SAYS_HALT:" + [string]$ThdReceipt.continuation.class
            }
        } catch {
            $ThdDecision = "HALT"
            $ThdClass = "RECEIPT_UNREADABLE"
        }
    }
    if ($ThdDecision -cne "CONTINUE") {
        Write-Host "  [2b] THD recalibration step is NOT in a verified safe state (exit $ThdExit, $ThdClass). HALTING before scoring and publication." -ForegroundColor Red
        exit 20
    }
    # A success is claimed ONLY when the receipt says a complete new baseline file was written (codex c2562ad2f item 2).
    # Exit 0 alone is not that: a recalibration that writes nothing is NOT REFRESHED and the run goes on, on the prior.
    Write-Host "  [2b] THD recalibration receipt retained at $ThdReceiptPath"
    if ($ThdExit -eq 0 -and $ThdReceipt.continuation.refreshed -is [bool] -and $ThdReceipt.continuation.refreshed) {
        Write-Host "  [2b] THD recalibration completed and REFRESHED ($ThdClass)" -ForegroundColor Green
    } else {
        Write-Host "  [2b] THD baselines NOT REFRESHED (exit $ThdExit, $ThdClass, basis $($ThdReceipt.continuation.calibration_basis)); continuing on the baselines already on disk (staleness guard keeps stale baselines fail-safe)" -ForegroundColor Red
    }
} else {
    Write-Host "  [2b] THD baselines fresh (<7d), skipping recalibration" -ForegroundColor Green
}
# THD-RECAL-STEP-END

try {
    if ($Date -eq "auto") {
        if ($ExpectDate) {
            python -m src.run_ensemble_daily --expect-date $ExpectDate
        } else {
            python -m src.run_ensemble_daily
        }
    } else {
        if ($ExpectDate) {
            python -m src.run_ensemble_daily --date $Date --expect-date $ExpectDate
        } else {
            python -m src.run_ensemble_daily --date $Date
        }
    }
    $MonitoringExitCode = $LASTEXITCODE
} finally {
    Pop-Location
}

# 2b. Amendment R4 prospective scorer (registered 2026-07-29; fail-open -- an R4
# scoring failure must never stop the daily monitoring publish)
Write-Host "  [2b] R4 prospective scorer..." -ForegroundColor Yellow
Push-Location $MonitoringDir
try {
    python -m src.r4_prospective_scorer
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  R4 scorer failed (exit $LASTEXITCODE); continuing without R4 update" -ForegroundColor Red
    }
} finally {
    Pop-Location
}

# Exit codes: 0=normal, 1=preliminary, 2=elevated, 3=confirmed (all valid)
# Only fail on actual errors (exit code > 10)
if ($MonitoringExitCode -gt 10) {
    Write-Host "  Monitoring failed with exit code $MonitoringExitCode" -ForegroundColor Red
    exit $MonitoringExitCode
} elseif ($MonitoringExitCode -eq 3) {
    Write-Host "  CONFIRMED alerts detected (exit code 3)" -ForegroundColor Magenta
} elseif ($MonitoringExitCode -eq 2) {
    Write-Host "  Elevated signals detected (exit code 2)" -ForegroundColor Yellow
} else {
    Write-Host "  Monitoring completed (exit code $MonitoringExitCode)" -ForegroundColor Green
}

# 3. Public record surfaces (asylum 2026-09-02, immutable revision model)
# The runner publishes each scored day CREATE-ONCE under
# docs/ensemble/<date>/<run_id>.json and DERIVES docs/ensemble_latest.json,
# docs/ensemble/current.json and docs/data.csv from the append-only index
# (monitoring/src/ensemble_revisions_cayley.py). This step no longer copies
# the newest LOCAL ensemble_*.json over the derived surface -- a stale local
# file with a newer mtime used to be able to overwrite it silently.
Write-Host "[3/5] Reading the published record surfaces in docs/..." -ForegroundColor Yellow
$DocsDir = Join-Path $RepoRoot "docs"
$LatestFile = Get-Item (Join-Path $DocsDir "ensemble_latest.json") -ErrorAction SilentlyContinue

if ($LatestFile) {
    # Extract date and summary for README (from the DERIVED surface)
    $EnsembleData = Get-Content $LatestFile.FullName | ConvertFrom-Json
    $AssessmentDate = $EnsembleData.date
    $MaxRisk = $EnsembleData.summary.max_risk
    $MaxRegion = $EnsembleData.summary.max_risk_region
    # method-comparability-v1 (prospective; only when the summary carries a comparison block): the maximum is
    # withheld across comparability groups, or tied; say so instead of printing an empty region and 0.
    $MaxRegionText = $MaxRegion
    $MaxRiskText = [math]::Round($MaxRisk, 3)
    if ($EnsembleData.summary.comparison -and -not $MaxRegion) {
        if ($EnsembleData.summary.max_risk_tied_regions) {
            $MaxRegionText = "tied: " + ($EnsembleData.summary.max_risk_tied_regions -join ", ")
        } else {
            $MaxRegionText = "withheld (regions span different method sets; see summary.comparison)"
            $MaxRiskText = "n/a"
        }
    }
    if ($EnsembleData.revision) {
        Write-Host "  Published revision: $($EnsembleData.revision.date)/$($EnsembleData.revision.run_id)" -ForegroundColor Green
    } else {
        Write-Host "  WARNING: docs/ensemble_latest.json carries no revision block (pre-model record)" -ForegroundColor Yellow
    }
} else {
    Write-Host "  No published ensemble record found at docs/ensemble_latest.json" -ForegroundColor Red
    exit 1
}

# Copy dashboard CSV (the authoritative source with complete historical data)
# IMPORTANT: Use monitoring/dashboard/data.csv NOT ensemble_results/daily_states.csv
# The dashboard CSV has the correct schema and complete 30-day history
$CsvFile = Join-Path $RepoRoot "monitoring\dashboard\data.csv"
$DocsCSV = Join-Path $DocsDir "data.csv"
if (Test-Path $CsvFile) {
    $SrcRows = (Get-Content $CsvFile | Measure-Object -Line).Lines
    if (Test-Path $DocsCSV) {
        $DstRows = (Get-Content $DocsCSV | Measure-Object -Line).Lines
    } else {
        $DstRows = 0
    }
    if ($SrcRows -lt $DstRows) {
        Write-Host "  ABORT: monitoring/dashboard/data.csv ($SrcRows rows) is smaller than docs/data.csv ($DstRows rows) -- would destroy history. Fix the source before re-running." -ForegroundColor Red
        exit 11
    }
    Copy-Item $CsvFile $DocsCSV -Force
    Write-Host "  Copied: monitoring/dashboard/data.csv -> docs/data.csv ($SrcRows rows)" -ForegroundColor Green
} else {
    Write-Host "  WARNING: Dashboard data.csv not found at $CsvFile" -ForegroundColor Red
}

# Copy validated events (track record) for public dashboard
$ValidatedFile = Join-Path $RepoRoot "monitoring\data\validated_events.json"
if (Test-Path $ValidatedFile) {
    Copy-Item $ValidatedFile (Join-Path $DocsDir "validated_events.json") -Force
    Write-Host "  Copied: monitoring/data/validated_events.json -> docs/validated_events.json" -ForegroundColor Green
} else {
    Write-Host "  WARNING: Validated events not found at $ValidatedFile (track record not available)" -ForegroundColor Yellow
}

# 3b. Regenerate the public atlas page (presentation only).
# FAIL-SOFT (codex atlas fix 1): under $ErrorActionPreference='Stop',
# a native command writing stderr becomes a terminating
# NativeCommandError (the same PS 5.1 behavior the git hardening in
# step 5 documents), so the generator MUST run under 'Continue' with
# its exit code captured immediately and EAP restored in finally.
# $AtlasOk gates staging; a failure logs, skips, and the previous
# atlas.html stands (it displays its own data date honestly).
Write-Host "[3b/5] Regenerating docs/atlas.html..." -ForegroundColor Yellow
$AtlasOk = $false
$AtlasExit = -1
$PrevEAPAtlas = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
try {
    cmd /c exit 1 | Out-Null   # pin LASTEXITCODE so a launch failure can never inherit a stale 0
    python (Join-Path $RepoRoot "monitoring\generate_atlas.py") 2>&1 | ForEach-Object { "$_" } | Write-Host
    $AtlasExit = $LASTEXITCODE
} finally {
    $ErrorActionPreference = $PrevEAPAtlas
}
if ($AtlasExit -eq 0) {
    Write-Host "  Atlas regenerated" -ForegroundColor Green
    $AtlasOk = $true
} else {
    Write-Host "  WARNING: atlas generation failed (exit $AtlasExit); keeping previous atlas.html unstaged" -ForegroundColor Yellow
}

# 3c. Raw-first history (cayley 2026-10-19; codex bbe31a10 / fd5f79b0). Rebuilt from this run's STAGED inputs: the
# journal as extended by step [2] (it must extend the committed journal byte-for-byte), the new revision files (each must
# hash to its journal entry), the unchanged legacy capsule and docs/data.csv as copied above. It therefore ships in the
# SAME "Daily monitoring" commit, so step 5a still declares that commit as the receipt target. FAIL-SOFT exactly as the
# atlas step: any non-zero exit leaves the previous docs/raw_history unstaged, and that snapshot names its own inputs.
Write-Host "[3c/5] Rebuilding docs/raw_history from the staged retained reports..." -ForegroundColor Yellow
$RawHistoryOk = $false
$RawHistoryExit = -1
$PrevEAPRaw = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
try {
    cmd /c exit 1 | Out-Null   # pin LASTEXITCODE so a launch failure can never inherit a stale 0
    python (Join-Path $RepoRoot "monitoring\src\raw_history_cayley.py") --repo $RepoRoot --staged --out (Join-Path $DocsDir "raw_history") --replace-own 2>&1 | ForEach-Object { "$_" } | Write-Host
    $RawHistoryExit = $LASTEXITCODE
} finally {
    $ErrorActionPreference = $PrevEAPRaw
}
if ($RawHistoryExit -eq 0) {
    Write-Host "  Raw history rebuilt" -ForegroundColor Green
    $RawHistoryOk = $true
} else {
    Write-Host "  WARNING: raw history failed (exit $RawHistoryExit); keeping the previous docs/raw_history unstaged" -ForegroundColor Yellow
}

# 4. Update README
Write-Host "[4/5] Updating README..." -ForegroundColor Yellow
$TierCounts = $EnsembleData.summary.tier_counts
$ReadmeContent = @"
# GeoSpec Ensemble Monitoring

> **Research status: INCONCLUSIVE. Not an earthquake warning or forecasting service.**
> Scores and tier labels are experimental outputs, not calibrated earthquake probabilities.
> Region labels can share station data and are not independent confirmations.
> See the [2026-09-17 shared-support claim correction](docs/INCIDENT_2026-09-17_shared_support_claims.md).

**Last Update**: $AssessmentDate

## Current Status

| Metric | Value |
|--------|-------|
| Highest Risk Region | $MaxRegionText |
| Risk Score | $MaxRiskText |
| Regions Monitored | $($EnsembleData.summary.total_regions) |

### Tier Distribution

| Tier | Count |
|------|-------|
| NORMAL (0) | $($TierCounts.'0') |
| WATCH (1) | $($TierCounts.'1') |
| ELEVATED (2) | $($TierCounts.'2') |
| CRITICAL (3) | $($TierCounts.'3') |

## Dashboard

View the full dashboard: [GeoSpec Dashboard](https://kantrarian.github.io/geospec/)

---

*Research system - not for emergency use*
"@

$ReadmeContent | Out-File (Join-Path $RepoRoot "README.md") -Encoding UTF8
Write-Host "  README.md updated" -ForegroundColor Green

# 5. Commit and push
Write-Host "[5/5] Committing and pushing to GitHub..." -ForegroundColor Yellow
Push-Location $RepoRoot

try {
    # HARDENING (grassmann 2026-08-10, root cause of the 2026-08-08..10 publish stall):
    # the script runs under $ErrorActionPreference='Stop'. In PS 5.1 a NATIVE command that
    # writes to stderr AND exits non-zero is escalated to a terminating NativeCommandError
    # that aborts the whole run. The old `git add <list> 2>$null` hit exactly this the day
    # `monitoring/receipts` was added to the list (4025794) while that dir did not yet exist:
    # `fatal: pathspec 'monitoring/receipts' did not match any files` (exit 128) killed the
    # run BEFORE `git commit` -- and `2>$null` does NOT prevent it (it hides the text, not the
    # error record). So the daily data generated but never published. Two guards below:
    #   (1) stage only paths that actually exist -> no missing-pathspec fatal, ever;
    #   (2) drop to 'Continue' around the native git calls so a non-zero git exit degrades
    #       gracefully (logged) instead of aborting mid-publish. Explicit exit-code checks
    #       keep push-safety. Restored in finally.
    # W4: monitoring/dashboard/data.csv (the authoritative source) is committed daily to keep
    # the public copy fresh AND the tree clean. monitoring/receipts holds the R6 §1
    # server-stamped publication receipts (P2 item 1), written POST-PUSH (step 5b) so each
    # lands in git on the NEXT run; the .gitkeep makes the dir exist so it always stages.
    $PrevEAP = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'

    $Candidates = @(
        'docs/ensemble', 'docs/ensemble_latest.json', 'docs/data.csv', 'docs/validated_events.json',
        'docs/r4_prospective_record.json', 'docs/r5_daily.json',
        'monitoring/dashboard/data.csv', 'monitoring/receipts', 'README.md'
    )
    # codex atlas fix 1: atlas stages ONLY on a verified exit-0
    # generation this run -- never on mere file existence
    if ($AtlasOk) { $Candidates += 'docs/atlas.html' }
    # cayley 3c: raw history stages ONLY on a verified exit-0 rebuild this run, in the same daily commit
    if ($RawHistoryOk) { $Candidates += 'docs/raw_history' }
    $ToAdd = @($Candidates | Where-Object { Test-Path (Join-Path $RepoRoot $_) })
    if ($ToAdd.Count -gt 0) { git add -- $ToAdd 2>&1 | Write-Host }

    git diff --cached --quiet
    $HasChanges = $LASTEXITCODE -ne 0

    if ($HasChanges) {
        git commit -m "Daily monitoring $AssessmentDate" 2>&1 | Write-Host
        # Sync before pushing: remote may have advanced (e.g. registered amendments).
        # Rebase keeps the daily data commit on top; without this, the push is rejected
        # and the daily update silently fails. (Added 2026-07-29 with amendment R2.)
        # --autostash: the runner's tree is chronically dirty (tracked
        # monitoring/dashboard/data.csv is written but never committed by this flow), and a
        # plain pull --rebase ABORTS on unstaged changes (exit 128) without stopping the
        # script -- making the sync silently inert (grassmann, empirical, 2026-07-29).
        git pull --rebase --autostash origin master 2>&1 | Write-Host
        git push origin master 2>&1 | Write-Host
        if ($LASTEXITCODE -eq 0) {
            Write-Host "  Pushed to GitHub" -ForegroundColor Green
            # 5a. Declare this published day's receipt target: the exact pushed commit (receipt-selector proposal,
            # grassmann 2026-09-14). Step 5b receipts DECLARED targets from their own build, never pages/builds/latest.
            $PushedCommit = (git rev-parse HEAD).Trim()
            python src\build_daily_receipt.py --declare-target --scored-day $AssessmentDate --commit $PushedCommit 2>&1 | Write-Host
        } else {
            Write-Host "  Push failed (exit $LASTEXITCODE); the commit is local and will push on the next run's rebase" -ForegroundColor Red
        }
    } else {
        Write-Host "  No changes to commit" -ForegroundColor Yellow
    }
} finally {
    $ErrorActionPreference = $PrevEAP
    Pop-Location
}

# 5b. R6 §1 server-stamped publication receipt (P2 item 1). POST-PUSH: query the GitHub Pages build record and,
# if it is a BUILT build for a daily-monitoring commit, write monitoring/receipts/<day>.json (committed next run).
# Fail-open -- a receipt failure must NEVER break the daily publish; a receipt-less day degrades conservatively
# (23:59:59Z ceiling, hit-ineligible) and self-heals when Pages has genuinely deployed that commit. Never backfills.
Write-Host "[5b] Publication receipt (R6 §1 server-stamped hit-clock)..." -ForegroundColor Yellow
Push-Location $RepoRoot
try {
    python src\build_daily_receipt.py
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  Receipt step exited $LASTEXITCODE; continuing (fail-open)" -ForegroundColor Red
    }
} catch {
    Write-Host "  Receipt step error (fail-open): $_" -ForegroundColor Red
} finally {
    Pop-Location
}

Write-Host ""
Write-Host "=" * 60 -ForegroundColor Cyan
Write-Host "  Complete! Dashboard: https://kantrarian.github.io/geospec/" -ForegroundColor Cyan
Write-Host "=" * 60 -ForegroundColor Cyan
