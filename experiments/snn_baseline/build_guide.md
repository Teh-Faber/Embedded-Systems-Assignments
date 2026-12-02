# Build-guide til SNN-forsøget på PYNQ-Z2

Brug Vivado og Vitis 2026.1, en PYNQ-Z2 og LSM6DSO32 på PMOD JB. Forsøget tager udgangspunkt i `66f3348` og bruger FIR, 250 samples pr. vindue og klasserne `circle`, `square`, `stroke`, `triangle` og `idle`. Find licens-, board- og sensortilslutning i repoets almindelige `build_guide.md`.

| Måling | Vægte og input |
| --- | --- |
| FPGA-replay, timing og Pblock | Baseline fra `66f3348` og den første event-model arkiveret i `results/hardware/event/hls_inputs` under `experiments/snn_event` |
| Test i software efter tuning | Seks `.pt`-checkpoints i `experiments/snn_event/results/tuning/final`, tre pr. model |

FPGA-trinnene genskaber de målte builds fra før tuning. Nye tunede checkpoints skal eksporteres til deres respektive HLS-format og bygges igen for at måle deres inferenstid på kortet.

## 0. Worktrees og Python

Brug `es-fir250` til baseline og `es-snn-event` til event. I en eksisterende clone kan gruppemedlemmer oprette mapperne som worktrees, når forsøgsbranchene er publiceret. Kør fra clone-roden i PowerShell.

```powershell
git fetch origin
git worktree add -b local/snn-baseline-fir250 ..\es-fir250 origin/experiment/snn-baseline-fir250
git worktree add -b local/snn-event ..\es-snn-event origin/experiment/snn-event
```

Kør resten fra en almindelig terminal. Tilpas `$root` til mappen, der indeholder de to worktrees. Brug den eksisterende Python-venv i `es-fir250`, eller opret den med `py -3 -m venv "$root\es-fir250\pc\.venv"`.

```powershell
$root = 'C:\es_projects\mini_project'
$imuPython = "$root\es-fir250\pc\.venv\Scripts\python.exe"
& $imuPython -m pip install -r "$root\es-fir250\pc\requirements.txt" torch snntorch
& $imuPython -m serial.tools.list_ports -v
$imuPort = 'COM3'
```

## 1. Softwaretest med de gemte checkpoints

Kopiér checkpointmappen til en lokal buildmappe, så en ny evaluering kan skrive sin egen rapport.

```powershell
Set-Location "$root\es-snn-event"
$experiment = '.\experiments\snn_event'
$archive = "$experiment\results\tuning\final"
$evaluation = "$experiment\build\archive-eval-$(Get-Date -Format yyyyMMdd-HHmmssfff)"
New-Item -ItemType Directory -Force "$experiment\build" | Out-Null
Copy-Item -LiteralPath $archive -Destination $evaluation -Recurse
& $imuPython "$experiment\tune_pair.py" evaluate --sweep-dir $evaluation
```

Forvent 75 testvinduer, tre seeds pr. variant og en `test_summary.json` i `$evaluation`. Brug `results/tuning/final/protocol.json` under `$experiment` til at finde PyTorch-version og device fra den oprindelige træning. Trænings- og evalueringsresultater kan variere med softwaremiljøet.

For at genskabe tuningforløbet fra træningsdataene kan du køre nedenstående. Hvert trin starter fra den bedste valideringsindstilling for den pågældende model fra forrige trin. `data.zip` og det gemte baseline-split læses automatisk.

```powershell
$tune = "$experiment\tune_pair.py"
$repro = "$experiment\build\tuning-repro-$(Get-Date -Format yyyyMMdd-HHmmssfff)"
$previous = @()
foreach ($axis in 'stride', 'delta-threshold', 'beta', 'lr', 'augmentation') {
    & $imuPython $tune sweep --sweep $axis @previous --epochs 20 --seeds 42 --output-dir "$repro\$axis"
    if ($LASTEXITCODE -ne 0) { throw "Forsøg fejlede for $axis" }
    $previous = @('--from-sweep', "$repro\$axis")
}
& $imuPython $tune sweep @previous --epochs 100 --seeds 43 44 45 --output-dir "$repro\final"
if ($LASTEXITCODE -eq 0) { & $imuPython $tune evaluate --sweep-dir "$repro\final" }
```

## 2. Eksportér HLS-IP'er til FPGA-buildene

Repoets IP-pakker ved `66f3348` har fire klasser. Generér femklasse-CNN og baseline-SNN fra vægtene i committen. Åbn **Kommandoprompt** med Vitis 2026.1. Kør kommandoerne i rækkefølge og fortsæt, når hver kommando er gennemført.

```bat
call "C:\AMDDesignTools\2026.1\Vitis\settings64.bat"
cd /d "C:\es_projects\mini_project\es-fir250\cnn"
vitis-run --mode hls --csim --config hls_config.cfg --work_dir build
v++ -c --mode hls --config hls_config.cfg --work_dir build
vitis-run --mode hls --package --config hls_config.cfg --work_dir build
cd ..\snn
vitis-run --mode hls --csim --config hls_config.cfg --work_dir build
v++ -c --mode hls --config hls_config.cfg --work_dir build
vitis-run --mode hls --package --config hls_config.cfg --work_dir build
```

Kopiér event-modellens arkiverede HLS-input til dens buildmappe i PowerShell. De stammer fra den samme event-model som det oprindelige board-replay.

```powershell
Set-Location "$root\es-snn-event\experiments\snn_event"
New-Item -ItemType Directory -Force .\build | Out-Null
Copy-Item .\results\hardware\event\hls_inputs\* .\build\
```

Kør derefter i **Kommandoprompt** med Vitis-miljøet indlæst.

```bat
cd /d "C:\es_projects\mini_project\es-snn-event\experiments\snn_event"
vitis-run --mode hls --csim --config hls_config.cfg --work_dir build/vitis
v++ -c --mode hls --config hls_config.cfg --work_dir build/vitis
vitis-run --mode hls --cosim --config hls_config.cfg --work_dir build/vitis
vitis-run --mode hls --package --config hls_config.cfg --work_dir build/vitis
```

Forvent 75 matchende vektorer i event C-sim, fire matchende vektorer i C/RTL-co-sim og en `component.xml` for hver IP. Se [AMD UG1399](https://docs.amd.com/r/2026.1-English/ug1399-vitis-hls/vitis-v-and-vitis-run-Commands).

Installér de pakkede IP'er i de to worktrees med PowerShell. Begge bruger den samme CNN. Eksisterende IP-mapper gemmes i en dateret mappe under `build/`.

```powershell
& {
    $ErrorActionPreference = 'Stop'
    $cnn = "$root\es-fir250\cnn\build\hls\impl\ip"
    $baseSnn = "$root\es-fir250\snn\build\hls\impl\ip"
    $eventSnn = "$root\es-snn-event\experiments\snn_event\build\vitis\hls\impl\ip"
    $null = Get-Item "$cnn\component.xml", "$baseSnn\component.xml", "$eventSnn\component.xml"
    foreach ($tree in 'es-fir250', 'es-snn-event') {
        $repo = Join-Path $root $tree
        $backup = New-Item -ItemType Directory -Path "$repo\build\ip-backup-$(Get-Date -Format yyyyMMdd-HHmmssfff)"
        $snn = if ($tree -eq 'es-fir250') { $baseSnn } else { $eventSnn }
        Move-Item -LiteralPath "$repo\pl\ip\imu_cnn", "$repo\pl\ip\imu_snn" -Destination $backup.FullName
        Copy-Item -LiteralPath $cnn -Destination "$repo\pl\ip\imu_cnn" -Recurse
        Copy-Item -LiteralPath $snn -Destination "$repo\pl\ip\imu_snn" -Recurse
        Select-String -Path "$repo\pl\ip\imu_cnn\drivers\imu_cnn_v1_0\src\ximu_cnn_hw.h", "$repo\pl\ip\imu_snn\drivers\imu_snn_v1_0\src\ximu_snn_hw.h" -Pattern 'DEPTH_LOGITS_OUT'
    }
}
```

Forvent dybde 5 for CNN og 9 for SNN i begge worktrees. SNN leverer fem scores og fire spiketællere.

## 3. Implementér begge DFX-konfigurationer i Vivado

Luk det åbne projekt inden hvert nyt build. Kør i **Tcl Console**. Brug først `es-fir250` og gentag med `es-snn-event` som `repo`.

```tcl
set repo {C:/es_projects/mini_project/es-fir250}
set dfx_filter fir
set modules {rm_snn imu_snn rm_cnn imu_cnn}
source [file join $repo pl vivado dfx_project.tcl]
```

1. Vent på `DFX: project ready`.
2. Højreklik `child_0_impl_1` under **Design Runs** og vælg **Launch Runs**. Vivado implementerer både parent- og child-konfigurationen.
3. Kontrollér `route_design Complete!` og WNS og WHS på mindst 0 ns ved 100 MHz for begge runs. Brug kolonnen **Configuration** til at identificere SNN-runnet.
4. Markér begge implementation runs og vælg **Generate Bitstream** eller **Generate Device Image**. Vent på `write_bitstream Complete!`.

Kør i samme Tcl Console.

```tcl
source [file join $repo pl vivado export_dfx.tcl]
source [file join $repo pl vivado report_rp.tcl]
```

Forvent `DFX: partial bitstreams written for: cnn snn` og en oprettet XSA. `pl/vivado/dfx_static_fir.xsa` og `ps/bitstreams/fir/cnn_partial.bin` og `snn_partial.bin` skal komme fra det samme worktree. `results/vivado_fir/util_rp_snn.rpt` giver ressourcerne i `pblock_rp`, og `results/vivado_fir/timing_snn.rpt` giver den routede timing. Se [AMD UG947](https://docs.amd.com/r/en-US/ug947-vivado-partial-reconfiguration-tutorial/Step-10-Implement-the-Configurations-and-Generate-Bitstreams).

## 4. Byg platformen og kør PS-appen i Vitis

Gentag for hvert worktree. Vælg dens mappe som Vitis-workspace.

1. Vælg **File → New Component → Platform**, navngiv `platform`, og vælg lokal `pl/vivado/dfx_static_fir.xsa`. Vælg `standalone`, `ps7_cortexa9_0` og **Generate boot artifacts**. Kør **Build** på platformen. Ved genbuild kan du bruge **Update XSA** på den eksisterende platform.
2. Sæt `domain_path` i `app_component/src/app.yaml` til den lokale platformsti `<worktree>/platform/export/platform/sw/standalone_ps7_cortexa9_0`. `UserConfig.cmake` angiver `IMU_MODEL_WINDOW_SAMPLES=250` og `../../ps/bitstreams/fir`.
3. Kør **Clean** og **Build** på `app_component`, så `app_component.elf` med de lokale delbitstreams linkes.
4. Sæt kortets bootvalg til JTAG, og forbind USB. Vælg **Run** og en lokal **Baremetal Debug**-konfiguration. Vælg **FSBL** som board-initialisering og brug `fsbl.elf` fra den lokale platform. Vælg det fulde bitstream fra `pl/vivado/dfx_fir/dfx_fir.runs/impl_1/dfx_static_wrapper.bit`. Sæt **Program Device** til og **Partial Bitstream** fra.

Forvent at LD1 lyser og LD0 blinker. `pc/imu_tool.py --port COM3 info` viser FIR, 250 samples og fem klasser. Kør værktøjet med `$imuPython` og den valgte port. Se [AMD UG1400](https://docs.amd.com/r/en-US/ug1400-vitis-embedded/Creating-a-Platform-Component-from-XSA).

## 5. Mål begge builds på samme kort

Programmer først baseline-buildet. Sæt SW1 lav og frigiv serieporten. Kør fra event-worktreets rod i PowerShell.

```powershell
Set-Location "$root\es-snn-event"
$measure = '.\experiments\snn_event\measure.py'
$replay = ".\experiments\snn_event\build\replay-$(Get-Date -Format yyyyMMdd-HHmmssfff)"
& $imuPython $measure run --variant base --port $imuPort --repeat 5 --out "$replay\base_replay.json"
```

Programmer derefter event-buildet fra event-worktreet. Behold samme PowerShell og mål event-varianten.

```powershell
& $imuPython $measure run --variant event --port $imuPort --repeat 5 --out "$replay\event_replay.json"
& $imuPython $measure compare "$replay\base_replay.json" "$replay\event_replay.json"
```

Forvent 75 testvinduer med fem gentagelser. Event-replay kontrollerer klasse, scores og tællere mod den gemte reference. Median, p95 og maksimum opgøres særskilt for Idle og gestus. DFX-indlæsning registreres separat.

## Fejlsøgning

| Symptom | Kontrollér |
| --- | --- |
| CNN/SNN har dybde 4/8 | Kopiér de nye femklasse-IP'er fra trin 2 inden Vivado-buildet. |
| SNN mangler i DFX-eksporten | Begge runs skal have `write_bitstream Complete!`. |
| Platform eller BSP mangler ved app-build | Byg den lokale platform og ret `domain_path` til worktreets eksporterede domæne. |
| `invalid command name "ps7_init"` | Vælg den lokale platforms FSBL i launch-konfigurationen. |
| Event-replay afviger fra referencen | Brug arkiverede event-HLS-input og det tilhørende event-build, inklusive ELF og fuldt bitstream. |
| Porten er optaget | Frigiv den fra dashboardet eller seriel terminal. |
