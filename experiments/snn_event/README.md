# Lokal sammenligning af to SNN'er

Forsøget tager udgangspunkt i commit `66f3348` med FIR, 250 samples og fem klasser. Det bruger gruppens gemte datasplit, stride og encoder-tærskler. Baseline og event får de samme 75 testvinduer i samme rækkefølge.

Event-modellen har biasfri FC/LIF-lag på 12 → 64 → 32 → 5. HLS kalder et lag ved indgående spikes og anvender lækage for de sampleintervaller, der er gået siden sidste kald. Fyring nulstiller membranen straks. De fem scores er outputspiketællinger. Ved nul outputspikes vælges Idle. Ved en lighed over nul vælges det laveste klasse-ID.

## 1. Opret den lokale forsøgsmappe

Kør fra den eksisterende Windows-mappe med baselinen. Gem stierne, så forsøget kan genbruge Python-miljøet og den 5-klassers CNN-IP fra baselinen.

```powershell
$baseRepo = (Resolve-Path .).Path
$imuPython = (Resolve-Path .\pc\.venv\Scripts\python.exe).Path
git fetch origin
git worktree add -b experiment/snn-event ..\Embedded-Systems-SNN-event 66f3348
Set-Location ..\Embedded-Systems-SNN-event
$eventRepo = (Resolve-Path .).Path
$eventPatch = "$env:USERPROFILE\Downloads\snn-event-experiment.patch"
git apply --check $eventPatch
if ($LASTEXITCODE -eq 0) { git apply $eventPatch }
```

Forvent en ny mappe med komponenten under `experiments/snn_event/`. Worktreet deler Git-historik med baselinen og har egne filer, Vitis-platform, Vivado-projekter og delbitstreams. Forsøgsoutput ligger under de eksisterende `build/`-mapper, som Git ignorerer.

## 2. Træn og eksportér event-modellen

Kør fra roden af event-worktreet.

```powershell
& $imuPython -m pip install -r .\pc\requirements.txt torch snntorch
& $imuPython .\experiments\snn_event\train_event.py
```

Træningen læser `data.zip` fra Git. Med `--data-root` kan du pege på en mappe med de samme klassemapper og `runs/`. Forvent 350 træningsvinduer, 75 valideringsvinduer og 75 testvinduer. Træneren kontrollerer de genskabte FIR-testvinduer mod baselinefilen og bruger den gemte rækkefølge til eksporten. En kort rørledningstest kan køres med `--epochs 2`. Brug fuld træning til sammenligningen.

Python træner med en surrogate gradient og per-sample lækage i flydende komma. Med nul bias og straks-reset danner stille trin ingen spikes, så lækagen kan slås sammen over en pause ved inferens. Efter hver epoke evaluerer en separat heltalsreference den springvise Q15-lækage med de kvantiserede vægte. Valideringen vælger checkpointet. `build/training.json` rapporterer testresultatet, klassefejl og aktive tidssteg per lag.

## 3. Byg event-IP'en i Vitis HLS

Åbn **Kommandoprompt**, indlæs Vitis 2026.1 og gå til `experiments\snn_event` i den nye mappe. Stierne her svarer til arbejdsområdet i trin 1.

```bat
call "C:\AMDDesignTools\2026.1\Vitis\settings64.bat"
cd /d "C:\es_projects\mini_project\Embedded-Systems-SNN-event\experiments\snn_event"
vitis-run --mode hls --csim --config hls_config.cfg --work_dir build/vitis
v++ -c --mode hls --config hls_config.cfg --work_dir build/vitis
vitis-run --mode hls --cosim --config hls_config.cfg --work_dir build/vitis
vitis-run --mode hls --package --config hls_config.cfg --work_dir build/vitis
```

C Simulation skal matche Python-referencens klasse og alle ni outputord på alle 75 vinduer. Co-simulation bruger fire ekstra måletilfælde med Idle, lav og høj encoderaktivitet samt et syntetisk tæt spikeinput. Brug rapportens cykeltal til at kontrollere, at de stille vinduer faktisk bliver hurtigere. [AMD HLS-kommandolinje](https://docs.amd.com/r/2026.1-English/ug1399-vitis-hls/Creating-HLS-Components-from-the-Command-Line) · [AMD om co-simulation](https://docs.amd.com/r/2026.1-English/ug1399-vitis-hls/Analyzing-RTL-Simulations)

Pakningen leverer `build/vitis/hls/impl/ip/component.xml`. HLS-toppen hedder `imu_snn` og bruger samme input- og outputgrænseflade som PS'ens almindelige SNN-valg.

## 4. Byg event-designet og kontrollér Pblock og timing

Brug PowerShell fra **event-worktreets rod**. Kopiér den færdige 5-klassers CNN-IP fra baselinen og den nye SNN-IP fra forsøget. Blokken gemmer de tidligere pakker uden for Vivados IP-repo.

```powershell
Set-Location $eventRepo
$baseCnn = Join-Path $baseRepo 'pl\ip\imu_cnn'
$eventSnn = Join-Path $eventRepo 'experiments\snn_event\build\vitis\hls\impl\ip'
Get-Item "$baseCnn\component.xml", "$eventSnn\component.xml" -ErrorAction Stop
$backup = New-Item -ItemType Directory ".\experiments\snn_event\build\ip-backup-$(Get-Date -Format yyyyMMdd-HHmmssfff)"
Move-Item .\pl\ip\imu_cnn (Join-Path $backup.FullName 'imu_cnn')
Move-Item .\pl\ip\imu_snn (Join-Path $backup.FullName 'imu_snn')
Copy-Item $baseCnn .\pl\ip\imu_cnn -Recurse
Copy-Item $eventSnn .\pl\ip\imu_snn -Recurse
Select-String -Path .\pl\ip\imu_cnn\drivers\imu_cnn_v1_0\src\ximu_cnn_hw.h, .\pl\ip\imu_snn\drivers\imu_snn_v1_0\src\ximu_snn_hw.h -Pattern 'DEPTH_LOGITS_OUT'
```

Forvent **5** for CNN og **9** for SNN. I Vivados Tcl Console opretter du FIR-projektet fra event-worktreets sti. [Projektets build-guide](../../build_guide.md)

```tcl
set repo {C:/es_projects/mini_project/Embedded-Systems-SNN-event}
set dfx_filter fir
set modules {rm_snn imu_snn rm_cnn imu_cnn}
source [file join $repo pl vivado dfx_project.tcl]
```

Implementér begge runs og generér bitstreams som i build-guiden. Kør de eksisterende scripts med begge runs færdige.

```tcl
source [file join $repo pl vivado export_dfx.tcl]
source [file join $repo pl vivado report_rp.tcl]
```

- **Pblock.** Åbn `results/vivado_fir/util_rp_snn.rpt`. Sammenlign brugte og tilgængelige LUT'er, FF'er, DSP'er og BRAM i `pblock_rp` med samme rapport fra baselinen. Vivados placerede og routede design afgør, om IP'en passer. [AMD om DFX-floorplan](https://docs.amd.com/r/2026.1-English/ug909-vivado-partial-reconfiguration/Manage-the-Reconfigurable-Partition-Floorplan)
- **Timing.** Åbn `timing_snn.rpt` og `timing_cnn.rpt`. Kontrollér samme **100 MHz** clock og `WNS ≥ 0`, `WHS ≥ 0` efter routing for begge runs. Ved timingfejl kan du bruge den kritiske sti til at finde, hvor event-kontrollen, lækagemultiplikationen eller en reduktion begrænser clocken. Ved pladsproblemer kan vi afprøve mindre unrolling i det relevante lag og måle effekten på cykeltallet. [AMD timingrapport](https://docs.amd.com/r/en-US/ug835-vivado-tcl-commands/report_timing_summary)

Åbn event-worktreet som Vitis-workspace. Byg en platform fra **dets** `dfx_static_fir.xsa`, tilpas den lokale `domain_path` i `app_component/src/app.yaml`, og kør Clean, Build og Run med det tilhørende fulde bitstream og FSBL. Forvent FIR, 250 samples og fem klasser i `imu_tool.py info`. Hvert build skal bruge sine egne matchende bitstreams, XSA og ELF.

## 5. Mål begge builds på samme kort

Hold SW1 lav og frigiv COM3. Kør begge målinger fra **event-worktreet**. `measure.py` sender samme FIR-vinduer til SNN-slotten i det build, som er programmeret på kortet.

1. Kør det færdige baseline-build i dets Vitis-workspace. Mål derefter fra event-worktreet.

   ```powershell
   & $imuPython .\experiments\snn_event\measure.py run --variant base --port COM3 --repeat 5
   ```

2. Kør event-buildet i dets Vitis-workspace. Mål event og sammenlign de to rapporter.

   ```powershell
   & $imuPython .\experiments\snn_event\measure.py run --variant event --port COM3 --repeat 5
   & $imuPython .\experiments\snn_event\measure.py compare .\experiments\snn_event\build\base_replay.json .\experiments\snn_event\build\event_replay.json
   ```

Event-målingen kontrollerer klassesvar, scores og tællere mod Python-referencen for hvert vindue. Sammenlign median, p95 og maksimum for Idle og gestus, og læs DFX-tiden særskilt. Brug også fejlraterne for gestus → Idle og Idle → gestus, klasseforvekslingsmatricen og Pblock-rapporterne til at vælge varianten.
