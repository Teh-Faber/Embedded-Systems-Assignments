# IMU-livevisning og Idle på PYNQ-Z2

Windows 11, Vivado/Vitis 2026.1, LSM6DSO32 og COM3. Guiden bygger en femklassers FIR-demo med de nuværende 200 samples pr. vindue.

## 1. Kør hjemmesiden på det nuværende build

Kør PowerShell fra repoets rod efter at have lagt den samlede patch ind. Genbrug dit eksisterende Python-miljø.

```powershell
Set-Location 'C:\es_projects\mini_project\Embedded-Systems-Assignments'
$imuPython = (Resolve-Path .\pc\.venv\Scripts\python.exe).Path
& $imuPython -m pip install -r .\pc\requirements-live.txt
& $imuPython .\pc\imu_live.py --port COM3
```

Åbn [IMU Live](http://127.0.0.1:8000). Sæt **SW1 lav**, vælg **Begge modeller → Anvend → Start på pc**, og bevæg IMU'en, når der står **Optager**. Forvent **200 / 200 samples** med logit-søjler for CNN og SNN. Det nuværende build viser fire klasser. Stop serveren med **Ctrl+C** for at frigive COM3, før du optager træningsdata.

Med den opdaterede PS-firmware kan du også sætte **SW1 høj** og starte via gyrotriggeren på kortet. Hold hånden stille kort, før du bevæger den. Siden viser **Optager → Resultat** ved en udløst gyrotrigger. Standardindstillingerne er høj tærskel 60 °/s, lav tærskel 30 °/s og 20 samples før triggeren. På det oprindelige firmware-build er Start på pc tilgængelig med SW1 lav.

## 2. Optag træningsdata

Montér sensoren på hånden som under gestus. Hold hånden i ro i tre sekunder under et Idle-take. Variér håndens stilling mellem takes, og optag også naturlige pauser og små bevægelser, der ikke er en af de fire gestusser. Brug samme sensorplacering ved test og træning.

```powershell
& $imuPython .\pc\imu_tool.py --port COM3 record --label idle --takes 7 --seconds 3 --auto
```

Gem hvert take med **Enter**, eller brug **Space** til at tage det om. Gentag i mindst tre separate optageruns med forskellige sessioner. Lav også adskilte runs for `circle`, `square`, `stroke` og `triangle`. Et run er én kørt `record`-kommando med dens gemte takes. Behold `runs/<run>/stream.csv` og `run.json`, så filtreringen kan genskabes fra rådata. `data.zip` kan bruges som pilotdata for de fire gestusklasser. Det er nødvendigt med yderligere optageruns for at have mindst ét run pr. klasse i hvert split.

```powershell
& $imuPython .\pc\imu_tool.py check .\data\imu\idle
```

Forvent `PASS` for optagelserne. Kontrollér også de fire gestusmapper, før du træner.

## 3. Træn CNN og SNN i Python

Installér træningspakkerne i venv. Brug derefter samme datasplit i begge kommandoer. `--include-idle` træner det femte output med klasse-ID 4. Med `--split-by-run` holdes hele optageruns samlet, og vinduer dannes efter splittet.

```powershell
& $imuPython -m pip install tensorflow scikit-learn torch snntorch tqdm
$env:MPLBACKEND = 'Agg'
& $imuPython .\cnn\train_cnn.py --filter fir --seed 42 --no-augment --include-idle --split-by-run
& $imuPython .\snn\snn_mlp.py --filter fir --seed 42 --no-augment --include-idle --split-by-run
```

Ved data uden for `data/imu/` kan du tilføje `--data-root` med den samme mappe i begge kommandoer. Vil du dele efter hele sessioner eller deltagere på tværs af klasser, kan du give begge scripts den samme `--split-manifest <csv>` i stedet for `--split-by-run`. Format og valideringsbaseret SNN-tuning er beskrevet i [SNN-træningsguiden](../snn/README.md).

Forvent `idle` i train, val og test. Sammenlign `cnn/trained_model/reports/split.json` med `snn/snn_mlp_model/reports/split.json` og tjek de to headere i PowerShell.

```powershell
Select-String .\cnn\trained_model\weights_cstyle_folded\model_config.h -Pattern 'CNN_WINDOW|CNN_CLASSES'
Select-String .\snn\snn_mlp_model\models\fpga_export\fpga_weights.h -Pattern '^#define (WINDOW|NUM_CLASSES|SNN_BETA_Q15) '
```

Forvent `CNN_CLASSES 5`, `NUM_CLASSES 5` og `WINDOW 200` i de respektive headere. Begge træningsscripts skriver testvektorer og vægte til de mapper, HLS-projekterne allerede læser. Hvis du har valgt en model med tuning, skal vægte og testvektorer fra det samme valgte run lægges ind sammen som vist i SNN-guiden.

## 4. Eksportér de to HLS-IP'er

Åbn **Kommandoprompt** med Vitis 2026.1. Kør én kommando ad gangen. Fortsæt med næste kommando, når den foregående er gennemført.

```bat
call "C:\AMDDesignTools\2026.1\Vitis\settings64.bat"
cd /d "C:\es_projects\mini_project\Embedded-Systems-Assignments\cnn"
vitis-run --mode hls --csim --config hls_config.cfg --work_dir build
v++ -c --mode hls --config hls_config.cfg --work_dir build
vitis-run --mode hls --package --config hls_config.cfg --work_dir build
xcopy /E /I /Y "build\hls\impl\ip\*" "..\pl\ip\imu_cnn\"
cd ..\snn
vitis-run --mode hls --csim --config hls_config.cfg --work_dir build
v++ -c --mode hls --config hls_config.cfg --work_dir build
vitis-run --mode hls --package --config hls_config.cfg --work_dir build
xcopy /E /I /Y "build\hls\impl\ip\*" "..\pl\ip\imu_snn\"
```

I Vitis Unified IDE er de tilsvarende handlinger **C Simulation**, **C Synthesis** og **Package** for hvert HLS-component med dets `hls_config.cfg`. Forvent en gennemført C-simulation med de nye vektorer og en eksporteret `component.xml` i hver IP-mappe. [AMD UG1399](https://docs.amd.com/r/2026.1-English/ug1399-vitis-hls/vitis-v-and-vitis-run-Commands)

Tilbage i PowerShell fra repoets rod.

```powershell
Select-String -Path .\pl\ip\imu_cnn\drivers\imu_cnn_v1_0\src\ximu_cnn_hw.h, .\pl\ip\imu_snn\drivers\imu_snn_v1_0\src\ximu_snn_hw.h -Pattern 'LOGITS_OUT_(BASE|DEPTH)'
```

Forvent dybde **5** for CNN og **9** for SNN, der har fem logits og fire spiketællere. PS-appen bruger registeradresserne fra de pakkede IP-headere.

## 5. Genbyg den valgte FIR-konfiguration i Vivado

Luk den gamle Vivado-projektfil. Kør i **Tcl Console**.

```tcl
set repo {C:/es_projects/mini_project/Embedded-Systems-Assignments}
set dfx_filter fir
set modules {rm_snn imu_snn rm_cnn imu_cnn}
source [file join $repo pl vivado dfx_project.tcl]
```

Forvent `DFX: project ready`. SNN står først, fordi den skal bruge det bredeste AXI-kontrolinterface.

1. Højreklik på `child_0_impl_1` i **Design Runs** og vælg **Launch Runs**. Vent, til både `impl_1` og child-run viser `route_design Complete!` og WNS og WHS er mindst nul.
2. Markér begge runs og vælg **Generate Bitstream → OK**. Vent på `write_bitstream Complete!` for begge. [AMD UG947](https://docs.amd.com/r/2026.1-English/ug947-vivado-partial-reconfiguration-tutorial/Step-10-Implement-the-Configurations-and-Generate-Bitstreams)
3. Kør eksporten i **Tcl Console**.

```tcl
source [file join $repo pl vivado export_dfx.tcl]
```

Forvent, at `DFX: partial bitstreams written for:` nævner både `cnn` og `snn`. Tjek nye tidsstempler for XSA og begge delbitstreams.

```powershell
Get-Item .\pl\vivado\dfx_static_fir.xsa, .\ps\bitstreams\fir\cnn_partial.bin, .\ps\bitstreams\fir\snn_partial.bin |
    Select-Object Name, Length, LastWriteTime
```

## 6. Byg, kør og test i Vitis

1. I `platform` åbn **Settings → vitis-comp.json → Update XSA**. Vælg den nye `pl/vivado/dfx_static_fir.xsa` og tryk **Build**. Forvent `Platform Build Finished successfully`.
2. Kontrollér `../../ps/bitstreams/fir` i `app_component/src/UserConfig.cmake` og din lokale `domain_path` i `app_component/src/app.yaml`. Vælg **`app_component` → Clean → Build**. Forvent `Build Finished successfully`.
3. Brug din fungerende **FSBL-launch** med den nybyggede `fsbl.elf`. Sæt **Bitstream File** til `pl/vivado/dfx_fir/dfx_fir.runs/impl_1/dfx_static_wrapper.bit`. Slå **Init With FSBL** og **Program Device** til. Lad **Partial Bitstream** være slået fra. Med bootjumperen på **JTAG**, tryk **Run**. Forvent LD1 tændt og LD0 blinkende.

Sæt **SW1 lav**, og kør i PowerShell med COM3 fri.

```powershell
& $imuPython .\pc\imu_tool.py --port COM3 info
& $imuPython .\pc\imu_live.py --port COM3
```

Forvent `app_version 3`, `n_classes 5`, `n_samples 200`, `filter fir` og `imu_ok True`. Vælg **Begge modeller → Anvend → Start på pc** på [IMU Live](http://127.0.0.1:8000). Test først en gestus og derefter et vindue, hvor hånden holdes i ro. Begge resultater skal have fem logits. Den valgte klasse afhænger af modellerne. Gentag med flere stillinger for at måle, hvor ofte Idle klassificeres korrekt.

Brug også replay med SW1 lav, efter at du har lukket serveren med **Ctrl+C**.

```powershell
& $imuPython .\pc\replay_test.py --port COM3 --models both
```

Replay skal vise testvinduer med fem klasser og en konfusionsmatrix for hver model. Benyt Idle-rækken til at se, hvilke bevægelser modellerne eventuelt forveksler med stilstand.

### Længere modellvinduer

Til 400 samples skal I optage længere takes, eksempelvis `--seconds 5`, og køre `& $imuPython .\filters\design_filters.py --n-samples 400 --window-s 4 --no-plot` med jeres eksisterende ODR og filterindstillinger. Begge træningsscripts læser vindueslængden fra `filters/filters.json`. Træn begge modeller og eksportér IP'erne igen. Sæt `"IMU_MODEL_WINDOW_SAMPLES=400"` i `USER_COMPILE_DEFINITIONS` i `app_component/src/UserConfig.cmake` og genbyg Vivado og Vitis. Forvent ca. 4,04 s pr. vindue ved 98,95 Hz.
