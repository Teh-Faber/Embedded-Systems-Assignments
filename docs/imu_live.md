# IMU-livevisning og Idle på PYNQ-Z2

Windows 11, Vivado/Vitis 2026.1, LSM6DSO32 og COM3. Demoen på main bruger CNN og Event-SNN med FIR, 250 samples pr. vindue og fem klasser.

## 1. Kør hjemmesiden på det programmerede kort

Genbrug dit Python-miljø og kør PowerShell fra repoets rod. Følg [build-guiden](../build_guide.md), trin 3–5, for at programmere FIR250-buildet.

```powershell
Set-Location 'C:\es_projects\mini_project\Embedded-Systems-Assignments'
$imuPython = (Resolve-Path .\pc\.venv\Scripts\python.exe).Path
& $imuPython -m pip install -r .\pc\requirements-live.txt
& $imuPython .\pc\imu_live.py --port COM3
```

Åbn [IMU Live](http://127.0.0.1:8000). Sæt **SW1 lav**, vælg **Begge modeller → Anvend → Start på pc**, og bevæg IMU'en, når der står **Optager**. Forvent **250 / 250 samples** med fem klassescores for CNN og Event-SNN. Stop serveren med **Ctrl+C** for at frigive COM3, før du optager træningsdata.

Med den opdaterede PS-firmware kan du også sætte **SW1 høj** og starte via gyrotriggeren på kortet. Hold hånden stille kort, før du bevæger den. Siden viser **Optager → Resultat** ved en udløst gyrotrigger. Standardindstillingerne er høj tærskel 60 °/s, lav tærskel 30 °/s og 20 samples før triggeren. På det oprindelige firmware-build er Start på pc tilgængelig med SW1 lav.

## 2. Optag træningsdata

Montér sensoren på hånden som under gestus. Hold hånden i ro i tre sekunder under et Idle-take. Variér håndens stilling mellem takes, og optag også naturlige pauser og små bevægelser, der ikke er en af de fire gestusser. Brug samme sensorplacering ved test og træning.

```powershell
& $imuPython .\pc\imu_tool.py --port COM3 record --label idle --takes 7 --seconds 3 --auto
```

Gem hvert take med **Enter**, eller brug **Space** til at tage det om. Gentag i mindst tre separate optageruns med forskellige sessioner. Lav også adskilte runs for `circle`, `square`, `stroke` og `triangle`. Et run er én kørt `record`-kommando med dens gemte takes. Behold `runs/<run>/stream.csv` og `run.json`, så filtreringen kan genskabes fra rådata. `data.zip` indeholder det femklassers `data/imu_v2`-datasæt, som main-modellen bruger.

```powershell
& $imuPython .\pc\imu_tool.py check .\data\imu\idle
```

Forvent `PASS` for optagelserne. Kontrollér også de fire gestusmapper, før du træner.

## 3. Byg CNN og Event-SNN

Følg [build-guiden](../build_guide.md), trin 3–5, for HLS, Vivado og Vitis. main har de valgte Event-SNN-vægte i `snn/event_model/event_weights.h`. Pak begge HLS-IP'er på ny, og byg Vitis-platformen fra den nye XSA. Trin 7 bruger det fælles `imu_v2`-split, hvis CNN og Event-SNN skal måles på de samme testvinduer.

## 4. Kør og test FIR250-buildet

Efter Vitis-launch i build-guidens trin 5 forventes LD1 tændt og LD0 blinkende. Sæt **SW1 lav**, og kør i PowerShell med COM3 fri.

```powershell
& $imuPython .\pc\imu_tool.py --port COM3 info
& $imuPython .\pc\imu_live.py --port COM3
```

Forvent `app_version 3`, `n_classes 5`, `n_samples 250`, `filter fir` og `imu_ok True`. Vælg **Begge modeller → Anvend → Start på pc** på [IMU Live](http://127.0.0.1:8000). Test først en gestus og derefter et vindue, hvor hånden holdes i ro. Begge resultater skal have fem klassescores. Event-SNN viser antallet af outputspikes pr. klasse. Den valgte klasse afhænger af modellerne. Gentag med flere stillinger for at måle, hvor ofte Idle klassificeres korrekt.

Brug også replay med SW1 lav, efter at du har lukket serveren med **Ctrl+C**.

```powershell
& $imuPython .\pc\replay_test.py --port COM3 --models both
```

Replay skal vise testvinduer med fem klasser og en konfusionsmatrix for hver model. Benyt Idle-rækken til at se, hvilke bevægelser modellerne eventuelt forveksler med stilstand.

Brug `--paired` til replay efter CNN er trænet med `snn/event_model/split.csv`. Se [build-guidens trin 7](../build_guide.md#7-compare-cnn-and-event-snn-on-paired-windows) for kommandoerne.
