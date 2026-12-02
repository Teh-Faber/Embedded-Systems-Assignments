# Genskab tuningmetoden for CNN

SNN-forsøget holdt FIR, vindueslængde, split og evalueringsvinduer fast. Hver tuningrunde varierede én indstilling, valgte på valideringssættet og tog de valgte indstillinger videre. Den færdige sammenligning brugte tre nye seeds og det fælles testsæt.

## SNN-forsøget som skabelon

Screeningen brugte 20 epoker med seed 42, Adam, cross entropy, batchstørrelse 32 og 350 træningsvinduer pr. epoke. Begge modeller blev rangordnet efter balanceret fixed-point-nøjagtighed på samme 75 valideringsvinduer. Ved interesse for FPGA-match brugte vi deres respektive scores, middelværdi af membranen for baseline og spike-tælling for event.

| Runde | Kandidater | Baseline-valg | Event-valg |
| --- | --- | --- | --- |
| Træningsstride | 10, 2 | 10 | 10 |
| Encoder-tærskel | 0,35, 0,50, 0,65 gange træningsstd | 0,35 | 0,35 |
| β | 0,80, 0,90, 0,95 | 0,80 | 0,95 |
| Learning rate | 0,0005, 0,001, 0,002 | 0,002 | 0,001 |
| Augmentation | `off`, `mild`, `original` | `mild` | `off` |

Efter screening gen­trænede vi begge med de valgte indstillinger, 100 epoker og seeds 43, 44 og 45. Disse checkpoints blev evalueret på de samme 75 testvinduer i både flydende komma og fixed-point.

## 1. Lås data og vinduer

1. Brug FIR med seks akser, 250 samples og samme rækkefølge af klasser `circle`, `square`, `stroke`, `triangle`, `idle`.
2. Brug samme take-ID'er til træning, validering og test på tværs af de CNN-varianter, I sammenligner. Det tidligere forsøg brugte det gemte split pr. enkeltoptagelse. En måling på nye sessioner kan bruge en fælles `--split-manifest` med kolonnerne `take,group,split`. Hold hvert optagerun i ét split. I det nuværende datasæt skal der optages flere runs for `circle`, `square`, `stroke` og `triangle`, før alle klasser kan dækkes i tre grupperede splits.
3. Dan alle vinduer efter splitting. Hold validerings- og teststride på 10 og brug virkelige målinger der. Fit normaliseringens middelværdi og standardafvigelse pr. akse på de originale træningstakes og genbrug dem på validering og test.

Pilotdataene har 70 træningstakes. Stride 10 giver 350 kandidater, og stride 2 giver 1.568. Hvert vindue er stadig 250 samples. Med et træningsbudget på 350 vinduer pr. epoke ændres antallet af mulige startpositioner med stride. Udtag 350 kandidater uden gentagelse pr. epoke med en seedet sampler ved den tætte opskæring. Hold batchstørrelsen og dermed antallet af optimizer-opdateringer fast.

## 2. Gør træneren egnet til forsøgene

Ved `66f3348` understøtter `cnn/train_cnn.py` `--filter`, `--seed`, `--no-augment`, `--include-idle`, `--data-root` samt `--split-manifest` og `--split-by-run`. Den normale træning kombinerer augmentation med stride 2, bruger `cnn/trained_model` som output og evaluerer test ved afslutning.

For at genskabe metoden skal et CNN-forsøgsscript eller en udvidelse af `train_cnn.py` have selvstændige indstillinger for træningsstride, augmentation, learning rate, epoker og unik outputmappe. Tilføj en valideringstilstand, der gemmer checkpoints og rapporter, og en evalueringskommando, der indlæser de valgte checkpoints til testen. Gem datadigest, split, normalisering, seeds, epokebudget og softwareversion for hver kørsel. Brug `filters/take_loader.py` til FIR-data og augmentation.

Gem checkpointet med højeste balancerede valideringsnøjagtighed, med gestusnøjagtighed ved lighed, som i SNN-forsøget. Lås træningsbudget og LR-plan for en sweep. `train_cnn.py` bruger normalt `EarlyStopping` og `ReduceLROnPlateau` baseret på `val_loss`. Et fast antal opdateringer gør stride-forsøget sammenligneligt. Hvis I afprøver early stopping, registrér det faktiske antal epoker og opdateringer.

## 3. Kør en fælles første screening

Brug seed 42 og fx 20 epoker for hver kandidat. Start med CNN-arkitekturen fra committen. Tag den bedste valideringsindstilling videre efter hver runde.

| Runde | Kandidater | Hold fast |
| --- | --- | --- |
| Træningsstride | 10, 2 | 250 samples, antal updates, augmentation fra |
| Learning rate | 0,0001, 0,0003, 0,001 | Valgt stride og samme optimizer/LR-plan |
| Augmentation | `off`, `mild`, `original` | Valgt stride og learning rate |
| CNN-arkitektur, hvis I vil afprøve den | Fx bottleneck 8, 12, 16 eller kernel 3, 5 | Samme data og træningsmetode, én arkitekturændring ad gangen |

`mild` skalerer variationen omkring kanalens vinduesmiddelværdi med ±5 % og tilføjer Gauss-støj med standardafvigelse 1 % af træningsvinduernes kanalstandardafvigelse. `original` bruger ±10 % og 2 %. Træningsstride er afstanden mellem starten af 250-sample-vinduer. CNN-lagenes convolution- og pooling-stride er indstillinger i modellen.

SNN'ens encoder-tærskel og β hører til spike-encoder og LIF-neuroner. CNN-kandidater kan i stedet ændre læringshastighed, regulering, receptive field, kanalbredde eller klassifikationshoved. En ændring i CNN-lagenes størrelser eller pooling skal følges gennem vægteksport og HLS ved en senere FPGA-test.

## 4. Gen­træn og test de valgte konfigurationer

1. Lås valideringsvinderne, gen­træn med et længere, fælles budget, og brug fx de tre nye seeds 43, 44 og 45. I SNN-forsøget var budgettet 100 epoker.
2. Vælg et checkpoint pr. seed på valideringssættet. Kør derefter de valgte checkpoints på det fælles testsæt. Gem gennemsnit og standardafvigelse for accuracy, gestusnøjagtighed, Idle recall og en konfusionstabel pr. seed.
3. Brug samme evalueringsformat inden for en sammenligning. CNN-software kan evalueres i flydende komma. Hvis der er en valideret heltalsreference for CNN, rapportér også fixed-point på de samme vinduer. For en FPGA-sammenligning kan finalistens vægte eksporteres og kontrolleres i HLS C-sim før replay på kortet.

Den arkiverede SNN-runde kan bruges som eksempel på rapportstrukturen. Hver sweep har `protocol.json`, `validation.csv` og `ranking.json`. `final` har også checkpoints og `test_summary.json`.
