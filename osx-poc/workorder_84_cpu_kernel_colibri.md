> Copia nel repo del work order dell'issue [#84](https://github.com/danielesalpietro/vMemoryFabric/issues/84), allineata al 2026-12-17. **La fonte di verità resta l'issue**: se le due divergono, vale l'issue.

# WORKORDER — #33: i kernel CPU di colibri come riferimento per recuperare l'offload degli esperti su DDR4 (Z8)

**Per:** una sessione Claude Code nuova, con accesso SSH al POD (`pod-a` = Z8 `berlin-3eie`). È una sessione distinta da quella di #83 (colibri come lavoro correlato).
**Da:** la sessione remota (claude.ai) che ha confrontato i due repo il 2026-12-17. Lavora solo via GitHub e non ha accesso al ferro.
**Data:** 2026-12-17
**Collegata a:** #33 (offload su CPU), #45 (AVX-512/AMX sul pod H200), #53 (Vera Rubin), #79 (epic POD-2N: #33/#45 restano sulla Z8, la Z620 non è candidata)

---

## 0. Onboarding: da fare prima di tutto

1. **`README.md`**, poi **`osx-poc/CHANGELOG.MD`** (sezione `[Berg]`) e **`osx-poc/LOGBOOK.md`** (entry recenti).
2. **`osx-poc/LOGBOOK_ISSUE33.MD` per intero** (22 sessioni). È la storia di questo filone: correttezza chiusa, prestazioni aperte, CPU da 17 a 570 volte più lenta della GPU, GEMV su una riga limitata dalla banda di memoria.
3. **`logs/runpod_perf_framework_validation_20260817/COMPARISON_ANALYSIS.md`** e **`osx-poc/LOGBOOK_NEW_Z8.md`**, cioè le misure di banda RAM sui quattro host (la Z8 bare-metal era la più veloce).
4. **#33, #45, #53 ed epic #79 per intero.** La Z8 ha 2× Xeon Gold 6244 (AVX-512, senza AMX), 235 GB di DDR4 su **2 nodi NUMA**, e la RTX PRO 4000 sul NUMA 0.
5. **Il repo colibri**, [JustVugg/colibri](https://github.com/JustVugg/colibri), al commit `3f367b9` (v2.4.0): `docs/tuning.md` (sezione su OMP e team pinning), `c/qgemv.h`, `c/native_quant*.h`, `c/gsgemv.h`, `c/coli_team_pin.h`, `c/pin_pool.h`, più la sezione *How it works* del README (un esperto letto una sola volta per tutto il batch).

## 1. Contesto: l'analisi da cui si parte

Su #33 la conclusione corrente è che il forward CPU degli esperti è limitato dalla banda di memoria, e dunque strutturalmente lento. colibri però fa girare gli esperti su CPU a velocità utilizzabili, senza BLAS e con kernel C dedicati: 26–30 tok/s per Qwen3-Coder-30B-A3B e 22–23 tok/s per OLMoE, secondo il suo README. Non è una contraddizione diretta, perché modello, numero di esperti attivi e quantizzazione sono diversi. Però indica che **una parte del divario potrebbe dipendere dall'implementazione** (GEMV su una riga via PyTorch, dispatch Python, layout AWQ, affinità dei thread) e non dalla DDR4 in sé.

**La domanda di questa sessione:** dato il limite di banda misurato sulla Z8, quale frazione ne usa oggi il percorso CPU di vMF, e quale frazione raggiunge colibri sulla stessa macchina?

## 2. Il compito: cosa va misurato sul ferro

Nessuna modifica a `osx-poc/src/`, nessun pin toccato. Per B0–B3 **non serve la GPU** (torch su CPU basta), quindi non serve una finestra GPU. Serve invece una **finestra CPU quieta**, da concordare con la sessione `hpc`, perché misuri la banda.

**B0. Base di riferimento sull'host attuale.** Rilancia `make perf-test-hardware` e `perf-tuning-report`, con la banda RAM **per nodo NUMA**, e poi `bench_cpu_kernel.py` e `bench_route_forward.py` sulla forma reale di un esperto Mixtral (hidden 4096, intermediate 14336; w1/w3/w2). Dall'ultima misura sono cambiati l'host e la GPU, quindi i numeri vecchi non valgono come riferimento.

**B1. Una metrica sola.** La banda effettiva è data dai byte di pesi letti per forward di un esperto, divisi per il tempo. Va espressa come percentuale della banda misurata in B0, sullo stesso nodo NUMA. Tutti i confronti successivi si fanno in questa unità.

**B2. I kernel di colibri sulla stessa Z8.**
- Microbenchmark: un piccolo harness C che usa i kernel int4 di colibri (`qgemv.h` / `native_quant*.h`) sulla stessa forma di esperto Mixtral, con la stessa affinità di thread e lo stesso nodo NUMA. L'harness va tenuto fuori da `src/`, per esempio in `osx-poc/benchmarks/external/`, con l'attribuzione Apache 2.0.
- End-to-end: decode solo CPU di colibri su Qwen3-Coder-30B-A3B e su OLMoE, con i byte letti per token, così da ricavare la percentuale di banda anche lì.

**B3. Scomposizione del divario: una variabile per volta, nello stesso ordine e con dati grezzi per ognuna.**
1. affinità dei thread (`OMP_PROC_BIND=close`, `OMP_PLACES=cores`, un solo nodo NUMA contro due);
2. formato dei pesi: AWQ con gruppi da 128 contro il layout int4 di colibri, a parità di bit;
3. un esperto letto una volta per tutto il batch, contro una lettura per riga;
4. overhead di dispatch Python/torch: `bench_route_forward.py` lo misura già, va solo rimisurato sull'host attuale.

**B4. Stima e decisione, non implementazione.** Con la migliore percentuale di banda ottenuta, stima il costo per token degli esperti freddi di Mixtral su CPU e confrontalo con il trasferimento dell'esperto in VRAM (`promote_live_tensor`). Conclusione attesa: #33 resta "non utilizzabile in produzione", oppure diventa utilizzabile a queste condizioni. Qualunque prototipo in `src/` arriva solo dopo conferma esplicita.

**Deliverable:**
- dati grezzi in `logs/z8_local/cpu_kernel_colibri_<AAAAMMGG>/`, con un `README.md` che riporta comandi, commit, nodo NUMA e carico degli altri tenant;
- una sezione datata su #33 con la tabella B1–B3 in percentuale di banda;
- un aggiornamento di `LOGBOOK_ISSUE33.MD`.

## 3. Dove salvare

Dati grezzi mai riassunti a memoria. Per ogni run registra: commit di entrambi i repo, forma della matrice, formato dei pesi, thread, affinità, nodo NUMA, byte letti, tempo, percentuale di banda e un controllo numerico. Il controllo è la parità dell'output contro il riferimento CUDA AWQ già usato in #33, con la stessa tolleranza. Senza parità, il numero non conta.

## 4. Regole del gioco (le solite, non opzionali)

- **Verifica prima di scrivere.** Ciò che non hai misurato tu in questa sessione va dichiarato come tale.
- **Misure discordanti** (per esempio contro i numeri di #33 o di `COMPARISON_ANALYSIS.md`): riportale entrambe e segnala lo scarto.
- **Dati grezzi intatti byte per byte**, con eventuali copie `*.clean.json` accanto.
- **Governance del POD:** concorda la finestra con la sessione `hpc` e registra il carico degli altri tenant con `osx-poc/scripts/telemetry/`. Una misura di banda presa con un altro tenant attivo va marcata come tale.
- **Git, direttiva del project owner (2026-12-17):** ogni modifica al codice va in un **branch separato**, uno per modifica, creato da `develop` aggiornato, con la **data del giorno come suffisso** nel nome, nel formato `-AAAAMMGG`. Esempio: `claude/wo84-harness-qgemv-20261217`. La data è quella del giorno in cui il branch viene creato, non quella di questo work order. Stessa convenzione per i branch che portano solo dati grezzi o report. Non riusare branch esistenti e non mettere due modifiche nello stesso branch. Fai push e lascia aprire la PR alla sessione con accesso a GitHub.
- **Niente scope aggiunto in silenzio.** Il confronto architetturale con colibri è compito della issue gemella: se ti servono i suoi dati, linkali.

## 5. Dove riportare

Su #33 per i risultati, su questa issue per lo stato del work order, con sezioni datate.

## Criteri di completamento

- B0–B3 misurati sulla Z8 con dati grezzi archiviati e parità numerica verificata.
- Divario scomposto per singola variabile.
- B4 scritto come stima con una decisione proposta (sì, no, oppure a quali condizioni), in attesa di conferma.
