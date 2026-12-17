> Copia nel repo del work order dell'issue [#83](https://github.com/danielesalpietro/vMemoryFabric/issues/83), allineata al 2026-12-17. **La fonte di verità resta l'issue**: se le due divergono, vale l'issue.

# WORKORDER — colibri come related work diretto: confronto architetturale e misure sul ferro (Z8)

**Per:** una sessione Claude Code nuova, con accesso SSH al POD (`pod-a` = Z8 `berlin-3eie`).
**Da:** la sessione remota (claude.ai) che ha confrontato i due repo il 2026-12-17. Lavora solo via GitHub e non ha accesso al ferro.
**Data:** 2026-12-17
**Collegata a:** #32 (Marstrand, analisi lavori correlati), #79 (epic POD-2N), #57 (PMEM), #33 (offload su CPU; il kernel CPU è in #84)

---

## 0. Onboarding: da fare prima di tutto

Il progetto ha convenzioni nate da errori reali, già fatti e corretti. Prima di lanciare qualunque comando, leggi in quest'ordine:

1. **`README.md`**, poi **`osx-poc/CHANGELOG.MD`** (sezione `[Berg]` in cima) e **`osx-poc/LOGBOOK.md`** (entry più recenti).
2. **Epic #79 per intero.** La configurazione reale del POD è a due nodi, con RoCE. Sulla Z8 ora c'è la **RTX PRO 4000 Blackwell**, non più la 3090. Il PMEM fsdax sta sul **NUMA 1**, mentre GPU e NIC stanno sul NUMA 0. vMF è un **tenant** del POD gestito da `myhomelab`.
3. **#32 e i due report di Marstrand**: `osx-poc/reports/related_work_petals_exllama.md` e `component_reuse_analysis.md`. Il nuovo report deve seguire la stessa impostazione: affermazioni verificate sul codice sorgente, non sulla roadmap.
4. **`osx-poc/LOGBOOK_ISSUE33.MD`**, per il livello di rigore atteso su ogni numero.
5. **Il repo colibri**, [JustVugg/colibri](https://github.com/JustVugg/colibri), al commit `3f367b9` (v2.4.0, 2026-12-06). Leggi almeno `README.md` (sezioni *How it works*, *Benchmarks*, *Research*), `docs/tuning.md` (learning cache, `PILOT=1`), `docs/routing-telemetry.md`, `docs/multidisk.md`, `docs/benchmarking.md` e `docs/benchmarks.md`.

## 1. Contesto: l'analisi da cui si parte

colibri risolve lo stesso problema di vMF: dove tenere gli esperti di un MoE tra VRAM, RAM e disco, in base a quanto vengono usati. Però è un **motore di inferenza completo** in C puro, con 13 motori, backend CPU/CUDA/Vulkan/Metal, installazione in un passo e una community attiva. vMF invece è un **livello di ricerca sotto vLLM**, su un solo modello di riferimento (Mixtral-8x7B).

| Punto | colibri | vMF |
|---|---|---|
| Principio | il posizionamento cambia solo la velocità, mai precisione o router | GCSG accetta un degrado sotto il 2% su MMLU (esperti ombra INT4) |
| Calore degli esperti | LRU per layer + hot set appreso dall'uso (`.coli_usage`) + `REPIN` | EAT + politica SEE + PT-PEP (classificatore sul prompt) |
| Previsione | lookahead del router: 71,6% di recall del top-8 al layer successivo (GLM-5.2) | PT-PEP: 87,2% di hit rate, ma sulla stessa distribuzione |
| Disco | `pread` unica per esperto, pool di loader, `O_DIRECT`, mirror su più SSD (+37,5%) | `AsyncNVMeIO` su asyncio/aiofiles; `promote()` non ha chiamanti reali |
| PMEM/CXL | assente (Optane solo come SSD NVMe) | EMH-2 implementato (#7/PR #52), non collegato (#57) |
| Multi-nodo | modalità cluster locale | AER cross-nodo via RoCE (#78), da fare |

**Ipotesi di posizionamento da verificare, non da dare per buona:** sul fronte "esperti dal disco su hardware consumer" colibri è molto più avanti. Lo spazio originale di vMF sarebbe il livello di memoria per il serving su vLLM, con PMEM/CXL, shadow execution e disaggregazione su due nodi. Il report deve confermare o smentire questa tesi con i dati.

**Attenzione alle metriche non confrontabili.** 71,6% e 87,2% misurano cose diverse: recall per layer del top-k contro hit rate sul set di esperti a livello di prompt. Non metterli nella stessa colonna finché non sono misurati con la stessa definizione.

## 2. Il compito: cosa va misurato sul ferro

Nessuna modifica a `osx-poc/src/`, nessun pin toccato. Solo misure e analisi.

**M0. Calibrazione.** Compila colibri dai sorgenti al commit `3f367b9`, build CPU e CUDA, sulla Z8. Riproduci **un** numero già pubblicato da colibri sulla sua "machine D", che ha una RTX PRO 4000 Blackwell (verifica se la nostra è la stessa variante: la loro è SFF da 70 W). Usa Qwen3-Coder-30B-A3B UD-Q4_K_XL, decode e prefill con `coli serve` secondo `docs/benchmarking.md`. Se il numero non torna, riporta lo scarto e la causa probabile prima di andare avanti.

**M1. Disco: stesso NVMe, stessa dimensione di shard.** Confronta i GB/s effettivi:
- colibri che legge gli esperti dal disco: modello più grande della RAM che gli concedi, con `DIRECT=0` e `DIRECT=1`, hit rate della cache e byte letti per token;
- `bench_tier.py` di vMF, percorso NVMe→DDR4 (`AsyncNVMeIO`).

Cambia una variabile alla volta e registra lo stato della cache (fredda o calda). Obiettivo: quantificare quanto rende il percorso disco di vMF rispetto a un'implementazione matura sullo stesso hardware.

**M2. Località del routing di Mixtral, nelle metriche di colibri.** Prendi le tracce di routing per token che GCSG già passa all'EAT, su uno slice MMLU già usato come riferimento. Convertile nel formato di `.coli_usage` (vedi `docs/routing-telemetry.md`) e calcola la curva di copertura con `tools/usage_coverage.py`, con `--holdout` su uno slice separato. Domanda: Mixtral (8 esperti, top-2) ha esperti caldi abbastanza concentrati da giustificare un hot set appreso? Il controllo negativo è OLMoE, che colibri documenta come curva quasi piatta (colibri #864). Se le tracce non si possono estrarre senza toccare `src/`, fermati e segnalalo.

**M3. Un'unica definizione per la previsione.** Proponi una metrica comune, per esempio la recall del top-k al layer successivo, e stima con la stessa definizione dove arriva PT-PEP su Mixtral. Se serve codice nuovo in `src/`, limitati a descrivere il piano e aspetta conferma.

**M4. Facoltativo, solo con autorizzazione.** Il modo più economico per misurare il valore del PMEM come livello per gli esperti è puntare la cartella del modello di colibri sul mount fsdax, che sta sul NUMA 1. Va confrontato con NVMe e con la RAM, con l'affinità NUMA esplicita. **Il PMEM è conteso** (decisione 6 di #79 ancora da riconciliare): serve prima l'ok della sessione `hpc` di `myhomelab` e lo spazio libero va verificato.

**Deliverable:**
- `osx-poc/reports/related_work_colibri.md`, in italiano, con la stessa impostazione dei report di Marstrand: confronto verificato sul codice, cosa è riusabile (colibri è Apache 2.0), cosa vMF può ancora rivendicare come originale nel paper e cosa no;
- dati grezzi in `logs/z8_local/colibri_<AAAAMMGG>/`, con un `README.md` che descrive comandi, commit e stato della cache;
- una sezione datata su questa issue e un rimando in #32.

## 3. Dove salvare

Dati grezzi mai riassunti a memoria. Per ogni run registra: hardware, commit di entrambi i repo, modello, comando esatto, prompt, stato della cache, throughput, tempo al primo token, hit rate degli esperti, byte letti e un controllo di qualità. È lo stesso protocollo di colibri ed è compatibile con il nostro. I risultati negativi si archiviano come quelli positivi.

## 4. Regole del gioco (le solite, non opzionali)

- **Verifica prima di scrivere.** Ogni numero ha una fonte tracciabile: log, JSON o output di un comando. Ciò che non hai misurato tu in questa sessione va dichiarato come tale.
- **Misure discordanti:** riportale entrambe e segnala lo scarto. Non scegliere quella che sembra giusta.
- **Dati grezzi intatti byte per byte.** Se serve, aggiungi accanto una copia `*.clean.json` (convenzione in `logs/new_z8_bare_metal/README.md`).
- **Governance del POD.** Il POD è condiviso con altri work order: chiedi le finestre GPU alla sessione `hpc` e riusa gli script e le convenzioni del POD. Prima di scaricare modelli, verifica lo spazio su disco (Qwen3-Coder pesa 17,7 GB, OLMoE 14 GB). Registra il carico degli altri tenant con i sampler in `osx-poc/scripts/telemetry/`, perché le misure di banda ne risentono.
- **Git, direttiva del project owner (2026-12-17):** ogni modifica al codice va in un **branch separato**, uno per modifica, creato da `develop` aggiornato, con la **data del giorno come suffisso** nel nome, nel formato `-AAAAMMGG`. Esempio: `claude/wo83-colibri-calibrazione-20261217`. La data è quella del giorno in cui il branch viene creato, non quella di questo work order. Stessa convenzione per i branch che portano solo dati grezzi o report. Non riusare branch esistenti e non mettere due modifiche nello stesso branch. Fai push e lascia aprire la PR alla sessione con accesso a GitHub.
- **Niente scope aggiunto in silenzio.** Se emerge altro (per esempio un'idea da portare in vMF), segnalalo qui e aspetta conferma.

## 5. Dove riportare

Su questa issue, con sezioni datate ("Calibrazione", "Misure M1", …). Il kernel CPU (#33) non è compito di questa sessione: è in #84, con il suo work order. Se trovi dati utili anche lì, linkali senza duplicarli.

## Criteri di completamento

- M0 riprodotto, o scarto spiegato.
- M1 e M2 misurati, con dati grezzi archiviati.
- M3 almeno definita.
- Report scritto e posizionamento del paper aggiornato: lista di ciò che resta originale e di ciò che va citato come lavoro precedente.
