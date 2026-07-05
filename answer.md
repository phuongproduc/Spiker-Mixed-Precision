# Design Space Exploration Framework — Long-Term Architecture

## 0. The Full DSE Vision

Before comparing architectures, the target system must be defined. The complete DSE framework has these responsibilities:

```
┌──────────────────────────────────────────────────────────────────┐
│                     DSE Controller                               │
│  ┌──────────┐  ┌────────────┐  ┌──────────┐  ┌──────────────┐   │
│  │  Search   │  │  Evaluate  │  │  Measure │  │  Results     │   │
│  │  Strategy │─►│  (sim+syn) │─►│  Metrics │─►│  Database    │   │
│  └──────────┘  └────────────┘  └──────────┘  └──────────────┘   │
│       │               │               │                          │
│       ▼               ▼               ▼                          │
│  ┌──────────┐  ┌────────────┐  ┌──────────────┐                  │
│  │ Design   │  │  Spiker    │  │  Accuracy    │                  │
│  │ Space    │  │  Pipeline  │  │  LUTs/FFs    │                  │
│  │          │  │ (train→    │  │  DSP/BRAM    │                  │
│  │          │  │  gen→syn)  │  │  Power       │                  │
│  │          │  │            │  │  Latency     │                  │
│  └──────────┘  └────────────┘  └──────────────┘                  │
└──────────────────────────────────────────────────────────────────┘
```

### Design Space Dimensions (not exhaustive)

| Dimension | Type | Example Values |
|---|---|---|
| Layer count | Categorical/Integer | 2–10 |
| Neurons per layer | Integer (per layer) | 10–1024 |
| Neuron model | Categorical (per layer) | IF, LIF, Syn, RIF, RLIF, RSyn |
| Reset mechanism | Categorical (per layer) | zero, subtract, none |
| Membrane bitwidth | Integer (per layer) | 4–16 |
| Weight bitwidth | Integer (per layer) | 2–16 |
| Fractional precision | Integer (per layer) | 0–6 |
| Beta/Alpha decay | Float (per layer) | 0.1–0.999 |
| Threshold | Float (per layer) | 0.1–10.0 |
| Learnable params | Bool (per layer) | True/False |
| Multi-cycle vs streaming | Categorical | cycle_count variable |
| Input encoding | Categorical | rate, temporal, delta |
| Training hyperparams | Float/Int | lr, batch, epochs |

### Key Architectural Requirements

1. **Composable dimensions** — adding a new knob must not require rewriting the framework
2. **Pluggable search algorithms** — grid search, random, Bayesian, evolutionary, RL
3. **Multi-objective metrics** — accuracy + area + power + latency
4. **Caching/reuse** — identical design points should not be re-evaluated
5. **Fault tolerance** — a single synthesis failure should not crash the whole search
6. **Incremental adoption** — must integrate into the existing codebase without a rewrite
7. **Reproducibility** — every result must be traceable to a specific design point

---

## 1. Architecture Proposal A: Monolithic Config + Grid Search Extension

### Structure

```
search.py              ← one script, hard-coded loop
dse_config.py          ← one massive dict with all dimensions
optimizer.py (patched) ← grid search reads dse_config directly
```

The entire DSE is expressed as a single nested configuration dict consumed by `Optimizer.optimize()`:

```python
dse_config = {
    "layers": [
        {"neurons": [64, 128], "model": ["lif", "if"], "bitwidth": [8, 16], "weights_bw": [4, 8]},
        {"neurons": [10], "model": ["lif"], "bitwidth": [8, 16], "weights_bw": [4, 8]},
    ],
    "search": {"type": "grid"},
    "objectives": ["accuracy", "lut_count", "power"]
}
```

The search is an N-deep nested loop inside `Optimizer.optimize()`. Each candidate design is constructed by patching the `optim_config` and `net_dict` before calling `build_quant_snn()` → `evaluate()`.

### Advantages

- **Minimal code change** — extends the existing `Optimizer` class without new abstractions
- **No new files** — everything stays inside `optimizer.py` and `vhdl_generator.py`
- **Lowest initial effort** — a single engineer can implement in days
- **Easy to debug** — everything is in one place

### Disadvantages

- **Not extensible** — adding a new dimension (e.g., neuron model selection) requires editing the nested loop and every function it calls
- **No separation of concerns** — search logic, config parsing, evaluation, and result collection are interleaved
- **No caching** — identical (or symmetrically equivalent) design points are re-evaluated
- **Grid-only** — random, Bayesian, or evolutionary search requires rewriting the loop structure
- **No fault tolerance** — one synthesis crash restarts the entire search or requires manual checkpointing
- **Hard to parallelize** — the single-threaded loop cannot dispatch independent evaluations to worker processes
- **No result persistence** — results live in `logging.info()` output, not a queryable database
- **Testing impossible** — no seams for unit-testing individual concerns

### When to Choose This

Only if the project needs a prototype in < 1 week and will be rewritten later. Not suitable as a long-term architecture.

---

## 2. Architecture Proposal B: Strategy + Pipeline (Recommended)

### Structure

```
dse/
├── __init__.py
├── controller.py          ← orchestrates the full loop
├── design_space.py        ← defines what can vary
├── design_point.py        ← a single candidate (immutable)
├── search/
│   ├── __init__.py
│   ├── strategy.py        ← abstract base
│   ├── grid.py            ← grid search
│   ├── random.py          ← random sampling
│   ├── bayesian.py        ← Bayesian optimization
│   └── evolutionary.py    ← genetic algorithm
├── pipeline/
│   ├── __init__.py
│   ├── evaluator.py       ← abstract base for pipeline stages
│   ├── train.py           ← call existing Trainer
│   ├── quantize.py        ← call existing Quantizer
│   ├── vhdl_gen.py        ← call existing VhdlGenerator
│   ├── simulate.py        ← call VHDL simulation
│   └── synthesize.py      ← call Vivado/GHDL
├── metrics/
│   ├── __init__.py
│   ├── accuracy.py
│   ├── area.py            ← LUT/FF/DSP/BRAM from synthesis reports
│   ├── power.py
│   └── latency.py
├── storage/
│   ├── __init__.py
│   ├── repository.py       ← abstract storage
│   ├── sqlite_repo.py      ← local results DB
│   └── pandas_repo.py      ← in-memory DataFrame
└── results/
    └── reporter.py         ← summary, Pareto front, plots
```

### Key Interfaces

**`DesignSpace`** — declares the dimensions and their ranges/types:

```python
class DesignSpace:
    def dimensions(self) -> list[Dimension]: ...
    def sample(self, strategy: SearchStrategy, n: int) -> list[DesignPoint]: ...
    def is_valid(self, point: DesignPoint) -> bool: ...
```

**`DesignPoint`** — immutable representation of a single candidate:

```python
@dataclass(frozen=True)
class DesignPoint:
    id: str  # hash(content) → unique, deterministic
    layers: tuple[LayerConfig, ...]  # one per layer
    training_config: TrainingConfig
    hardware_config: HardwareConfig
```

**`SearchStrategy`** — abstract strategy for generating candidates:

```python
class SearchStrategy(ABC):
    def suggest(self, space: DesignSpace, history: ResultDB) -> list[DesignPoint]: ...
    def name(self) -> str: ...
```

**`PipelineStage`** — composable evaluation step:

```python
class PipelineStage(ABC):
    def run(self, point: DesignPoint) -> StageResult: ...
    def rollback(self, point: DesignPoint) -> None: ...
```

**`DseController`** — runs the loop:

```python
class DseController:
    def __init__(self, space, strategy, pipeline, storage):
        ...
    def run(self, iterations: int) -> ResultSet:
        for i in range(iterations):
            candidates = self.strategy.suggest(self.space, self.storage)
            for point in candidates:
                result = self.pipeline.evaluate(point)
                self.storage.save(point, result)
        return self.storage.summary()
```

### Data Flow

```
SearchStrategy.suggest()
    │
    ▼
DesignPoint(id=hash(...), layers=[L0Config, L1Config], ...)
    │
    ▼
Pipeline.evaluate(point)
    ├── Train(point)        → Trained weights
    ├── Quantize(point)     → Quantized model
    ├── VhdlGen(point)      → VHDL files
    ├── Simulate(point)     → Accuracy
    └── Synthesize(point)   → LUT/FF/DSP/BRAM/Power
    │
    ▼
Result(design_point_id, accuracy, lut, ff, dsp, bram, power, latency)
    │
    ▼
Storage.save()
    │
    ▼
SearchStrategy.suggest(..., history=storage)  ← informed by results
```

### Incremental Integration into Spiker

The key insight is that the DSE framework **wraps** existing code without replacing it:

| DSE Module | Wraps Existing | Integration Point |
|---|---|---|
| `dse/pipeline/train.py` | `Trainer.train()` | Takes `DesignPoint` → calls existing `NetBuilder` + `Trainer` |
| `dse/pipeline/quantize.py` | `Optimizer.build_quant_snn()` → `evaluate()` | Translates `DesignPoint.layers[i].bitwidth` → per-layer `optim_config` |
| `dse/pipeline/vhdl_gen.py` | `VhdlGenerator.generate()` | Passes per-layer precision from `DesignPoint` |
| `dse/pipeline/simulate.py` | `NetworkSimulator.simulate()` | Already exists in `network.py` |
| `dse/pipeline/synthesize.py` | `vhdl.py:fast_compile/elaborate` + TCL scripts | Wraps existing subprocess calls |
| `dse/storage/` | None (new) | New tables: `design_points`, `results`, `metrics` |
| `dse/search/` | None (new) | New strategies replace inline loops |

**No existing file is modified** during Phase 1 integration. The DSE controller calls existing APIs through adapters.

**Phase 2**: After the DSE framework is stable, refactor `Optimizer.optimize()` to delegate internally to the DSE framework, making the old API a thin wrapper.

### Advantages

- **Clean separation of concerns** — search, evaluation, measurement, and storage are independent
- **Pluggable strategies** — add a new search algorithm by writing one class
- **Composable dimensions** — add a new knob by adding one field to `LayerConfig`
- **Caching built-in** — `DesignPoint.id` = `hash(content)` → deduplication is automatic
- **Fault tolerance** — each `DesignPoint` evaluation is independent; failures are caught per-point
- **Parallelization** — `Pipeline.evaluate()` is trivially parallelizable per `DesignPoint`
- **Testable** — each strategy, stage, and metric can be unit-tested independently
- **Result persistence** — SQLite database enables querying ("show all points with accuracy > 90%")
- **Reproducibility** — every result is linked to a deterministic `DesignPoint.id`
- **Multi-objective** — `ResultSet` supports Pareto front extraction, scatter matrices, etc.

### Disadvantages

- **More files** — ~15 new files creates a new `dse/` package
- **Higher initial effort** — ~1-2 weeks for a working DSE loop (vs. days for Proposal A)
- **Abstraction overhead** — simple grid search requires instantiating multiple classes
- **Learning curve** — new contributors must understand the Strategy and Pipeline patterns
- **Over-engineering risk if DSE stays small** — if only 2 dimensions are ever explored, this is heavy

---

## 3. Architecture Proposal C: Plugin-Event Architecture

### Structure

```
dse/
├── registry.py              ← plugin registry (decorator-based)
├── events.py                ← event bus
├── controller.py            ← lightweight event dispatcher
├── plugins/
│   ├── search_grid.py       ← @register("search") plugin
│   ├── search_random.py     ← @register("search") plugin
│   ├── metric_accuracy.py   ← @register("metric") plugin
│   ├── metric_area.py       ← @register("metric") plugin
│   ├── export_vhdl.py       ← @register("stage") plugin
│   └── ...
├── hooks/
│   ├── on_design_start.py
│   ├── on_design_complete.py
│   └── on_search_complete.py
└── storage/
    └── ...
```

### Event Flow

```
1. controller.run()
2.   emit("search.start", space)
3.   emit("candidate.generated", design_point)
4.   emit("pipeline.start", design_point)
5.     emit("stage.train", design_point)
6.     emit("stage.quantize", design_point)
7.     emit("stage.vhdl", design_point)
8.     emit("stage.simulate", design_point)
9.     emit("stage.synthesize", design_point)
10.    emit("metrics.collect", design_point)
11.    emit("pipeline.complete", result)
12.  emit("candidate.evaluated", result)
13.  emit("search.iteration", iteration_data)
14.  emit("search.complete", final_results)
```

Plugins register handlers for events they care about:

```python
@register("stage")
class VhdlExportPlugin:
    def __init__(self):
        events.on("stage.vhdl", self.generate)

    def generate(self, design_point):
        # call existing VhdlGenerator
        ...
```

### Advantages

- **Maximum extensibility** — adding a new dimension means writing a plugin and registering it
- **Decoupled** — plugins have zero knowledge of each other
- **Dynamic composition** — the user selects plugins at runtime: `dse.run(plugins=[GridSearch, AreaMetric, ...])`
- **Middleware potential** — plugins can transform events (e.g., a caching plugin intercepts `stage.vhdl` and returns cached output)
- **Third-party extensible** — external users can write plugins without forking Spiker

### Disadvantages

- **Event spaghetti** — with 15+ events, debugging the "who called what" chain becomes very difficult
- **No compile-time safety** — an event handler that expects `DesignPoint` but receives `Result` fails at runtime
- **Performance overhead** — event dispatch is not free
- **Testing complexity** — plugins may trigger each other through events, requiring integration tests
- **Over-engineered** — for a project with ~4 contributors, the plugin abstraction adds maintenance burden without proportional benefit
- **Not incremental** — the event system is an all-or-nothing architectural commitment
- **Difficult to integrate into existing code** — the existing `Optimizer` loop is imperative, not event-driven. Bridging the two styles requires adapters that become the most complex code in the system.

### When to Choose This

Only if the project expects 10+ external contributors writing custom evaluation plugins, or if the DSE framework itself is the product being sold. For a research project with a small core team, this is over-engineered.

---

## 4. Architecture Comparison Summary

| Criterion | A: Monolithic | B: Strategy+Pipeline | C: Plugin-Event |
|---|---|---|---|
| **Initial effort** | 2–3 days | 1–2 weeks | 3–4 weeks |
| **Extensibility** | Poor | Good | Excellent |
| **Testability** | Poor | Good | Fair |
| **Fault tolerance** | None | Built-in | Plugin-dependent |
| **Caching** | Manual | Built-in (hash-based) | Plugin-dependent |
| **Parallelization** | Hard | Easy (per-point) | Moderate |
| **Integration ease** | Trivial (modify in place) | Good (wrap, don't replace) | Hard (paradigm mismatch) |
| **Code complexity** | Low | Moderate | High |
| **Long-term maintenance** | Poor | Good | Fair |
| **Learning curve** | Low | Moderate | High |
| **Result persistence** | None | SQLite built-in | Plugin-dependent |

---

## 5. Recommendation: Architecture B — Strategy + Pipeline

### Justification

**For this project specifically**, the deciding factors are:

1. **The existing codebase has clean seams.** `NetBuilder`, `Trainer`, `Optimizer`, `VhdlGenerator` are already independent classes with well-defined `__init__` and method interfaces. This maps naturally to Pipeline stages. No refactoring is needed to wrap them.

2. **The team is small (1–4 researchers).** Plugin-event systems shine when many external contributors write plugins. A strategy/pipeline architecture gives the team all the extensibility it needs without the event-spaghetti overhead.

3. **The design space will grow organically.** A research group typically adds one dimension at a time per paper. The `DesignPoint` dataclass is extended by one field. New `PipelineStage` classes are added one at a time. No architectural upheaval.

4. **Result persistence is essential for research.** Papers require tables comparing 20+ design points. SQLite-backed storage with `DesignPoint.id` as the key means reproducibility by default. A researcher can say "run 500 points overnight, and I'll query the Pareto front in the morning."

5. **Fault tolerance matters on real hardware.** FPGA synthesis fails (tool crashes, license errors, routing failures). Per-point isolation means 1 failure out of 500 costs nothing. With Proposal A (monolithic), a crash at iteration 473 loses all work.

6. **It preserves the existing API.** The current user experience (`from spikerplus import NetBuilder, Trainer, Optimizer, VhdlGenerator`) remains untouched. The DSE framework is `from dse import DseController` — a new entry point that imports and calls existing code. Old scripts keep working.

### Visual Summary of the Recommendation

```
 TODAY                                   FUTURE (Phase 1)                    FUTURE (Phase 2)
 ┌─────────────────────┐                ┌─────────────────────┐             ┌─────────────────────┐
 │  User Script        │                │  DSE Setup Script   │             │  Same               │
 │  Optimizer(...)     │                │  DseController(     │             │                     │
 │  optimizer.optimize │                │    space,           │             │                     │
 │                     │                │    strategy,        │             │                     │
 │  [punted]           │                │    pipeline,        │             │                     │
 │                     │                │    storage          │             │                     │
 └────────┬────────────┘                │  ).run(500)         │             │                     │
          │                             └────────┬────────────┘             └────────┬────────────┘
          ▼                                      ▼                                  ▼
 ┌─────────────────────┐                ┌─────────────────────┐             ┌─────────────────────┐
 │  Optimizer          │                │  DSE Framework      │             │  DSE Framework      │
 │  (grid search)      │                │  ┌───────────────┐  │             │  ┌───────────────┐  │
 │                     │                │  │ Search Strat │  │             │  │ Search Strat │  │
 │  ┌───────────────┐  │                │  ├───────────────┤  │             │  ├───────────────┤  │
 │  │ build_quant   │  │                │  │ Pipeline:     │  │             │  │ Pipeline:     │  │
 │  │ evaluate      │  │                │  │  train        │  │             │  │  train        │  │
 │  └───────────────┘  │                │  │  quantize     │  │             │  │  quantize     │  │
 │                     │                │  │  vhdl_gen     │  │             │  │  vhdl_gen     │  │
 │  (everything        │                │  │  simulate     │  │             │  │  simulate     │  │
 │   interleaved)      │                │  │  synthesize   │  │             │  │  synthesize   │  │
 │                     │                │  └───────────────┘  │             │  └───────────────┘  │
 └─────────────────────┘                │  ┌───────────────┐  │             │  ┌───────────────┐  │
                                        │  │ Storage (SQL) │  │             │  │ Storage (SQL) │  │
                                        │  └───────────────┘  │             │  └───────────────┘  │
                                        └─────────────────────┘             │  ┌───────────────┐  │
                                                                             │  │ Old Optimizer│  │
                                        EXISTING CODE UNCHANGED              │  │ (delegates   │  │
                                        ┌─────────────────────┐              │  │  to DSE)     │  │
                                        │  NetBuilder         │              │  └───────────────┘  │
                                        │  Trainer            │              └─────────────────────┘
                                        │  VhdlGenerator      │
                                        │  (unmodified)       │              EXISTING CODE UNCHANGED
                                        └─────────────────────┘              (still unmodified)
```

---

## 6. Integration Plan (Minimum Disruption)

### Phase 0: Package structure only (30 minutes)

Create an empty `dse/` package with `__init__.py`. Add it to `setup.py` packages list. No behavior changes.

### Phase 1: Core abstractions (2–3 days)

| File | Content | Dependencies |
|---|---|---|
| `dse/design_point.py` | `@dataclass(frozen) DesignPoint` + serialization | None |
| `dse/design_space.py` | `DesignSpace` declaring dimensions + constraints | None |
| `dse/search/strategy.py` | Abstract `SearchStrategy` | None |
| `dse/search/grid.py` | Cartesian product across dimensions | DesignSpace, DesignPoint |
| `dse/pipeline/evaluator.py` | Abstract `PipelineStage` + `Pipeline` (composite) | None |
| `dse/storage/repository.py` | Abstract `Repository` | None |
| `dse/storage/sqlite_repo.py` | SQLite-backed storage | Repository |

### Phase 2: Wrap existing Spiker (3–4 days)

| File | Content | Calls Existing |
|---|---|---|
| `dse/pipeline/train.py` | `TrainPipeline(PipelineStage)` | `spikerplus.NetBuilder` + `Trainer` |
| `dse/pipeline/quantize.py` | `QuantizePipeline(PipelineStage)` | `spikerplus.Optimizer.build_quant_snn()` |
| `dse/pipeline/vhdl_gen.py` | `VhdlGenPipeline(PipelineStage)` | `spikerplus.VhdlGenerator` + `write_vhdl` |
| `dse/pipeline/simulate.py` | `SimulatePipeline(PipelineStage)` | `vhdl.NetworkSimulator` |
| `dse/controller.py` | `DseController` — the loop | All of the above |

### Phase 3: Synthesis + Metrics (optional, 3–5 days)

| File | Content | Calls |
|---|---|---|
| `dse/pipeline/synthesize.py` | `SynthesizePipeline` | Vivado TCL via subprocess |
| `dse/metrics/area.py` | Parse synthesis reports | Regex/XML on Vivado output |
| `dse/metrics/power.py` | Parse power reports | Vivado power report |
| `dse/metrics/latency.py` | Compute from timing | Model cycle counts |

### What never changes

The following existing files are **never modified** in this plan:

- `spiker/spikerplus/net_builder.py` — unchanged
- `spiker/spikerplus/trainer.py` — unchanged
- `spiker/spikerplus/optimizer.py` — unchanged (Phase 2) or wrapped (Phase 3)
- `spiker/spikerplus/vhdl_generator.py` — unchanged
- All `spiker/spikerplus/vhdl/*.py` — unchanged
- All `spiker/spikerplus/vhdl/vhdltools/*.py` — unchanged
- `spiker/spikerplus/dataloaders/*.py` — unchanged
- All existing tutorials — unchanged

The `dse/` package is a **pure addition** — it imports from `spikerplus` and coordinates, but never replaces or modifies.

---

## 7. What This Architecture Enables Long-Term

### Year 1: Manual DSE
- Researcher writes a Python script: define `DesignSpace` → pick `GridSearch` → run `DseController`
- SQLite DB accumulates results across runs, across nights, across papers
- Pareto front extraction identifies the best accuracy-vs-area trade-offs

### Year 2: Automated DSE
- Bayesian optimization replaces grid search after the first 100 points inform the surrogate model
- Multi-fidelity evaluation: cheap Python simulation for early pruning, expensive synthesis only for Pareto-candidate points
- Parallel evaluation: a SLURM cluster runs 32 design points simultaneously, each on a different node

### Year 3: Learned DSE
- The SQLite database from 2 years of runs becomes a training set for a predictor model
- The predictor estimates area/accuracy without running synthesis (10ms instead of 30 minutes)
- The search strategy becomes: predict → rank → synthesize only the top-5 predicted points
- The framework becomes a web service: "upload your SNN config, get back the optimal precision configuration for your target FPGA"

### How the Architecture Supports This

The Strategy pattern means Year 1 uses `GridSearch`, Year 2 swaps in `BayesianSearch`, Year 3 swaps in `LearnedSearch` — and the rest of the code (`DesignPoint`, `Pipeline`, `Storage`) never changes.

The Pipeline pattern means Year 1 runs `[Train, Quantize, VhdlGen]`, Year 2 adds `[Synthesize, MeasureArea]`, Year 3 adds a `Predict` stage that short-circuits expensive synthesis for low-confidence candidates — and the search strategy is oblivious to which stages run.

The storage-backed `DesignPoint` identity means Year 3's predictor trains on data produced by Year 1's grid search, no data migration needed.
