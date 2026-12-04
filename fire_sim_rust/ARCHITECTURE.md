# `fire_sim_rust` — Architecture & Rust Language Guide

## 1. High-Level Pipeline Flow
`src/main.rs` executes four sequential stages:
1. **Configuration (`main`):** Reads `../config.toml` and parses it into strongly typed Rust structs.
2. **Spatial Ingestion (`load_watershed_grid`):** Reads `../data/watershed_grid.parquet` via Apache Arrow record batches and reconstructs a 2D `ndarray` matrix using `(row, col)` coordinates.
3. **Parallel Monte Carlo Simulation (`simulate_single_fire`):** Uses `rayon` to distribute `num_monte_carlo_runs` across all available CPU cores. Each run picks a random burnable ignition cell and simulates 8-neighbor cellular automata fire spread weighted by fuel load, wind alignment, and terrain slope.
4. **Aggregation & Output (`write_burn_severity`):** Calculates cell-level empirical burn probabilities across all runs and writes the long-format Monte Carlo results to `../data/burn_severity.parquet`.

---

## 2. Key Rust Idioms & Nuances Used in `main.rs`

### `#[derive(Deserialize, Clone, Default)]` (Derive Macros)
* **What it is:** Attributes starting with `#[derive(...)]` invoke procedural macros at compile time to automatically generate standard trait implementations (similar to Python's `@dataclass`).
* **`Deserialize` (from `serde`):** Auto-generates all the parsing logic needed to map keys from `config.toml` directly into `Config`, `PathsConfig`, and `FireModelConfig` fields.
* **`Clone` & `Default`:** `Default` creates blank zero-initialized `CellData` structs when allocating the 2D `ndarray`, and `Clone` allows explicit deep copying (`state.clone()`) between cellular automata time steps.

### `let` vs. `let mut` (Immutability by Default)
* Every variable in Rust is **immutable by default** (`let grid = ...`).
* You must explicitly opt into mutation with `let mut` (e.g., `let mut rng = ...` or `let mut burn_counts = ...`). This signals to both the compiler and human readers exactly which data structures change state during execution.

### Error Propagation with `?` and `Result<(), Box<dyn Error>>`
* Rust has no exceptions (`try/catch`). Fallible operations—like opening a file or parsing TOML—return `Result<T, E>` (`Ok(value)` or `Err(error)`).
* The **`?` operator** at the end of a line (e.g., `fs::read_to_string(...)?`) acts as an early return: if the call succeeds, it unwraps the value; if it fails, it immediately exits the function and returns the error up the call stack.
* `Box<dyn Error>` is a polymorphic pointer that lets a function return *any* type of error (I/O errors, TOML parse errors, Parquet errors) cleanly.

### Borrowing (`&`) vs. Ownership
* Passing `&grid` and `&valid_coords` into `simulate_single_fire` **borrows** read-only references rather than transferring ownership or copying memory.
* Because `&grid` is an immutable shared reference, Rust's borrow checker guarantees at compile time that all parallel threads in `rayon` can read the terrain safely with zero data races.
* Passing `&mut rng` passes an **exclusive mutable reference**, giving each Monte Carlo worker thread private write access to its own random number generator.

### Parallelism with `.into_par_iter()` (`rayon`)
* `(0..n_runs).into_par_iter().map(...)` replaces a standard sequential iterator with a work-stealing thread pool.
* Because each closure owns its own seeded `StdRng` and only reads `&grid`, Rust proves thread safety at compile time without requiring manual locks or mutexes.

### `Arc<Schema>` and `Arc<Int32Array>` (Atomic Reference Counting)
* Apache Arrow shares columnar memory buffers safely across threads and structures.
* `Arc::new(...)` wraps data in an **Atomically Reference-Counted** smart pointer—allowing multiple Arrow objects (like the `RecordBatch` and `ArrowWriter`) to share ownership of the schema and arrays without duplicating underlying memory.

### Type Casting (`as usize`, `as f32`) & `.clamp()`
* Rust never implicitly converts between numeric types (even `i32` to `usize` or `isize` to `f32`). Explicit conversions like `rows.value(i) as usize` make precision changes visible.
* `.clamp(0.0, 0.95)` bounds spread probabilities cleanly in a single method call without nested `min`/`max` logic.
