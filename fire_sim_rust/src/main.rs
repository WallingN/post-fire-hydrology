use arrow::array::{
    AsArray, Float32Array, Int32Array, Int64Array, Int8Array, RecordBatch, StringArray,
};
use arrow::datatypes::{DataType, Field, Float32Type, Int32Type, Int64Type, Schema};
use ndarray::Array2;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ArrowWriter;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rayon::prelude::*;
use serde::Deserialize;
use std::error::Error;
use std::fs::{self, File};
use std::path::Path;
use std::sync::Arc;

#[derive(Deserialize)]
struct Config {
    project: ProjectConfig,
    paths: PathsConfig,
    fire_model: FireModelConfig,
}

#[derive(Deserialize)]
struct ProjectConfig {
    random_seed: u64,
}

#[derive(Deserialize)]
struct PathsConfig {
    watershed_grid_parquet: String,
    burn_severity_parquet: String,
}

#[derive(Deserialize)]
struct FireModelConfig {
    num_monte_carlo_runs: i32,
    max_time_steps: usize,
    wind_speed_mps: f32,
    wind_direction_deg: f32,
    base_ignition_prob: f32,
    slope_factor: f32,
}

#[derive(Clone, Default)]
struct CellData {
    cell_id: i64,
    watershed_id: String,
    elevation_m: f32,
    slope_deg: f32,
    fuel_load: f32,
    is_burnable: bool,
}

fn main() -> Result<(), Box<dyn Error>> {
    let root_dir = Path::new("..");
    let config_str = fs::read_to_string(root_dir.join("config.toml"))?;
    let config: Config = toml::from_str(&config_str)?;

    let input_path = root_dir.join(&config.paths.watershed_grid_parquet);
    let output_path = root_dir.join(&config.paths.burn_severity_parquet);

    let (grid, valid_coords) = load_watershed_grid(&input_path)?;
    let (n_rows, n_cols) = grid.dim();
    println!("Loaded {}x{} grid ({} valid cells)", n_rows, n_cols, valid_coords.len());

    let wind_rad = (270.0 - config.fire_model.wind_direction_deg).to_radians();
    let wind_dx = wind_rad.cos();
    let wind_dy = -wind_rad.sin();

    let n_runs = config.fire_model.num_monte_carlo_runs;
    let run_results: Vec<(i32, Array2<i8>)> = (0..n_runs)
        .into_par_iter()
        .map(|run_id| {
            let mut rng = StdRng::seed_from_u64(config.project.random_seed + run_id as u64);
            let severity = simulate_single_fire(
                &grid,
                &valid_coords,
                &config.fire_model,
                wind_dx,
                wind_dy,
                &mut rng,
            );
            (run_id, severity)
        })
        .collect();

    let mut burn_counts = Array2::<f32>::zeros((n_rows, n_cols));
    for (_, sev_grid) in &run_results {
        for &(r, c) in &valid_coords {
            if sev_grid[[r, c]] > 0 {
                burn_counts[[r, c]] += 1.0;
            }
        }
    }
    let burn_probs = burn_counts / (n_runs as f32);

    write_burn_severity(&output_path, &grid, &valid_coords, &run_results, &burn_probs)?;
    println!("Wrote Monte Carlo burn severity results to {:?}", output_path);

    Ok(())
}

fn load_watershed_grid(path: &Path) -> Result<(Array2<CellData>, Vec<(usize, usize)>), Box<dyn Error>> {
    let file = File::open(path)?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let reader = builder.build()?;

    let mut cells = Vec::new();
    let mut max_row = 0usize;
    let mut max_col = 0usize;

    for batch_res in reader {
        let batch = batch_res?;
        let cell_ids = batch.column_by_name("cell_id").unwrap().as_primitive::<Int64Type>();
        let watersheds = batch.column_by_name("watershed_id").unwrap().as_string::<i32>();
        let rows = batch.column_by_name("row").unwrap().as_primitive::<Int32Type>();
        let cols = batch.column_by_name("col").unwrap().as_primitive::<Int32Type>();
        let elevs = batch.column_by_name("elevation_m").unwrap().as_primitive::<Float32Type>();
        let slopes = batch.column_by_name("slope_deg").unwrap().as_primitive::<Float32Type>();
        let fuels = batch.column_by_name("fuel_load").unwrap().as_primitive::<Float32Type>();
        let burnable = batch.column_by_name("is_burnable").unwrap().as_boolean();

        for i in 0..batch.num_rows() {
            let r = rows.value(i) as usize;
            let c = cols.value(i) as usize;
            max_row = max_row.max(r);
            max_col = max_col.max(c);

            cells.push((
                r,
                c,
                CellData {
                    cell_id: cell_ids.value(i),
                    watershed_id: watersheds.value(i).to_string(),
                    elevation_m: elevs.value(i),
                    slope_deg: slopes.value(i),
                    fuel_load: fuels.value(i),
                    is_burnable: burnable.value(i),
                },
            ));
        }
    }

    let mut grid = Array2::<CellData>::default((max_row + 1, max_col + 1));
    let mut valid_coords = Vec::with_capacity(cells.len());

    for (r, c, data) in cells {
        grid[[r, c]] = data;
        valid_coords.push((r, c));
    }

    Ok((grid, valid_coords))
}

fn simulate_single_fire(
    grid: &Array2<CellData>,
    valid_coords: &[(usize, usize)],
    params: &FireModelConfig,
    wind_dx: f32,
    wind_dy: f32,
    rng: &mut StdRng,
) -> Array2<i8> {
    let (n_rows, n_cols) = grid.dim();
    let mut state = Array2::<u8>::zeros((n_rows, n_cols));
    let mut severity = Array2::<i8>::zeros((n_rows, n_cols));

    let burnable_cells: Vec<(usize, usize)> = valid_coords
        .iter()
        .copied()
        .filter(|&(r, c)| grid[[r, c]].is_burnable)
        .collect();

    if burnable_cells.is_empty() {
        return severity;
    }

    let (start_r, start_c) = burnable_cells[rng.random_range(0..burnable_cells.len())];
    state[[start_r, start_c]] = 1;

    let neighbors: [(isize, isize); 8] = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1),
    ];

    for _step in 0..params.max_time_steps {
        let mut next_state = state.clone();
        let mut any_burning = false;

        for r in 0..n_rows {
            for c in 0..n_cols {
                if state[[r, c]] == 1 {
                    any_burning = true;
                    next_state[[r, c]] = 2;
                    let intensity = grid[[r, c]].fuel_load + (grid[[r, c]].slope_deg / 60.0) * 0.3;
                    severity[[r, c]] = if intensity > 0.85 {
                        3
                    } else if intensity > 0.55 {
                        2
                    } else {
                        1
                    };

                    for (dr, dc) in neighbors {
                        let nr = r as isize + dr;
                        let nc = c as isize + dc;

                        if nr >= 0 && nr < n_rows as isize && nc >= 0 && nc < n_cols as isize {
                            let (nr, nc) = (nr as usize, nc as usize);
                            if state[[nr, nc]] == 0 && grid[[nr, nc]].is_burnable {
                                let dist = ((dr * dr + dc * dc) as f32).sqrt();
                                let align = ((dc as f32 / dist) * wind_dx + (dr as f32 / dist) * wind_dy).max(-0.5);
                                let wind_mult = 1.0 + (params.wind_speed_mps / 15.0) * align;

                                let elev_diff = grid[[nr, nc]].elevation_m - grid[[r, c]].elevation_m;
                                let slope_mult = 1.0 + params.slope_factor * (elev_diff / 30.0);

                                let p_spread = (params.base_ignition_prob
                                    * grid[[nr, nc]].fuel_load
                                    * wind_mult
                                    * slope_mult)
                                    .clamp(0.0, 0.95);

                                if rng.random::<f32>() < p_spread {
                                    next_state[[nr, nc]] = 1;
                                }
                            }
                        }
                    }
                }
            }
        }

        state = next_state;
        if !any_burning {
            break;
        }
    }

    severity
}

fn write_burn_severity(
    path: &Path,
    grid: &Array2<CellData>,
    valid_coords: &[(usize, usize)],
    run_results: &[(i32, Array2<i8>)],
    burn_probs: &Array2<f32>,
) -> Result<(), Box<dyn Error>> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("mc_run_id", DataType::Int32, false),
        Field::new("cell_id", DataType::Int64, false),
        Field::new("watershed_id", DataType::Utf8, false),
        Field::new("severity_class", DataType::Int8, false),
        Field::new("burn_prob", DataType::Float32, false),
    ]));

    let total_rows = run_results.len() * valid_coords.len();
    let mut mc_run_ids = Vec::with_capacity(total_rows);
    let mut cell_ids = Vec::with_capacity(total_rows);
    let mut watershed_ids = Vec::with_capacity(total_rows);
    let mut severities = Vec::with_capacity(total_rows);
    let mut probs = Vec::with_capacity(total_rows);

    for (run_id, sev_grid) in run_results {
        for &(r, c) in valid_coords {
            let cell = &grid[[r, c]];
            mc_run_ids.push(*run_id);
            cell_ids.push(cell.cell_id);
            watershed_ids.push(cell.watershed_id.as_str());
            severities.push(sev_grid[[r, c]]);
            probs.push(burn_probs[[r, c]]);
        }
    }

    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(mc_run_ids)),
            Arc::new(Int64Array::from(cell_ids)),
            Arc::new(StringArray::from(watershed_ids)),
            Arc::new(Int8Array::from(severities)),
            Arc::new(Float32Array::from(probs)),
        ],
    )?;

    let file = File::create(path)?;
    let mut writer = ArrowWriter::try_new(file, schema, None)?;
    writer.write(&batch)?;
    writer.close()?;

    Ok(())
}
