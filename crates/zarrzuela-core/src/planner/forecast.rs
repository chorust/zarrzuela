//! WeatherNext 3 shard job grouping, versioned directory sharing, physical-offset range planning,
//! pipelined execution, and cross-frame decoded-tile retention.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Mutex};

use crate::cache::{AuthorizedCache, CacheLookup};
use crate::codecs::shard::{
    PlannedShardRange, ShardIndex, ShardRangePlan, ShardSlot, classify_missing_shard_object,
    parse_shard_index, shard_index_byte_range,
};
use crate::codecs::{DecodedUnit, ZarrsDecoder};
use crate::layout::{ArrayDescriptor, ShardingSpec};
use crate::model::{
    ErrorCode, ManifestObject, ObjectRole, ObjectVersion, Objective, ZarrzuelaError,
};
use crate::planner::cost::{ReadStrategy, should_merge_ranges};
use crate::planner::profile::CostProfileSnapshot;
use crate::runtime::{
    CacheLayer, ExecutionCounters, MemoryCategory, MemoryPool, MemoryReservation, WireByteCategory,
};
use crate::scheduler::OriginScheduler;
use crate::selection::{CompiledSelection, DecodeUnitKey, DecodeUnitPlan};
use crate::store::identity::AccessScope;
use crate::store::{
    CancelToken, ObjectMeta, ObjectStore, ReadOutcome, ReadRequest, VersionPin,
    ensure_absent_allowed, validate_version_pin,
};

/// Default upper bound on inter-range gap bytes eligible for merging under `auto`.
pub const DEFAULT_MERGE_GAP_LIMIT_BYTES: u64 = 128 * 1024;

/// Grouped decode-unit consumers sharing one unique inner tile inside a shard.
#[derive(Debug, Clone)]
pub struct InnerTileJob {
    pub key: DecodeUnitKey,
    pub inner_coords: Vec<u64>,
    pub plans: Vec<DecodeUnitPlan>,
}

/// All unique inner tile jobs targeting one outer Zarr v3 shard object.
#[derive(Debug, Clone)]
pub struct ShardJob {
    pub outer_coords: Vec<u64>,
    pub object_key: String,
    pub full_coverage: bool,
    pub inner_tiles: Vec<InnerTileJob>,
}

impl ShardJob {
    /// Returns `true` if this shard job contains no inner tile requests.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.inner_tiles.is_empty()
    }
}

/// Grouped shard execution plan compiled from a [`CompiledSelection`].
#[derive(Debug, Clone)]
pub struct ShardJobPlan {
    pub jobs: Vec<ShardJob>,
    pub total_shards: usize,
    pub total_unique_inner_tiles: usize,
}

impl ShardJobPlan {
    /// Returns `true` if there are no shard jobs to execute.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.jobs.is_empty()
    }

    /// Groups all unique decode units in `selection` by outer shard key, deduplicating
    /// repeated stations and adjacent leads that land inside the same inner tile.
    pub fn from_selection(
        desc: &ArrayDescriptor,
        selection: &CompiledSelection,
    ) -> Result<Self, ZarrzuelaError> {
        let sharding = desc.sharding().ok_or_else(|| {
            ZarrzuelaError::unsupported_layout(
                "ForecastPlanner requires a Zarr v3 sharding_indexed array",
            )
        })?;
        if selection.is_empty() {
            return Ok(Self {
                jobs: Vec::new(),
                total_shards: 0,
                total_unique_inner_tiles: 0,
            });
        }

        let mut by_shard: BTreeMap<Vec<u64>, BTreeMap<Vec<u64>, InnerTileJob>> = BTreeMap::new();
        for plan in selection.iter_decode_units() {
            let inner_coords = plan.key.inner_chunk_coords.clone().ok_or_else(|| {
                ZarrzuelaError::unsupported_layout(
                    "sharded selection missing inner_chunk_coords",
                )
            })?;
            let inner_map = by_shard
                .entry(plan.key.outer_chunk_coords.clone())
                .or_default();
            let entry = inner_map
                .entry(inner_coords.clone())
                .or_insert_with(|| InnerTileJob {
                    key: plan.key.clone(),
                    inner_coords,
                    plans: Vec::new(),
                });
            entry.plans.push(plan);
        }

        let mut jobs = Vec::with_capacity(by_shard.len());
        let mut total_unique_inner_tiles = 0usize;
        for (outer_coords, inner_map) in by_shard {
            let object_key = desc.chunk_object_key(&outer_coords)?;
            let full_coverage = (inner_map.len() as u64) >= sharding.inner_chunk_count;
            total_unique_inner_tiles += inner_map.len();
            jobs.push(ShardJob {
                outer_coords,
                object_key,
                full_coverage,
                inner_tiles: inner_map.into_values().collect(),
            });
        }

        let total_shards = jobs.len();
        Ok(Self {
            jobs,
            total_shards,
            total_unique_inner_tiles,
        })
    }
}

/// Strategy decision produced for one resolved shard index.
#[derive(Debug, Clone)]
pub struct ShardReadChoice {
    pub strategy: ReadStrategy,
    pub range_plan: ShardRangePlan,
}

/// Compares `ExactRanges`, `MergedRanges`, and `FullRead` for a single shard
/// using the frozen cost profile and objective.
///
/// Ranges in `range_plan` are always ordered by ascending physical byte offset.
pub fn choose_shard_strategy(
    index: &ShardIndex,
    inner_coords_list: &[Vec<u64>],
    objective: Objective,
    profile: &CostProfileSnapshot,
    merge_gap_limit_bytes: u64,
) -> Result<ShardReadChoice, ZarrzuelaError> {
    let exact = index.plan_inner_ranges(inner_coords_list, 0)?;
    if exact.ranges.is_empty() {
        return Ok(ShardReadChoice {
            strategy: ReadStrategy::IndexOnly,
            range_plan: exact,
        });
    }

    let mut chosen_strategy = ReadStrategy::ExactRanges;
    let mut chosen_plan = exact;

    if merge_gap_limit_bytes > 0 && chosen_plan.ranges.len() > 1 {
        let merged = index.plan_inner_ranges(inner_coords_list, merge_gap_limit_bytes)?;
        if merged.ranges.len() < chosen_plan.ranges.len()
            && should_merge_ranges(
                objective,
                profile,
                chosen_plan.ranges.len() as u64,
                chosen_plan.total_wire_bytes,
                merged.ranges.len() as u64,
                merged.total_wire_bytes,
            )
        {
            chosen_strategy = ReadStrategy::MergedRanges;
            chosen_plan = merged;
        }
    }

    // Compare full shard GET (1 request, object_size_bytes) against chosen range plan.
    // On equal bytes, prefer FullRead when it strictly reduces request count.
    let full_bytes = index.object_size_bytes();
    let saves_requests = chosen_plan.ranges.len() > 1;
    let full_wins = match objective {
        Objective::Bandwidth => {
            full_bytes < chosen_plan.total_wire_bytes
                || (full_bytes == chosen_plan.total_wire_bytes && saves_requests)
        }
        Objective::Auto => {
            let full_ms = profile.estimate_phase_ms(1, full_bytes);
            let range_ms = profile
                .estimate_phase_ms(chosen_plan.ranges.len() as u64, chosen_plan.total_wire_bytes);
            full_ms < range_ms
                || ((full_ms - range_ms).abs() < f64::EPSILON
                    && (full_bytes < chosen_plan.total_wire_bytes
                        || (full_bytes == chosen_plan.total_wire_bytes && saves_requests)))
        }
    };
    if full_wins {
        chosen_strategy = ReadStrategy::FullRead;
    }

    Ok(ShardReadChoice {
        strategy: chosen_strategy,
        range_plan: chosen_plan,
    })
}

/// Configuration for [`ForecastExecutor`].
#[derive(Debug, Clone)]
pub struct ForecastExecConfig {
    pub objective: Objective,
    pub merge_gap_limit_bytes: u64,
    pub is_wn3_expected_published: bool,
    pub max_workers: usize,
}

impl Default for ForecastExecConfig {
    fn default() -> Self {
        Self {
            objective: Objective::Auto,
            merge_gap_limit_bytes: DEFAULT_MERGE_GAP_LIMIT_BYTES,
            is_wn3_expected_published: true,
            max_workers: 8,
        }
    }
}

/// Binding fingerprint preventing a [`ForecastSession`] from ever sharing state across
/// different authorization scopes, stores, or array descriptors.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SessionBinding {
    scope: AccessScope,
    canonical_root: String,
    metadata_digest: String,
}

/// Single-execution retention state shared across adjacent frames/batches within one scan.
///
/// Shares:
/// - versioned parsed shard directories (`(object_key, ObjectVersion) -> Arc<ShardIndex>`)
/// - observed shard object metadata (`object_key -> ObjectMeta`)
/// - authorized decoded inner tiles (`DecodeUnitKey -> Arc<DecodedUnit>`)
///
/// Intra-scan hits are tracked via [`ExecutionCounters::record_intra_scan_reuse`], keeping
/// pre-existing cross-query cache `hits` completely clean.
#[derive(Debug, Default)]
pub struct ForecastSession {
    binding: Mutex<Option<SessionBinding>>,
    shared_meta: Mutex<HashMap<String, ObjectMeta>>,
    shared_indices: Mutex<HashMap<(String, ObjectVersion), Arc<ShardIndex>>>,
    retained_tiles: Mutex<BTreeMap<DecodeUnitKey, Arc<DecodedUnit>>>,
}

impl ForecastSession {
    /// Creates an empty single-execution retention session.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of unique decoded inner tiles currently retained across frames/batches.
    #[must_use]
    pub fn retained_tile_count(&self) -> usize {
        self.retained_tiles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    /// Number of unique versioned shard directories currently shared in this session.
    #[must_use]
    pub fn cached_index_count(&self) -> usize {
        self.shared_indices
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    fn validate_or_bind(
        &self,
        scope: &AccessScope,
        canonical_root: &str,
        metadata_digest: &str,
    ) -> Result<(), ZarrzuelaError> {
        let mut guard = self
            .binding
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match guard.as_ref() {
            None => {
                *guard = Some(SessionBinding {
                    scope: scope.clone(),
                    canonical_root: canonical_root.to_owned(),
                    metadata_digest: metadata_digest.to_owned(),
                });
                Ok(())
            }
            Some(existing)
                if &existing.scope == scope
                    && existing.canonical_root == canonical_root
                    && existing.metadata_digest == metadata_digest =>
            {
                Ok(())
            }
            Some(_) => Err(ZarrzuelaError::access_denied(
                "ForecastSession cannot be reused across different authorization scopes, stores, or array descriptors",
            )),
        }
    }

    fn get_tile(&self, key: &DecodeUnitKey) -> Option<Arc<DecodedUnit>> {
        self.retained_tiles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(key)
            .cloned()
    }

    fn insert_tile(&self, key: DecodeUnitKey, unit: Arc<DecodedUnit>) {
        self.retained_tiles
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entry(key)
            .or_insert(unit);
    }

    fn get_meta(&self, object_key: &str) -> Option<ObjectMeta> {
        self.shared_meta
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(object_key)
            .cloned()
    }

    fn insert_meta(&self, meta: ObjectMeta) {
        self.shared_meta
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entry(meta.key.clone())
            .or_insert(meta);
    }

    fn get_index(&self, object_key: &str, version: &ObjectVersion) -> Option<Arc<ShardIndex>> {
        self.shared_indices
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&(object_key.to_owned(), version.clone()))
            .cloned()
    }

    fn insert_index(&self, object_key: &str, version: &ObjectVersion, index: Arc<ShardIndex>) {
        self.shared_indices
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entry((object_key.to_owned(), version.clone()))
            .or_insert(index);
    }
}

/// Output of executing a [`ShardJobPlan`] with shared indices and retained decoded tiles.
#[derive(Debug)]
pub struct ForecastExecutionResult {
    /// Decoded inner tiles retained across frames (`Arc` drops `DecodedBlock` reservation on release).
    pub tiles: BTreeMap<DecodeUnitKey, Arc<DecodedUnit>>,
    pub strategies_by_shard: BTreeMap<Vec<u64>, ReadStrategy>,
    pub unique_shard_reads: usize,
    pub reused_tile_count: usize,
    pub observed_versions: Vec<ManifestObject>,
}

/// Pipelined executor for WeatherNext 3 sharded v3 reads.
pub struct ForecastExecutor<'a> {
    pub store: Arc<dyn ObjectStore>,
    pub scope: &'a AccessScope,
    pub scheduler: &'a OriginScheduler,
    pub cache: &'a AuthorizedCache,
    pub counters: &'a ExecutionCounters,
    pub memory: &'a MemoryPool,
    pub profile: &'a CostProfileSnapshot,
    pub cancel: &'a CancelToken,
    pub pinned_versions: &'a BTreeMap<String, VersionPin>,
    pub config: ForecastExecConfig,
}

impl<'a> ForecastExecutor<'a> {
    /// Executes all shard jobs with bounded worker concurrency, versioned shard-index caching,
    /// physical-offset payload reads, and one decode per unique inner tile.
    pub fn execute(
        &self,
        desc: &ArrayDescriptor,
        plan: &ShardJobPlan,
    ) -> Result<ForecastExecutionResult, ZarrzuelaError> {
        let session = ForecastSession::new();
        self.execute_in_session(desc, plan, &session)
    }

    /// Executes `plan` while sharing versioned shard directories, object metadata, and
    /// already-decoded inner tiles via `session` across adjacent frames or batches.
    pub fn execute_in_session(
        &self,
        desc: &ArrayDescriptor,
        plan: &ShardJobPlan,
        session: &ForecastSession,
    ) -> Result<ForecastExecutionResult, ZarrzuelaError> {
        session.validate_or_bind(
            self.scope,
            self.store.canonical_root(),
            &desc.metadata_digest,
        )?;
        let sharding = desc.sharding().ok_or_else(|| {
            ZarrzuelaError::unsupported_layout("ForecastExecutor requires sharding_indexed array")
        })?;
        if plan.jobs.is_empty() {
            return Ok(ForecastExecutionResult {
                tiles: BTreeMap::new(),
                strategies_by_shard: BTreeMap::new(),
                unique_shard_reads: 0,
                reused_tile_count: 0,
                observed_versions: Vec::new(),
            });
        }

        let decoder = Arc::new(ZarrsDecoder::new(desc)?);
        let worker_cancel = self.cancel.child();
        let worker_count = plan
            .jobs
            .len()
            .min(self.config.max_workers.max(1))
            .min(self.scheduler.available_slots(self.scope.origin()).max(1));

        let next_idx = Mutex::new(0usize);
        let first_err: Mutex<Option<ZarrzuelaError>> = Mutex::new(None);
        let shared_tiles: Mutex<BTreeMap<DecodeUnitKey, Arc<DecodedUnit>>> =
            Mutex::new(BTreeMap::new());
        let shared_strategies: Mutex<BTreeMap<Vec<u64>, ReadStrategy>> =
            Mutex::new(BTreeMap::new());
        let shared_versions: Mutex<Vec<ManifestObject>> = Mutex::new(Vec::new());
        let unique_shards = Mutex::new(BTreeSet::new());
        let reused_tiles = Mutex::new(0usize);

        let run_worker = || loop {
            if worker_cancel.is_cancelled()
                || first_err
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .is_some()
            {
                break;
            }
            let job = {
                let mut guard = next_idx
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if *guard >= plan.jobs.len() {
                    break;
                }
                let j = &plan.jobs[*guard];
                *guard += 1;
                j
            };

            match self.execute_single_shard(
                desc,
                sharding,
                &decoder,
                job,
                session,
                &worker_cancel,
            ) {
                Ok(shard_out) => {
                    if shard_out.read_shard_object {
                        unique_shards
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .insert(job.outer_coords.clone());
                    }
                    *reused_tiles
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner) +=
                        shard_out.reused_tile_count;
                    shared_strategies
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .insert(job.outer_coords.clone(), shard_out.strategy);
                    let mut tiles_guard = shared_tiles
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    for (k, v) in shard_out.tiles {
                        tiles_guard.entry(k).or_insert(v);
                    }
                    drop(tiles_guard);
                    shared_versions
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .extend(shard_out.versions);
                }
                Err(err) => {
                    let mut err_guard = first_err
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    if err_guard.is_none() {
                        *err_guard = Some(err);
                    }
                    worker_cancel.cancel();
                    break;
                }
            }
        };

        if worker_count <= 1 {
            run_worker();
        } else {
            std::thread::scope(|s| {
                for _ in 0..worker_count {
                    s.spawn(run_worker);
                }
            });
        }

        if let Some(err) = first_err
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
        {
            return Err(err);
        }

        Ok(ForecastExecutionResult {
            tiles: shared_tiles
                .into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            strategies_by_shard: shared_strategies
                .into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            unique_shard_reads: unique_shards
                .into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .len(),
            reused_tile_count: reused_tiles
                .into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
            observed_versions: shared_versions
                .into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        })
    }

    fn execute_single_shard(
        &self,
        desc: &ArrayDescriptor,
        sharding: &ShardingSpec,
        decoder: &ZarrsDecoder,
        job: &ShardJob,
        session: &ForecastSession,
        cancel: &CancelToken,
    ) -> Result<SingleShardOutput, ZarrzuelaError> {
        cancel.check()?;

        // Satisfy any inner tiles already retained in this execution's session without I/O.
        let mut tiles: BTreeMap<DecodeUnitKey, Arc<DecodedUnit>> = BTreeMap::new();
        let mut missing_tiles: Vec<&InnerTileJob> = Vec::with_capacity(job.inner_tiles.len());
        let mut reused_tile_count = 0usize;
        for tile_job in &job.inner_tiles {
            if let Some(cached_tile) = session.get_tile(&tile_job.key) {
                self.counters.record_intra_scan_reuse(CacheLayer::Decoded)?;
                reused_tile_count += 1;
                tiles.insert(tile_job.key.clone(), cached_tile);
            } else {
                missing_tiles.push(tile_job);
            }
        }
        if missing_tiles.is_empty() {
            return Ok(SingleShardOutput {
                tiles,
                strategy: ReadStrategy::IndexOnly,
                read_shard_object: false,
                reused_tile_count,
                versions: Vec::new(),
            });
        }

        let pin = self
            .pinned_versions
            .get(&job.object_key)
            .cloned()
            .unwrap_or(VersionPin::Any);

        // Step 1: Resolve metadata/version (reusing session metadata if already observed).
        let meta_opt = if let Some(cached_meta) = session.get_meta(&job.object_key) {
            validate_version_pin(&pin, &cached_meta.version, &job.object_key)?;
            Some(cached_meta)
        } else {
            let head_req = ReadRequest {
                scope: self.scope.clone(),
                key: job.object_key.clone(),
                role: ObjectRole::Measurement,
                pin: pin.clone(),
                cancel: cancel.clone(),
            };
            let (opt, _attempts) =
                self.scheduler
                    .execute_with_retry(self.scope, cancel, |attempt| {
                        if attempt > 1 {
                            self.counters.record_retry()?;
                        } else {
                            self.counters.record_request()?;
                        }
                        self.store.head_object(&head_req)
                    })?;
            if let Some(ref m) = opt {
                validate_version_pin(&pin, &m.version, &job.object_key)?;
                session.insert_meta(m.clone());
            }
            opt
        };

        let Some(meta) = meta_opt else {
            // Replay manifests pinning an object as present MUST fail with SourceChanged.
            ensure_absent_allowed(&pin, &job.object_key)?;
            // Expected published WN3 shard absence is a publication error (Unavailable),
            // strictly distinct from a legitimate empty inner slot!
            classify_missing_shard_object(self.config.is_wn3_expected_published)?;
            for tile_job in missing_tiles {
                let unit = Arc::new(decoder.fill_unit(desc, self.memory)?);
                session.insert_tile(tile_job.key.clone(), Arc::clone(&unit));
                tiles.insert(tile_job.key.clone(), unit);
            }
            return Ok(SingleShardOutput {
                tiles,
                strategy: ReadStrategy::IndexOnly,
                read_shard_object: false,
                reused_tile_count,
                versions: vec![ManifestObject::fill_absent(
                    job.object_key.clone(),
                    ObjectRole::Measurement,
                )?],
            });
        };

        let exact_pin = VersionPin::Exact(meta.version.clone());
        let observed = vec![ManifestObject::present(
            job.object_key.clone(),
            ObjectRole::Measurement,
            meta.size_bytes,
            meta.version.clone(),
        )?];

        // Dense full-shard coverage: skip separate index GET and fetch whole shard once.
        // If the full shard buffer does not fit the working memory budget, fall back to
        // loading the directory and reading exact inner chunks within budget.
        let need_all_inner = missing_tiles.len() == job.inner_tiles.len() && job.full_coverage;
        if need_all_inner {
            match self.fetch_full_shard(&job.object_key, &exact_pin, meta.size_bytes, cancel) {
                Ok((full_bytes, full_res)) => {
                    let idx_range = shard_index_byte_range(sharding, full_bytes.len() as u64)?;
                    let idx_slice = &full_bytes[idx_range.start as usize..idx_range.end as usize];
                    let dir_res = self
                        .memory
                        .try_reserve(idx_range.len(), MemoryCategory::Directory)?;
                    let shard_idx = Arc::new(parse_shard_index(
                        sharding,
                        idx_slice,
                        full_bytes.len() as u64,
                    )?);
                    drop(dir_res);
                    session.insert_index(&job.object_key, &meta.version, Arc::clone(&shard_idx));
                    let decoded_map = self.decode_tiles_from_full_buffer(
                        desc,
                        decoder,
                        &shard_idx,
                        &missing_tiles,
                        &full_bytes,
                        session,
                    )?;
                    drop(full_res);
                    tiles.extend(decoded_map);
                    return Ok(SingleShardOutput {
                        tiles,
                        strategy: ReadStrategy::FullRead,
                        read_shard_object: true,
                        reused_tile_count,
                        versions: observed,
                    });
                }
                Err(err) if err.code() == ErrorCode::BudgetExceeded => {
                    // Fall through to directory + exact range reads under tighter memory.
                }
                Err(err) => return Err(err),
            }
        }

        // Step 2: Fetch or reuse versioned shard index directory.
        let shard_idx = self.load_shard_index(
            sharding,
            &job.object_key,
            &meta.version,
            meta.size_bytes,
            session,
            cancel,
        )?;
        let inner_coords_list: Vec<Vec<u64>> = missing_tiles
            .iter()
            .map(|t| t.inner_coords.clone())
            .collect();
        let choice = choose_shard_strategy(
            &shard_idx,
            &inner_coords_list,
            self.config.objective,
            self.profile,
            self.config.merge_gap_limit_bytes,
        )?;

        // Build ordinal -> list of InnerTileJob mapping so repeated stations/leads share ONE decode.
        let mut by_ordinal: BTreeMap<usize, Vec<&InnerTileJob>> = BTreeMap::new();
        for t in &missing_tiles {
            let ord = shard_idx.inner_coords_to_ordinal(&t.inner_coords)?;
            by_ordinal.entry(ord).or_default().push(t);
        }

        // Fill legitimate empty inner slots without any payload I/O.
        for &empty_ord in &choice.range_plan.empty_ordinals {
            if let Some(tile_jobs) = by_ordinal.get(&empty_ord) {
                let filled = Arc::new(decoder.fill_unit(desc, self.memory)?);
                for tj in tile_jobs {
                    session.insert_tile(tj.key.clone(), Arc::clone(&filled));
                    tiles.insert(tj.key.clone(), Arc::clone(&filled));
                }
            }
        }

        let mut actual_strategy = choice.strategy;
        match choice.strategy {
            ReadStrategy::IndexOnly => {}
            ReadStrategy::FullRead => {
                match self.fetch_full_shard(&job.object_key, &exact_pin, meta.size_bytes, cancel) {
                    Ok((full_bytes, full_res)) => {
                        let decoded_map = self.decode_tiles_from_full_buffer(
                            desc,
                            decoder,
                            &shard_idx,
                            &missing_tiles,
                            &full_bytes,
                            session,
                        )?;
                        drop(full_res);
                        tiles.extend(decoded_map);
                    }
                    Err(err)
                        if err.code() == ErrorCode::BudgetExceeded
                            && !choice.range_plan.ranges.is_empty() =>
                    {
                        // Avoidable FullRead did not fit budget; fall back to minimal exact ranges.
                        let exact_plan = shard_idx.plan_inner_ranges(&inner_coords_list, 0)?;
                        actual_strategy = ReadStrategy::ExactRanges;
                        let range_tiles = self.fetch_and_decode_ranges(
                            desc,
                            decoder,
                            &job.object_key,
                            &exact_pin,
                            &exact_plan,
                            &by_ordinal,
                            session,
                            cancel,
                        )?;
                        tiles.extend(range_tiles);
                    }
                    Err(err) => return Err(err),
                }
            }
            ReadStrategy::ExactRanges | ReadStrategy::MergedRanges => {
                let range_tiles = self.fetch_and_decode_ranges(
                    desc,
                    decoder,
                    &job.object_key,
                    &exact_pin,
                    &choice.range_plan,
                    &by_ordinal,
                    session,
                    cancel,
                )?;
                tiles.extend(range_tiles);
            }
        }

        Ok(SingleShardOutput {
            tiles,
            strategy: actual_strategy,
            read_shard_object: true,
            reused_tile_count,
            versions: observed,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn fetch_and_decode_ranges(
        &self,
        desc: &ArrayDescriptor,
        decoder: &ZarrsDecoder,
        object_key: &str,
        exact_pin: &VersionPin,
        range_plan: &ShardRangePlan,
        by_ordinal: &BTreeMap<usize, Vec<&InnerTileJob>>,
        session: &ForecastSession,
        cancel: &CancelToken,
    ) -> Result<BTreeMap<DecodeUnitKey, Arc<DecodedUnit>>, ZarrzuelaError> {
        let mut tiles = BTreeMap::new();
        for planned in &range_plan.ranges {
            cancel.check()?;
            let (data, buf_res) = self.fetch_planned_range(object_key, exact_pin, planned, cancel)?;
            let base = planned.physical_range.start;
            for member in &planned.members {
                let rel_start = (member.range.start - base) as usize;
                let rel_end = (member.range.end - base) as usize;
                let inner_bytes = &data[rel_start..rel_end];
                let decoded = Arc::new(decoder.decode_inner_chunk(desc, inner_bytes, self.memory)?);
                self.counters.record_decode(decoded.byte_len())?;
                if let Some(tile_jobs) = by_ordinal.get(&member.ordinal) {
                    for tj in tile_jobs {
                        session.insert_tile(tj.key.clone(), Arc::clone(&decoded));
                        tiles.insert(tj.key.clone(), Arc::clone(&decoded));
                    }
                }
            }
            drop(buf_res);
        }
        Ok(tiles)
    }

    fn load_shard_index(
        &self,
        sharding: &ShardingSpec,
        object_key: &str,
        version: &ObjectVersion,
        object_size_bytes: u64,
        session: &ForecastSession,
        cancel: &CancelToken,
    ) -> Result<Arc<ShardIndex>, ZarrzuelaError> {
        // 1. Intra-scan versioned directory reuse (works even when CacheLayer::Index is disabled).
        if let Some(shared) = session.get_index(object_key, version) {
            self.counters.record_intra_scan_reuse(CacheLayer::Index)?;
            return Ok(shared);
        }

        let index_range = shard_index_byte_range(sharding, object_size_bytes)?;
        let disc = format!("idx:{}-{}", index_range.start, index_range.end);
        let lookup = CacheLookup {
            layer: CacheLayer::Index,
            canonical_source: self.store.canonical_root(),
            object_key,
            object_version: version,
            discriminator: &disc,
        };

        // 2. Authorized cross-query cache reuse (scoped by T008 AccessScope & exact ObjectVersion).
        if self.cache.is_layer_enabled(CacheLayer::Index)
            && let Some(cached) = self.cache.get(self.scope, lookup)
        {
            self.counters.record_cache_hit(CacheLayer::Index)?;
            let dir_res = self
                .memory
                .try_reserve(cached.len() as u64, MemoryCategory::Directory)?;
            let parsed = Arc::new(parse_shard_index(sharding, &cached, object_size_bytes)?);
            drop(dir_res);
            session.insert_index(object_key, version, Arc::clone(&parsed));
            return Ok(parsed);
        }
        if self.cache.is_layer_enabled(CacheLayer::Index) {
            self.counters.record_cache_miss(CacheLayer::Index)?;
        }

        // 3. Reserve directory memory BEFORE issuing the network/file read.
        let dir_res = self
            .memory
            .try_reserve(index_range.len(), MemoryCategory::Directory)?;
        let req = ReadRequest {
            scope: self.scope.clone(),
            key: object_key.to_owned(),
            role: ObjectRole::Measurement,
            pin: VersionPin::Exact(version.clone()),
            cancel: cancel.clone(),
        };
        let (outcome, _attempts) =
            self.scheduler
                .execute_with_retry(self.scope, cancel, |attempt| {
                    if attempt > 1 {
                        self.counters.record_retry()?;
                    } else {
                        self.counters.record_request()?;
                    }
                    self.store.get_range(&req, index_range)
                })?;

        let raw_index = match outcome {
            ReadOutcome::Present {
                data,
                version: observed_ver,
                wire_bytes,
                ..
            } => {
                validate_version_pin(&req.pin, &observed_ver, object_key)?;
                if (data.len() as u64) != index_range.len() {
                    self.counters.record_response(
                        ObjectRole::Measurement,
                        WireByteCategory::Failed,
                        wire_bytes,
                    )?;
                    return Err(ZarrzuelaError::corrupt_data(format!(
                        "shard index length mismatch for '{object_key}': got {} bytes, expected {}",
                        data.len(),
                        index_range.len()
                    )));
                }
                self.counters.record_response(
                    ObjectRole::Measurement,
                    WireByteCategory::Index,
                    wire_bytes,
                )?;
                data
            }
            ReadOutcome::Absent => {
                return Err(ZarrzuelaError::source_changed(format!(
                    "shard '{object_key}' disappeared while reading index"
                )));
            }
        };

        let parsed = Arc::new(parse_shard_index(sharding, &raw_index, object_size_bytes)?);
        drop(dir_res);
        let _ = self.cache.insert(self.scope, lookup, Arc::new(raw_index));
        session.insert_index(object_key, version, Arc::clone(&parsed));
        Ok(parsed)
    }

    fn fetch_full_shard(
        &self,
        object_key: &str,
        pin: &VersionPin,
        expected_size: u64,
        cancel: &CancelToken,
    ) -> Result<(Vec<u8>, MemoryReservation), ZarrzuelaError> {
        // Reserve full shard input buffer BEFORE dispatching the read.
        let full_res = self
            .memory
            .try_reserve(expected_size, MemoryCategory::InputBuffer)?;
        let req = ReadRequest {
            scope: self.scope.clone(),
            key: object_key.to_owned(),
            role: ObjectRole::Measurement,
            pin: pin.clone(),
            cancel: cancel.clone(),
        };
        let (outcome, _attempts) =
            self.scheduler
                .execute_with_retry(self.scope, cancel, |attempt| {
                    if attempt > 1 {
                        self.counters.record_retry()?;
                    } else {
                        self.counters.record_request()?;
                    }
                    self.store.get_object(&req)
                })?;
        match outcome {
            ReadOutcome::Present {
                data,
                version: observed_ver,
                wire_bytes,
                ..
            } => {
                validate_version_pin(pin, &observed_ver, object_key)?;
                if (data.len() as u64) != expected_size {
                    self.counters.record_response(
                        ObjectRole::Measurement,
                        WireByteCategory::Failed,
                        wire_bytes,
                    )?;
                    return Err(ZarrzuelaError::source_changed(format!(
                        "shard '{object_key}' size changed during read"
                    )));
                }
                self.counters.record_response(
                    ObjectRole::Measurement,
                    WireByteCategory::Payload,
                    wire_bytes,
                )?;
                Ok((data, full_res))
            }
            ReadOutcome::Absent => Err(ZarrzuelaError::source_changed(format!(
                "shard '{object_key}' disappeared during full read"
            ))),
        }
    }

    fn fetch_planned_range(
        &self,
        object_key: &str,
        pin: &VersionPin,
        planned: &PlannedShardRange,
        cancel: &CancelToken,
    ) -> Result<(Vec<u8>, MemoryReservation), ZarrzuelaError> {
        // Reserve exact range buffer BEFORE dispatching the read.
        let buf_res = self
            .memory
            .try_reserve(planned.physical_range.len(), MemoryCategory::InputBuffer)?;
        let req = ReadRequest {
            scope: self.scope.clone(),
            key: object_key.to_owned(),
            role: ObjectRole::Measurement,
            pin: pin.clone(),
            cancel: cancel.clone(),
        };
        let (outcome, _attempts) =
            self.scheduler
                .execute_with_retry(self.scope, cancel, |attempt| {
                    if attempt > 1 {
                        self.counters.record_retry()?;
                    } else {
                        self.counters.record_request()?;
                    }
                    self.store.get_range(&req, planned.physical_range)
                })?;
        match outcome {
            ReadOutcome::Present {
                data,
                version: observed_ver,
                wire_bytes,
                ..
            } => {
                validate_version_pin(pin, &observed_ver, object_key)?;
                if (data.len() as u64) != planned.physical_range.len() {
                    self.counters.record_response(
                        ObjectRole::Measurement,
                        WireByteCategory::Failed,
                        wire_bytes,
                    )?;
                    return Err(ZarrzuelaError::corrupt_data(format!(
                        "range read length mismatch for shard '{object_key}'"
                    )));
                }
                // Attribute useful inner-chunk bytes to Payload and gap/over-reads to Extra.
                self.counters.record_response(
                    ObjectRole::Measurement,
                    WireByteCategory::Payload,
                    planned.payload_bytes,
                )?;
                let extra_wire = wire_bytes.saturating_sub(planned.physical_range.len());
                let total_extra = planned.extra_bytes.saturating_add(extra_wire);
                if total_extra > 0 {
                    self.counters.record_response(
                        ObjectRole::Measurement,
                        WireByteCategory::Extra,
                        total_extra,
                    )?;
                }
                Ok((data, buf_res))
            }
            ReadOutcome::Absent => Err(ZarrzuelaError::source_changed(format!(
                "shard '{object_key}' disappeared during range read"
            ))),
        }
    }

    fn decode_tiles_from_full_buffer(
        &self,
        desc: &ArrayDescriptor,
        decoder: &ZarrsDecoder,
        shard_idx: &ShardIndex,
        tile_jobs: &[&InnerTileJob],
        full_bytes: &[u8],
        session: &ForecastSession,
    ) -> Result<BTreeMap<DecodeUnitKey, Arc<DecodedUnit>>, ZarrzuelaError> {
        let mut decoded_by_ord: BTreeMap<usize, Arc<DecodedUnit>> = BTreeMap::new();
        let mut tiles = BTreeMap::new();
        for tile_job in tile_jobs {
            let ord = shard_idx.inner_coords_to_ordinal(&tile_job.inner_coords)?;
            let unit = if let Some(existing) = decoded_by_ord.get(&ord) {
                Arc::clone(existing)
            } else {
                let fresh = match shard_idx.slot_by_ordinal(ord)? {
                    ShardSlot::Empty => Arc::new(decoder.fill_unit(desc, self.memory)?),
                    ShardSlot::Present(range) => {
                        let slice = &full_bytes[range.start as usize..range.end as usize];
                        let u = Arc::new(decoder.decode_inner_chunk(desc, slice, self.memory)?);
                        self.counters.record_decode(u.byte_len())?;
                        u
                    }
                };
                decoded_by_ord.insert(ord, Arc::clone(&fresh));
                fresh
            };
            session.insert_tile(tile_job.key.clone(), Arc::clone(&unit));
            tiles.insert(tile_job.key.clone(), unit);
        }
        Ok(tiles)
    }
}

struct SingleShardOutput {
    tiles: BTreeMap<DecodeUnitKey, Arc<DecodedUnit>>,
    strategy: ReadStrategy,
    read_shard_object: bool,
    reused_tile_count: usize,
    versions: Vec<ManifestObject>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codecs::extract_value;
    use crate::codecs::shard::EMPTY_SLOT_SENTINEL;
    use crate::layout::{CodecSpec, Endianness, ShardIndexLocation};
    use crate::model::{
        ArrayPath, BBox, LeadRange, LonLat, MemoryBudget, ScanRequest, SourceSpec, parse_utc_z,
    };
    use crate::products::WeatherNext3Adapter;
    use crate::selection::LocalRange;
    use crate::store::identity::{BillingContext, PrincipalScope, StoreBackend};
    use crate::store::{ByteRange, LocalStore};
    use serde_json::Value;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn wn3_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../build/fixtures/wn3")
    }

    fn open_ctx() -> (
        Arc<LocalStore>,
        AccessScope,
        OriginScheduler,
        AuthorizedCache,
        MemoryPool,
        CostProfileSnapshot,
        ExecutionCounters,
        CancelToken,
    ) {
        let store = Arc::new(LocalStore::open(wn3_root()).unwrap());
        let scope = AccessScope::new(
            StoreBackend::Local,
            store.canonical_root().to_owned(),
            PrincipalScope::Public,
            BillingContext::None,
            0,
            0,
        )
        .unwrap();
        let scheduler = OriginScheduler::new(None);
        let cache = AuthorizedCache::new(None);
        let memory = MemoryPool::new(MemoryBudget::DEFAULT);
        let profile = CostProfileSnapshot::bootstrap(StoreBackend::Local, 8);
        let counters = ExecutionCounters::new();
        let cancel = CancelToken::new();
        (
            store, scope, scheduler, cache, memory, profile, counters, cancel,
        )
    }

    fn load_desc(array_path: &str) -> ArrayDescriptor {
        let raw = fs::read_to_string(wn3_root().join(array_path).join("zarr.json")).unwrap();
        ArrayDescriptor::from_v3(ArrayPath::parse(array_path).unwrap(), &raw).unwrap()
    }

    fn load_truth() -> Value {
        serde_json::from_str(&fs::read_to_string(wn3_root().join("forecast_truth.json")).unwrap())
            .unwrap()
    }

    fn make_synthetic_shard_index(slots: &[(u64, u64)], object_size_bytes: u64) -> ShardIndex {
        let inner_count = slots.len() as u64;
        let index_byte_len = inner_count * 16 + 4;
        let sharding = ShardingSpec {
            inner_chunk_shape: vec![1, 4],
            inner_grid_shape: vec![1, inner_count],
            inner_chunk_count: inner_count,
            inner_codecs: vec![CodecSpec::Bytes {
                endian: Endianness::Little,
            }],
            index_codecs: vec![
                CodecSpec::Bytes {
                    endian: Endianness::Little,
                },
                CodecSpec::Crc32c,
            ],
            index_location: ShardIndexLocation::End,
            index_byte_len: Some(index_byte_len),
        };
        let mut raw = Vec::with_capacity(index_byte_len as usize);
        for &(off, len) in slots {
            raw.extend_from_slice(&off.to_le_bytes());
            raw.extend_from_slice(&len.to_le_bytes());
        }
        let crc = crc32c::crc32c(&raw);
        raw.extend_from_slice(&crc.to_le_bytes());
        parse_shard_index(&sharding, &raw, object_size_bytes).unwrap()
    }

    #[test]
    fn wn3_50_stations_360_leads_matches_truth_with_zero_dup_decodes() {
        let (store, scope, scheduler, cache, memory, profile, counters, cancel) = open_ctx();
        let coords = WeatherNext3Adapter::load_group_coordinates(
            store.clone(),
            &scope,
            &cancel,
            &memory,
            "res_0p1",
            &BTreeMap::new(),
        )
        .unwrap();
        let desc = load_desc("res_0p1/temperature_2m_mean");
        let truth = load_truth();
        let stations: Vec<LonLat> = truth["stations_seed42"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| {
                LonLat::new(p["longitude"].as_f64().unwrap(), p["latitude"].as_f64().unwrap())
                    .unwrap()
            })
            .collect();

        let mut req = ScanRequest::new(
            SourceSpec::parse("collection:weathernext3").unwrap(),
            ArrayPath::parse("res_0p1/temperature_2m_mean").unwrap(),
        );
        req.init_time = Some(parse_utc_z("2026-12-22T00:00:00Z").unwrap());
        req.lead_range = Some(LeadRange::new(1, 361).unwrap());
        req.locations = Some(stations);

        let resolved = WeatherNext3Adapter::resolve_query(&desc, &coords, &req).unwrap();
        let plan = ShardJobPlan::from_selection(&desc, &resolved.query.selection).unwrap();
        // 360 leads / 48 leads per shard (8) x 2 lat shards x 2 lon shards = 32 unique shards.
        assert_eq!(plan.total_shards, 32);

        let pinned = BTreeMap::new();
        let exec = ForecastExecutor {
            store,
            scope: &scope,
            scheduler: &scheduler,
            cache: &cache,
            counters: &counters,
            memory: &memory,
            profile: &profile,
            cancel: &cancel,
            pinned_versions: &pinned,
            config: ForecastExecConfig::default(),
        };
        let result = exec.execute(&desc, &plan).unwrap();
        assert_eq!(result.unique_shard_reads, 32);

        // Verify all 18,000 positions match truth counts & sum.
        let mut total_rows = 0usize;
        let mut non_null = 0usize;
        let mut sum = 0.0f64;
        for u in resolved.query.selection.iter_decode_units() {
            let unit = result.tiles.get(&u.key).unwrap();
            let consumers = resolved.query.selection.expand_unit_consumers(&u);
            let lead_span = &u.slice_spans[1];
            for range in &lead_span.ranges {
                for local_lead in range.local_start..range.local_stop {
                    for c in &consumers {
                        let s = extract_value(
                            unit,
                            &desc,
                            &[0, local_lead, c.local_coords[0], c.local_coords[1]],
                        )
                        .unwrap();
                        total_rows += 1;
                        if let Some(v) = s.as_f64()
                            && !v.is_nan()
                        {
                            non_null += 1;
                            sum += v;
                        }
                    }
                }
            }
        }
        assert_eq!(total_rows, 18_000);
        assert_eq!(
            non_null,
            truth["station_series_50x360"]["non_null_positions"]
                .as_u64()
                .unwrap() as usize
        );
        let expected_sum = truth["station_series_50x360"]["sum_non_null"]
            .as_f64()
            .unwrap();
        assert!(
            (sum - expected_sum).abs() < 1e-3,
            "got {sum}, expected {expected_sum}"
        );

        let snap = counters.snapshot();
        assert_eq!(
            snap.unique_decodes,
            (plan.total_unique_inner_tiles - 1) as u64
        ); // 1 empty inner slot in shard 7
        assert!(snap.index_bytes > 0);
        assert!(snap.payload_bytes > 0);
        assert_eq!(
            snap.measurement_wire_bytes,
            snap.index_bytes + snap.payload_bytes + snap.extra_bytes
        );

        drop(result);
        assert_eq!(memory.snapshot().current_bytes, 0);
    }

    #[test]
    fn adjacent_frames_share_decoded_tiles_and_lead_48_49_cross_shard() {
        let (store, scope, scheduler, cache, memory, profile, counters, cancel) = open_ctx();
        let coords = WeatherNext3Adapter::load_group_coordinates(
            store.clone(),
            &scope,
            &cancel,
            &memory,
            "res_0p1",
            &BTreeMap::new(),
        )
        .unwrap();
        let desc = load_desc("res_0p1/temperature_2m_mean");
        let init0 = parse_utc_z("2026-12-22T00:00:00Z").unwrap();
        let mut req = ScanRequest::new(
            SourceSpec::parse("collection:weathernext3").unwrap(),
            ArrayPath::parse("res_0p1/temperature_2m_mean").unwrap(),
        );
        req.init_time = Some(init0);
        // Leads 24 & 25 share shard 0 tiles; leads 48 (shard 0) & 49 (shard 1) cross shard boundary.
        req.lead_range = Some(LeadRange::new(24, 50).unwrap());
        req.bbox = Some(BBox::new(105.0, 31.0, 112.0, 40.0).unwrap());

        let resolved = WeatherNext3Adapter::resolve_query(&desc, &coords, &req).unwrap();
        let plan = ShardJobPlan::from_selection(&desc, &resolved.query.selection).unwrap();
        // Leads 24..=49 cross 2 lead shards x 2 lat shards x 2 lon shards = 8 unique shards.
        assert_eq!(plan.total_shards, 8);

        let pinned = BTreeMap::new();
        let exec = ForecastExecutor {
            store,
            scope: &scope,
            scheduler: &scheduler,
            cache: &cache,
            counters: &counters,
            memory: &memory,
            profile: &profile,
            cancel: &cancel,
            pinned_versions: &pinned,
            config: ForecastExecConfig::default(),
        };
        let res = exec.execute(&desc, &plan).unwrap();
        assert_eq!(res.unique_shard_reads, 8);
        // Every inner tile in shard 0 is decoded ONCE across all 25 leads (24..=48)!
        assert_eq!(
            counters.snapshot().unique_decodes,
            plan.total_unique_inner_tiles as u64
        );

        // Spot-check map lead 24 sum matches forecast_truth.json (70537.5 over 270 cells).
        let truth = load_truth();
        let mut map_sum = 0.0f64;
        let mut map_count = 0usize;
        for u in resolved.query.selection.iter_decode_units() {
            let lead_span = &u.slice_spans[1];
            let has_lead_24 = lead_span
                .ranges
                .iter()
                .any(|r| r.global_start <= 23 && 23 < r.global_start + r.len());
            if !has_lead_24 || u.key.outer_chunk_coords[1] != 0 {
                continue;
            }
            let unit = res.tiles.get(&u.key).unwrap();
            let lat_r: Vec<LocalRange> = u.slice_spans[2].ranges.clone();
            let lon_r: Vec<LocalRange> = u.slice_spans[3].ranges.clone();
            for lr in &lat_r {
                for l_lat in lr.local_start..lr.local_stop {
                    for xr in &lon_r {
                        for l_lon in xr.local_start..xr.local_stop {
                            let v = extract_value(unit, &desc, &[0, 23, l_lat, l_lon])
                                .unwrap()
                                .as_f64()
                                .unwrap();
                            map_sum += v;
                            map_count += 1;
                        }
                    }
                }
            }
        }
        assert_eq!(map_count, 270);
        assert!((map_sum - truth["map_lead24_box"]["sum_value"].as_f64().unwrap()).abs() < 1e-3);
    }

    #[test]
    fn session_retains_tiles_and_shares_indices_across_adjacent_batches() {
        let (store, scope, scheduler, cache, memory, profile, _c, cancel) = open_ctx();
        let counters = ExecutionCounters::with_cache_admission(
            cache.residency_snapshot(&scope, store.canonical_root()),
        );
        let coords = WeatherNext3Adapter::load_group_coordinates(
            store.clone(),
            &scope,
            &cancel,
            &memory,
            "res_0p1",
            &BTreeMap::new(),
        )
        .unwrap();
        let desc = load_desc("res_0p1/temperature_2m_mean");
        let init0 = parse_utc_z("2026-12-22T00:00:00Z").unwrap();

        let pinned = BTreeMap::new();
        let exec = ForecastExecutor {
            store,
            scope: &scope,
            scheduler: &scheduler,
            cache: &cache,
            counters: &counters,
            memory: &memory,
            profile: &profile,
            cancel: &cancel,
            pinned_versions: &pinned,
            config: ForecastExecConfig::default(),
        };
        let session = ForecastSession::new();

        // Batch 1: lead 24 on a subset bbox.
        let mut req1 = ScanRequest::new(
            SourceSpec::parse("collection:weathernext3").unwrap(),
            ArrayPath::parse("res_0p1/temperature_2m_mean").unwrap(),
        );
        req1.init_time = Some(init0);
        req1.lead_range = Some(LeadRange::new(24, 25).unwrap());
        req1.bbox = Some(BBox::new(105.0, 31.0, 107.0, 34.0).unwrap());
        let r1 = WeatherNext3Adapter::resolve_query(&desc, &coords, &req1).unwrap();
        let p1 = ShardJobPlan::from_selection(&desc, &r1.query.selection).unwrap();
        let out1 = exec.execute_in_session(&desc, &p1, &session).unwrap();
        let decodes_after_b1 = counters.snapshot().unique_decodes;
        let idx_bytes_after_b1 = counters.snapshot().index_bytes;
        assert!(decodes_after_b1 > 0);
        assert_eq!(out1.reused_tile_count, 0);

        // Batch 2: leads 24..=25 over the wider bbox (reuses batch 1 tiles + shard 0 index!).
        let mut req2 = ScanRequest::new(
            SourceSpec::parse("collection:weathernext3").unwrap(),
            ArrayPath::parse("res_0p1/temperature_2m_mean").unwrap(),
        );
        req2.init_time = Some(init0);
        req2.lead_range = Some(LeadRange::new(24, 26).unwrap());
        req2.bbox = Some(BBox::new(105.0, 31.0, 112.0, 40.0).unwrap());
        let r2 = WeatherNext3Adapter::resolve_query(&desc, &coords, &req2).unwrap();
        let p2 = ShardJobPlan::from_selection(&desc, &r2.query.selection).unwrap();
        let out2 = exec.execute_in_session(&desc, &p2, &session).unwrap();

        let snap = counters.snapshot();
        assert!(out2.reused_tile_count > 0);
        assert_eq!(snap.intra_scan_reuses.decoded, out2.reused_tile_count as u64);
        let index_byte_len = desc.sharding().unwrap().index_byte_len.unwrap();
        let new_shards = p2.total_shards.saturating_sub(p1.total_shards) as u64;
        assert_eq!(snap.intra_scan_reuses.index, p1.total_shards as u64);
        assert_eq!(snap.index_bytes, idx_bytes_after_b1 + new_shards * index_byte_len);
        assert_eq!(snap.cache.index.hits, 0);
        assert_eq!(snap.unique_decodes, p2.total_unique_inner_tiles as u64);

        // Session must refuse reuse under a different authorization scope.
        let other_scope = AccessScope::verified_private(
            StoreBackend::Local,
            exec.store.canonical_root(),
            "test-provider",
            "other-user",
            BillingContext::None,
        )
        .unwrap();
        let other_exec = ForecastExecutor {
            store: exec.store.clone(),
            scope: &other_scope,
            scheduler: &scheduler,
            cache: &cache,
            counters: &counters,
            memory: &memory,
            profile: &profile,
            cancel: &cancel,
            pinned_versions: &pinned,
            config: ForecastExecConfig::default(),
        };
        assert_eq!(
            other_exec.execute_in_session(&desc, &p1, &session).unwrap_err().code(),
            ErrorCode::AccessDenied
        );

        drop(out1);
        drop(out2);
        drop(session);
        assert_eq!(memory.snapshot().current_bytes, 0);
    }

    #[test]
    fn index_sharing_respects_authorization_and_version_scopes() {
        let (store, public_scope, scheduler, cache, memory, profile, _c, cancel) = open_ctx();
        let desc = load_desc("res_0p1/temperature_2m_mean");
        let sel = {
            let coords = WeatherNext3Adapter::load_group_coordinates(
                store.clone(),
                &public_scope,
                &cancel,
                &memory,
                "res_0p1",
                &BTreeMap::new(),
            )
            .unwrap();
            let mut req = ScanRequest::new(
                SourceSpec::parse("collection:weathernext3").unwrap(),
                ArrayPath::parse("res_0p1/temperature_2m_mean").unwrap(),
            );
            req.init_time = Some(parse_utc_z("2026-12-22T00:00:00Z").unwrap());
            req.lead_range = Some(LeadRange::new(1, 2).unwrap());
            req.locations = Some(vec![LonLat::new(106.5, 37.5).unwrap()]);
            WeatherNext3Adapter::resolve_query(&desc, &coords, &req)
                .unwrap()
                .query
                .selection
        };
        let plan = ShardJobPlan::from_selection(&desc, &sel).unwrap();
        let pinned = BTreeMap::new();

        // First scan populates AuthorizedCache index layer.
        let c1 = ExecutionCounters::with_cache_admission(
            cache.residency_snapshot(&public_scope, store.canonical_root()),
        );
        let e1 = ForecastExecutor {
            store: store.clone(),
            scope: &public_scope,
            scheduler: &scheduler,
            cache: &cache,
            counters: &c1,
            memory: &memory,
            profile: &profile,
            cancel: &cancel,
            pinned_versions: &pinned,
            config: ForecastExecConfig::default(),
        };
        let _ = e1.execute(&desc, &plan).unwrap();
        assert_eq!(c1.snapshot().cache.index.misses, 1);
        assert!(c1.snapshot().index_bytes > 0);

        // Second scan under the same scope hits AuthorizedCache with 0 index wire bytes.
        let c2 = ExecutionCounters::with_cache_admission(
            cache.residency_snapshot(&public_scope, store.canonical_root()),
        );
        let e2 = ForecastExecutor {
            store: store.clone(),
            scope: &public_scope,
            scheduler: &scheduler,
            cache: &cache,
            counters: &c2,
            memory: &memory,
            profile: &profile,
            cancel: &cancel,
            pinned_versions: &pinned,
            config: ForecastExecConfig::default(),
        };
        let _ = e2.execute(&desc, &plan).unwrap();
        assert_eq!(c2.snapshot().cache.index.hits, 1);
        assert_eq!(c2.snapshot().index_bytes, 0);

        // Different principal must NOT see the public scope's cached index entry.
        let private_scope = AccessScope::verified_private(
            StoreBackend::Local,
            store.canonical_root(),
            "test-provider",
            "alice",
            BillingContext::None,
        )
        .unwrap();
        let c3 = ExecutionCounters::with_cache_admission(
            cache.residency_snapshot(&private_scope, store.canonical_root()),
        );
        let e3 = ForecastExecutor {
            store,
            scope: &private_scope,
            scheduler: &scheduler,
            cache: &cache,
            counters: &c3,
            memory: &memory,
            profile: &profile,
            cancel: &cancel,
            pinned_versions: &pinned,
            config: ForecastExecConfig::default(),
        };
        let _ = e3.execute(&desc, &plan).unwrap();
        assert_eq!(c3.snapshot().cache.index.hits, 0);
        assert_eq!(c3.snapshot().cache.index.misses, 1);
        assert!(c3.snapshot().index_bytes > 0);
    }

    #[test]
    fn choose_shard_strategy_orders_physically_and_contrasts_objectives() {
        // Non-monotonic physical layout with a 64 KiB gap between slot 2 and slot 0:
        // slot 2: [0, 32 KiB), gap: 64 KiB, slot 0: [96 KiB, 128 KiB), slot 1: EMPTY, slot 3: [128 KiB, 2 MiB)
        let kib = 1024_u64;
        let index_len = 4 * 16 + 4;
        let obj_size = 2 * 1024 * kib + index_len;
        let idx = make_synthetic_shard_index(
            &[
                (96 * kib, 32 * kib),
                (EMPTY_SLOT_SENTINEL, EMPTY_SLOT_SENTINEL),
                (0, 32 * kib),
                (128 * kib, 2 * 1024 * kib - 128 * kib),
            ],
            obj_size,
        );
        let req = vec![vec![0, 0], vec![0, 1], vec![0, 2]];

        let high_lat =
            CostProfileSnapshot::fixed(1, 50.0, 100.0 * 1024.0 * 1024.0, 5e8, 2e9, 1);
        let low_lat =
            CostProfileSnapshot::fixed(2, 0.2, 100.0 * 1024.0 * 1024.0, 5e8, 2e9, 1);

        // Bandwidth mode never merges across a 64 KiB gap and keeps exact physical order [2, 0].
        let bw = choose_shard_strategy(&idx, &req, Objective::Bandwidth, &high_lat, 128 * kib)
            .unwrap();
        assert_eq!(bw.strategy, ReadStrategy::ExactRanges);
        assert_eq!(bw.range_plan.empty_ordinals, vec![1]);
        assert_eq!(bw.range_plan.ranges.len(), 2);
        assert_eq!(
            bw.range_plan.ranges[0].physical_range,
            ByteRange::new(0, 32 * kib).unwrap()
        );
        assert_eq!(
            bw.range_plan.ranges[1].physical_range,
            ByteRange::new(96 * kib, 128 * kib).unwrap()
        );
        assert_eq!(bw.range_plan.total_extra_bytes, 0);

        // Auto with high latency (50 ms) prefers merging the 64 KiB gap (saves 1 RTT >> 0.6 ms).
        let auto_hi =
            choose_shard_strategy(&idx, &req, Objective::Auto, &high_lat, 128 * kib).unwrap();
        assert_eq!(auto_hi.strategy, ReadStrategy::MergedRanges);
        assert_eq!(auto_hi.range_plan.ranges.len(), 1);
        assert_eq!(auto_hi.range_plan.total_extra_bytes, 64 * kib);

        // Auto with very low latency (0.2 ms) keeps exact ranges (0.2 ms < 0.61 ms transfer).
        let auto_lo =
            choose_shard_strategy(&idx, &req, Objective::Auto, &low_lat, 128 * kib).unwrap();
        assert_eq!(auto_lo.strategy, ReadStrategy::ExactRanges);
        assert_eq!(auto_lo.range_plan.ranges.len(), 2);

        // Adjacent 1 MiB slots coalesce into 1 ExactRange (cheaper than FullRead by index bytes).
        let adj_idx = make_synthetic_shard_index(
            &[(0, 1024 * kib), (1024 * kib, 1024 * kib)],
            2 * 1024 * kib + (2 * 16 + 4),
        );
        let adj_req = vec![vec![0, 0], vec![0, 1]];
        let adj_choice =
            choose_shard_strategy(&adj_idx, &adj_req, Objective::Auto, &high_lat, 0).unwrap();
        assert_eq!(adj_choice.strategy, ReadStrategy::ExactRanges);
        assert_eq!(adj_choice.range_plan.ranges.len(), 1);
        assert_eq!(adj_choice.range_plan.total_extra_bytes, 0);

        // With a tiny gap (16 B) and merge_gap_limit_bytes=0, 2 exact ranges lose to 1 FullRead under
        // high-latency Auto, while Bandwidth still prefers exact ranges (fewer bytes).
        let gapped_idx = make_synthetic_shard_index(
            &[(0, 1024 * kib), (1024 * kib + 16, 1024 * kib)],
            2 * 1024 * kib + 16 + (2 * 16 + 4),
        );
        let gapped_auto =
            choose_shard_strategy(&gapped_idx, &adj_req, Objective::Auto, &high_lat, 0).unwrap();
        assert_eq!(gapped_auto.strategy, ReadStrategy::FullRead);
        let gapped_bw =
            choose_shard_strategy(&gapped_idx, &adj_req, Objective::Bandwidth, &high_lat, 0).unwrap();
        assert_eq!(gapped_bw.strategy, ReadStrategy::ExactRanges);
    }

    #[test]
    fn shard_edges_start_end_corrupt_absent_and_pinned_missing() {
        let (store, scope, scheduler, cache, memory, profile, counters, cancel) = open_ctx();
        let pinned = BTreeMap::new();
        let exec = ForecastExecutor {
            store: store.clone(),
            scope: &scope,
            scheduler: &scheduler,
            cache: &cache,
            counters: &counters,
            memory: &memory,
            profile: &profile,
            cancel: &cancel,
            pinned_versions: &pinned,
            config: ForecastExecConfig::default(),
        };

        // Start & end index with empty inner slot.
        for name in [
            "shard_edges/index_at_start",
            "shard_edges/index_at_end_empty_slot",
        ] {
            let desc = load_desc(name);
            let sel = CompiledSelection::compile(&desc, &BTreeMap::new(), None, true).unwrap();
            let plan = ShardJobPlan::from_selection(&desc, &sel).unwrap();
            let res = exec.execute(&desc, &plan).unwrap();
            assert!(!res.tiles.is_empty());
        }

        // Corrupt CRC shard -> CorruptData.
        let corrupt = load_desc("shard_edges/corrupt_crc_shard");
        let sel = CompiledSelection::compile(&corrupt, &BTreeMap::new(), None, true).unwrap();
        let plan = ShardJobPlan::from_selection(&corrupt, &sel).unwrap();
        assert_eq!(
            exec.execute(&corrupt, &plan).unwrap_err().code(),
            ErrorCode::CorruptData
        );

        // Absent expected published WN3 shard -> Unavailable (NOT fill!).
        let absent = load_desc("shard_edges/absent_target_shard");
        let sel2 = CompiledSelection::compile(&absent, &BTreeMap::new(), None, true).unwrap();
        let plan2 = ShardJobPlan::from_selection(&absent, &sel2).unwrap();
        assert_eq!(
            exec.execute(&absent, &plan2).unwrap_err().code(),
            ErrorCode::Unavailable
        );

        // Non-WN3 store allows legitimate missing shard as fill.
        let fill_exec = ForecastExecutor {
            store: store.clone(),
            scope: &scope,
            scheduler: &scheduler,
            cache: &cache,
            counters: &counters,
            memory: &memory,
            profile: &profile,
            cancel: &cancel,
            pinned_versions: &pinned,
            config: ForecastExecConfig {
                is_wn3_expected_published: false,
                ..ForecastExecConfig::default()
            },
        };
        let fill_res = fill_exec.execute(&absent, &plan2).unwrap();
        assert!(!fill_res.tiles.is_empty());
        assert!(
            fill_res
                .observed_versions
                .iter()
                .any(|m| m.state == crate::model::ObjectState::FillAbsent)
        );

        // Replay manifest pinning that absent shard as present -> SourceChanged.
        let mut pinned_absent = BTreeMap::new();
        pinned_absent.insert(
            "shard_edges/absent_target_shard/c/1/0/0".to_owned(),
            VersionPin::Exact(ObjectVersion::gcs_generation("12345").unwrap()),
        );
        let pinned_exec = ForecastExecutor {
            store,
            scope: &scope,
            scheduler: &scheduler,
            cache: &cache,
            counters: &counters,
            memory: &memory,
            profile: &profile,
            cancel: &cancel,
            pinned_versions: &pinned_absent,
            config: ForecastExecConfig {
                is_wn3_expected_published: false,
                ..ForecastExecConfig::default()
            },
        };
        assert_eq!(
            pinned_exec.execute(&absent, &plan2).unwrap_err().code(),
            ErrorCode::SourceChanged
        );
    }

    #[test]
    fn budget_enforcement_rejects_tiny_budget_and_falls_back_from_full_read() {
        let (store, scope, scheduler, cache, _mem, profile, counters, cancel) = open_ctx();
        let desc = load_desc("res_0p1/temperature_2m_mean");
        let sel = {
            let mem = MemoryPool::new(MemoryBudget::DEFAULT);
            let coords = WeatherNext3Adapter::load_group_coordinates(
                store.clone(),
                &scope,
                &cancel,
                &mem,
                "res_0p1",
                &BTreeMap::new(),
            )
            .unwrap();
            let mut req = ScanRequest::new(
                SourceSpec::parse("collection:weathernext3").unwrap(),
                ArrayPath::parse("res_0p1/temperature_2m_mean").unwrap(),
            );
            req.init_time = Some(parse_utc_z("2026-12-22T00:00:00Z").unwrap());
            req.lead_range = Some(LeadRange::new(1, 2).unwrap());
            req.bbox = Some(BBox::new(105.0, 31.0, 112.0, 40.0).unwrap());
            WeatherNext3Adapter::resolve_query(&desc, &coords, &req)
                .unwrap()
                .query
                .selection
        };
        let plan = ShardJobPlan::from_selection(&desc, &sel).unwrap();
        let pinned = BTreeMap::new();

        // Tiny budget cannot hold shard index -> BudgetExceeded with zero leaked bytes.
        let tiny_mem = MemoryPool::new(MemoryBudget::new(16).unwrap());
        let tiny_exec = ForecastExecutor {
            store: store.clone(),
            scope: &scope,
            scheduler: &scheduler,
            cache: &cache,
            counters: &counters,
            memory: &tiny_mem,
            profile: &profile,
            cancel: &cancel,
            pinned_versions: &pinned,
            config: ForecastExecConfig::default(),
        };
        assert_eq!(
            tiny_exec.execute(&desc, &plan).unwrap_err().code(),
            ErrorCode::BudgetExceeded
        );
        assert_eq!(tiny_mem.snapshot().current_bytes, 0);

        // With high latency FullRead is chosen for shard 0, but when the shard's full
        // size exceeds the budget we should fall back cleanly to ExactRanges!
        let shard_size = fs::metadata(wn3_root().join(&plan.jobs[0].object_key))
            .unwrap()
            .len();
        let tight_budget = (shard_size - 1).max(32 * 1024);
        let tight_mem = MemoryPool::new(MemoryBudget::new(tight_budget).unwrap());
        let high_lat = CostProfileSnapshot::fixed(1, 500.0, 1024.0 * 1024.0, 5e8, 2e9, 1);
        let tight_exec = ForecastExecutor {
            store,
            scope: &scope,
            scheduler: &scheduler,
            cache: &cache,
            counters: &counters,
            memory: &tight_mem,
            profile: &high_lat,
            cancel: &cancel,
            pinned_versions: &pinned,
            config: ForecastExecConfig::default(),
        };
        if let Ok(res) = tight_exec.execute(&desc, &plan) {
            assert_eq!(
                res.strategies_by_shard.get(&plan.jobs[0].outer_coords),
                Some(&ReadStrategy::ExactRanges)
            );
            drop(res);
        }
        assert_eq!(tight_mem.snapshot().current_bytes, 0);
    }

    struct FlakyHeadStore {
        inner: Arc<LocalStore>,
        head_calls: AtomicUsize,
    }

    impl ObjectStore for FlakyHeadStore {
        fn head_object(&self, req: &ReadRequest) -> Result<Option<ObjectMeta>, ZarrzuelaError> {
            let n = self.head_calls.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                return Err(ZarrzuelaError::transport("HTTP 503 transient outage"));
            }
            self.inner.head_object(req)
        }

        fn get_object(&self, req: &ReadRequest) -> Result<ReadOutcome<Vec<u8>>, ZarrzuelaError> {
            self.inner.get_object(req)
        }

        fn get_range(
            &self,
            req: &ReadRequest,
            range: ByteRange,
        ) -> Result<ReadOutcome<Vec<u8>>, ZarrzuelaError> {
            self.inner.get_range(req, range)
        }

        fn backend(&self) -> StoreBackend {
            self.inner.backend()
        }

        fn canonical_root(&self) -> &str {
            self.inner.canonical_root()
        }

        fn supports_range_reads(&self) -> bool {
            self.inner.supports_range_reads()
        }
    }

    #[test]
    fn retry_counting_does_not_double_count_requests() {
        let (local, scope, _s, cache, memory, profile, counters, cancel) = open_ctx();
        let sched = OriginScheduler::with_config(
            crate::scheduler::SchedulerConfig {
                initial_backoff: std::time::Duration::from_millis(1),
                max_backoff: std::time::Duration::from_millis(2),
                ..crate::scheduler::SchedulerConfig::default()
            },
            None,
        );
        let desc = load_desc("res_0p1/temperature_2m_mean");
        let coords = WeatherNext3Adapter::load_group_coordinates(
            local.clone(),
            &scope,
            &cancel,
            &memory,
            "res_0p1",
            &BTreeMap::new(),
        )
        .unwrap();
        let mut req = ScanRequest::new(
            SourceSpec::parse("collection:weathernext3").unwrap(),
            ArrayPath::parse("res_0p1/temperature_2m_mean").unwrap(),
        );
        req.init_time = Some(parse_utc_z("2026-12-22T00:00:00Z").unwrap());
        req.lead_range = Some(LeadRange::new(1, 2).unwrap());
        req.locations = Some(vec![LonLat::new(106.5, 37.5).unwrap()]);
        let sel = WeatherNext3Adapter::resolve_query(&desc, &coords, &req)
            .unwrap()
            .query
            .selection;
        let plan = ShardJobPlan::from_selection(&desc, &sel).unwrap();

        let flaky = Arc::new(FlakyHeadStore {
            inner: local,
            head_calls: AtomicUsize::new(0),
        });
        let pinned = BTreeMap::new();
        let exec = ForecastExecutor {
            store: flaky,
            scope: &scope,
            scheduler: &sched,
            cache: &cache,
            counters: &counters,
            memory: &memory,
            profile: &profile,
            cancel: &cancel,
            pinned_versions: &pinned,
            config: ForecastExecConfig::default(),
        };
        let _ = exec.execute(&desc, &plan).unwrap();
        let snap = counters.snapshot();
        // 1 failed HEAD + 1 succeeded HEAD + 1 index GET + 1 range GET = 4 requests, 1 retry.
        assert_eq!(snap.retries, 1);
        assert_eq!(snap.requests, 4);
    }
}
