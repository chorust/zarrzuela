//! Per-origin bounded request scheduler with dynamic throttling backoff,
//! scope revocation checks, RAII permit retention, and cancelable bounded retries.

use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::model::{ErrorCode, ZarrzuelaError};
use crate::store::gcs::is_throttle_error;
use crate::store::identity::{AccessScope, ScopeRegistry};
use crate::store::{CancelToken, is_retryable_error};

/// Default starting concurrent outbound request slots per origin.
pub const INITIAL_SLOTS_PER_ORIGIN: usize = 8;

/// Hard minimum concurrent slots per origin (also used as floor for cost estimation).
pub const MIN_SLOTS_PER_ORIGIN: usize = 1;

/// Default maximum transient retry attempts per logical read.
pub const MAX_TRANSIENT_RETRIES: u32 = 3;

/// Default logical read deadline across all retries (120 seconds).
pub const LOGICAL_READ_DEADLINE: Duration = Duration::from_secs(120);

/// Default initial exponential retry backoff.
pub const DEFAULT_INITIAL_BACKOFF: Duration = Duration::from_millis(100);

/// Default maximum exponential retry backoff.
pub const DEFAULT_MAX_BACKOFF: Duration = Duration::from_secs(4);

/// Consecutive non-throttled successes required before recovering one concurrency slot.
pub const RECOVERY_SUCCESS_THRESHOLD: u32 = 8;

/// Scheduler wait poll quantum when waiting for a concurrency permit.
const PERMIT_WAIT_SLICE: Duration = Duration::from_millis(10);

/// Configuration governing per-origin concurrency and retry limits.
#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    pub initial_slots: usize,
    pub max_retries: u32,
    pub logical_deadline: Duration,
    pub initial_backoff: Duration,
    pub max_backoff: Duration,
    pub recovery_threshold: u32,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            initial_slots: INITIAL_SLOTS_PER_ORIGIN,
            max_retries: MAX_TRANSIENT_RETRIES,
            logical_deadline: LOGICAL_READ_DEADLINE,
            initial_backoff: DEFAULT_INITIAL_BACKOFF,
            max_backoff: DEFAULT_MAX_BACKOFF,
            recovery_threshold: RECOVERY_SUCCESS_THRESHOLD,
        }
    }
}

/// Deterministic clock/sleep seam used for testing deadlines and backoff cancellation.
#[cfg(any(test, feature = "test-controls"))]
pub trait SchedulerClock: Send + Sync + std::fmt::Debug {
    fn now(&self) -> Duration;
    /// Sleeps up to `duration` or until `cancel` triggers.
    /// Returns `true` if cancelled early, `false` if the sleep finished normally.
    fn sleep_cancelable(&self, duration: Duration, cancel: &CancelToken) -> bool;
}

#[derive(Debug)]
struct SystemClock {
    epoch: Instant,
}

impl SystemClock {
    fn new() -> Self {
        Self {
            epoch: Instant::now(),
        }
    }

    fn now(&self) -> Duration {
        self.epoch.elapsed()
    }

    fn sleep_cancelable(&self, duration: Duration, cancel: &CancelToken) -> bool {
        cancel.wait_timeout(duration)
    }
}

#[derive(Debug)]
enum ClockKind {
    System(SystemClock),
    #[cfg(any(test, feature = "test-controls"))]
    Injected(Arc<dyn SchedulerClock>),
}

impl ClockKind {
    fn now(&self) -> Duration {
        match self {
            Self::System(c) => c.now(),
            #[cfg(any(test, feature = "test-controls"))]
            Self::Injected(c) => c.now(),
        }
    }

    fn sleep_cancelable(&self, duration: Duration, cancel: &CancelToken) -> bool {
        match self {
            Self::System(c) => c.sleep_cancelable(duration, cancel),
            #[cfg(any(test, feature = "test-controls"))]
            Self::Injected(c) => c.sleep_cancelable(duration, cancel),
        }
    }
}

#[derive(Debug)]
struct OriginState {
    limit: usize,
    active: usize,
    consecutive_ok: u32,
}

impl OriginState {
    fn new(initial_limit: usize) -> Self {
        Self {
            limit: initial_limit.max(MIN_SLOTS_PER_ORIGIN),
            active: 0,
            consecutive_ok: 0,
        }
    }
}

struct SchedulerInner {
    config: SchedulerConfig,
    clock: ClockKind,
    scope_registry: Option<ScopeRegistry>,
    origins: Mutex<HashMap<String, OriginState>>,
    cvar: Condvar,
}

/// Thread-safe per-origin bounded request scheduler with throttling backoff,
/// scope validation, and bounded cancelable retries.
#[derive(Clone)]
pub struct OriginScheduler {
    inner: Arc<SchedulerInner>,
}

impl std::fmt::Debug for OriginScheduler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OriginScheduler")
            .field("initial_slots", &self.inner.config.initial_slots)
            .field("max_retries", &self.inner.config.max_retries)
            .field("logical_deadline", &self.inner.config.logical_deadline)
            .finish()
    }
}

impl OriginScheduler {
    /// Creates a scheduler using default settings (8 initial slots, 3 retries, 120s deadline).
    #[must_use]
    pub fn new(scope_registry: Option<ScopeRegistry>) -> Self {
        Self::with_config(SchedulerConfig::default(), scope_registry)
    }

    /// Creates a scheduler with explicit configuration.
    #[must_use]
    pub fn with_config(config: SchedulerConfig, scope_registry: Option<ScopeRegistry>) -> Self {
        let mut cfg = config;
        cfg.initial_slots = cfg.initial_slots.max(MIN_SLOTS_PER_ORIGIN);
        cfg.recovery_threshold = cfg.recovery_threshold.max(1);
        Self {
            inner: Arc::new(SchedulerInner {
                config: cfg,
                clock: ClockKind::System(SystemClock::new()),
                scope_registry,
                origins: Mutex::new(HashMap::new()),
                cvar: Condvar::new(),
            }),
        }
    }

    /// Creates a scheduler with an injected deterministic clock (test/test-controls only).
    #[cfg(any(test, feature = "test-controls"))]
    #[must_use]
    pub fn with_clock(
        config: SchedulerConfig,
        scope_registry: Option<ScopeRegistry>,
        clock: Arc<dyn SchedulerClock>,
    ) -> Self {
        let mut cfg = config;
        cfg.initial_slots = cfg.initial_slots.max(MIN_SLOTS_PER_ORIGIN);
        cfg.recovery_threshold = cfg.recovery_threshold.max(1);
        Self {
            inner: Arc::new(SchedulerInner {
                config: cfg,
                clock: ClockKind::Injected(clock),
                scope_registry,
                origins: Mutex::new(HashMap::new()),
                cvar: Condvar::new(),
            }),
        }
    }

    /// Returns currently free scheduler slots for `origin`, floored at `1` for planning.
    #[must_use]
    pub fn available_slots(&self, origin: &str) -> usize {
        let origins = self
            .inner
            .origins
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match origins.get(origin) {
            Some(st) => st.limit.saturating_sub(st.active).max(MIN_SLOTS_PER_ORIGIN),
            None => self.inner.config.initial_slots.max(MIN_SLOTS_PER_ORIGIN),
        }
    }

    /// Returns the current dynamic concurrency limit for `origin`.
    #[must_use]
    pub fn current_limit(&self, origin: &str) -> usize {
        let origins = self
            .inner
            .origins
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        origins
            .get(origin)
            .map_or(self.inner.config.initial_slots, |st| st.limit)
    }

    /// Returns the number of permits currently held (in flight) for `origin`.
    #[must_use]
    pub fn active_count(&self, origin: &str) -> usize {
        let origins = self
            .inner
            .origins
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        origins.get(origin).map_or(0, |st| st.active)
    }

    fn read_deadline(&self) -> Duration {
        self.inner
            .clock
            .now()
            .saturating_add(self.inner.config.logical_deadline)
    }

    fn remaining(&self, deadline: Duration) -> Result<Duration, ZarrzuelaError> {
        let remaining = deadline.saturating_sub(self.inner.clock.now());
        if remaining.is_zero() {
            return Err(ZarrzuelaError::transport("logical read deadline exceeded"));
        }
        Ok(remaining)
    }

    /// Validates scope authorization and waits up to the logical read deadline for a permit.
    /// The returned [`OriginPermit`] remains active until dropped.
    pub fn acquire(
        &self,
        scope: &AccessScope,
        cancel: &CancelToken,
    ) -> Result<OriginPermit<'_>, ZarrzuelaError> {
        self.acquire_until(scope, cancel, self.read_deadline())
    }

    fn acquire_until(
        &self,
        scope: &AccessScope,
        cancel: &CancelToken,
        deadline: Duration,
    ) -> Result<OriginPermit<'_>, ZarrzuelaError> {
        let origin = scope.origin();
        loop {
            cancel.check()?;
            if let Some(reg) = &self.inner.scope_registry {
                reg.validate_scope(scope)?;
            }
            let mut origins = self
                .inner
                .origins
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            cancel.check()?;
            let remaining = self.remaining(deadline)?;
            let st = match origins.get_mut(origin) {
                Some(st) => st,
                None => origins
                    .entry(origin.to_owned())
                    .or_insert_with(|| OriginState::new(self.inner.config.initial_slots)),
            };
            if st.active < st.limit {
                st.active += 1;
                return Ok(OriginPermit {
                    scheduler: self,
                    origin: origin.to_owned(),
                    outcome: PermitOutcome::Neutral,
                });
            }

            let wait = PERMIT_WAIT_SLICE.min(remaining);
            #[cfg(any(test, feature = "test-controls"))]
            if let ClockKind::Injected(clock) = &self.inner.clock {
                drop(origins);
                if clock.sleep_cancelable(wait, cancel) {
                    return Err(ZarrzuelaError::cancelled("cancelled waiting for origin permit"));
                }
                continue;
            }
            drop(
                self.inner
                    .cvar
                    .wait_timeout(origins, wait)
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
            );
        }
    }

    /// Executes `op` under per-origin permit control with scope revalidation,
    /// dynamic throttling backoff, cancelable sleep, and bounded transient retries.
    ///
    /// Permit waits, attempts and backoff share one deadline. Blocking attempts retain
    /// their permit until return, and results arriving at or after expiry are rejected.
    /// Returns `(value, total_attempts)` where `total_attempts` is in `1..=max_retries + 1`.
    pub fn execute_with_retry<T, F>(
        &self,
        scope: &AccessScope,
        cancel: &CancelToken,
        mut op: F,
    ) -> Result<(T, u32), ZarrzuelaError>
    where
        F: FnMut(u32) -> Result<T, ZarrzuelaError>,
    {
        let deadline = self.read_deadline();
        let mut retries_done = 0_u32;

        loop {
            let attempt = retries_done + 1;
            let mut permit = self.acquire_until(scope, cancel, deadline)?;
            cancel.check()?;
            self.remaining(deadline)?;
            match op(attempt) {
                Ok(val) => {
                    self.remaining(deadline)?;
                    permit.mark_success();
                    drop(permit);
                    return Ok((val, attempt));
                }
                Err(err) => {
                    let throttled = is_throttle_or_503(&err);
                    if throttled {
                        permit.mark_throttled();
                    }
                    // Release permit before checking retry or sleeping.
                    drop(permit);

                    if err.code() == ErrorCode::Cancelled {
                        return Err(err);
                    }
                    if !is_retryable_error(&err) || retries_done >= self.inner.config.max_retries {
                        return Err(err);
                    }
                    let now = self.inner.clock.now();
                    if now >= deadline {
                        return Err(err);
                    }
                    let remaining = deadline.saturating_sub(now);
                    let raw_backoff = compute_backoff(
                        self.inner.config.initial_backoff,
                        self.inner.config.max_backoff,
                        retries_done,
                    );
                    let sleep_for = raw_backoff.min(remaining);
                    if self.inner.clock.sleep_cancelable(sleep_for, cancel) {
                        return Err(ZarrzuelaError::cancelled(
                            "operation cancelled during retry backoff",
                        ));
                    }
                    // Check deadline again after waking.
                    if self.inner.clock.now() >= deadline {
                        return Err(err);
                    }
                    retries_done += 1;
                }
            }
        }
    }

    fn release_permit(&self, origin: &str, outcome: PermitOutcome) {
        let mut origins = self
            .inner
            .origins
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(st) = origins.get_mut(origin) {
            debug_assert!(st.active > 0);
            st.active = st.active.saturating_sub(1);
            match outcome {
                PermitOutcome::Throttled => {
                    st.limit = (st.limit / 2).max(MIN_SLOTS_PER_ORIGIN);
                    st.consecutive_ok = 0;
                }
                PermitOutcome::Success => {
                    if st.limit < self.inner.config.initial_slots {
                        st.consecutive_ok = st.consecutive_ok.saturating_add(1);
                        if st.consecutive_ok >= self.inner.config.recovery_threshold {
                            st.limit += 1;
                            st.consecutive_ok = 0;
                        }
                    }
                }
                PermitOutcome::Neutral => {}
            }
        }
        self.inner.cvar.notify_all();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PermitOutcome {
    Neutral,
    Success,
    Throttled,
}

/// RAII concurrency permit held across a single outbound request attempt until return.
#[derive(Debug)]
pub struct OriginPermit<'a> {
    scheduler: &'a OriginScheduler,
    origin: String,
    outcome: PermitOutcome,
}

impl OriginPermit<'_> {
    /// Marks the attempt successful so the scheduler may gradually recover concurrency.
    pub fn mark_success(&mut self) {
        self.outcome = PermitOutcome::Success;
    }

    /// Marks the attempt throttled so the scheduler reduces concurrency for this origin.
    pub fn mark_throttled(&mut self) {
        self.outcome = PermitOutcome::Throttled;
    }
}

impl Drop for OriginPermit<'_> {
    fn drop(&mut self) {
        self.scheduler.release_permit(&self.origin, self.outcome);
    }
}

/// Detects HTTP 429 or HTTP 503 throttling errors returned by object stores.
#[must_use]
pub fn is_throttle_or_503(err: &ZarrzuelaError) -> bool {
    is_throttle_error(err)
        || (err.code() == ErrorCode::Transport && err.message().contains("HTTP 503"))
}

fn compute_backoff(initial: Duration, max: Duration, retry_index: u32) -> Duration {
    let shift = retry_index.min(16);
    let factor = 1_u32 << shift;
    initial.saturating_mul(factor).min(max)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::identity::{BillingContext, PrincipalScope, StoreBackend};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;

    #[derive(Debug)]
    struct TestSchedulerClock {
        nanos: Mutex<u64>,
        sleeps: Mutex<Vec<Duration>>,
        cancel_on_sleep: bool,
    }

    impl TestSchedulerClock {
        fn new(cancel_on_sleep: bool) -> Self {
            Self {
                nanos: Mutex::new(0),
                sleeps: Mutex::new(Vec::new()),
                cancel_on_sleep,
            }
        }

        fn advance(&self, delta: Duration) {
            let mut g = self.nanos.lock().unwrap();
            *g = g.saturating_add(delta.as_nanos() as u64);
        }

        fn sleeps(&self) -> Vec<Duration> {
            self.sleeps.lock().unwrap().clone()
        }
    }

    impl SchedulerClock for TestSchedulerClock {
        fn now(&self) -> Duration {
            Duration::from_nanos(*self.nanos.lock().unwrap())
        }

        fn sleep_cancelable(&self, duration: Duration, cancel: &CancelToken) -> bool {
            self.sleeps.lock().unwrap().push(duration);
            if self.cancel_on_sleep {
                cancel.cancel();
                return true;
            }
            self.advance(duration);
            cancel.is_cancelled()
        }
    }

    fn gcs_scope() -> AccessScope {
        AccessScope::public(
            StoreBackend::Gcs,
            "https://storage.googleapis.com",
            BillingContext::None,
        )
        .unwrap()
    }

    #[test]
    fn initial_slots_is_eight_and_throttling_backs_off_then_recovers() {
        let clock = Arc::new(TestSchedulerClock::new(false));
        let cfg = SchedulerConfig {
            recovery_threshold: 2,
            ..SchedulerConfig::default()
        };
        let sched = OriginScheduler::with_clock(cfg, None, clock);
        let scope = gcs_scope();
        let cancel = CancelToken::new();

        assert_eq!(sched.current_limit(scope.origin()), 8);
        assert_eq!(sched.available_slots(scope.origin()), 8);

        // Hold 8 permits simultaneously; active count stays accurate until drop.
        let permits: Vec<_> = (0..8)
            .map(|_| sched.acquire(&scope, &cancel).unwrap())
            .collect();
        assert_eq!(sched.active_count(scope.origin()), 8);
        // Floor of 1 for cost estimation even when saturated.
        assert_eq!(sched.available_slots(scope.origin()), 1);
        drop(permits);
        assert_eq!(sched.active_count(scope.origin()), 0);

        // HTTP 429 halves limit: 8 -> 4 -> 2 -> 1.
        for expected in [4, 2, 1, 1] {
            let mut p = sched.acquire(&scope, &cancel).unwrap();
            p.mark_throttled();
            drop(p);
            assert_eq!(sched.current_limit(scope.origin()), expected);
        }

        // Two consecutive successes recover +1 slot (1 -> 2).
        for _ in 0..2 {
            let mut p = sched.acquire(&scope, &cancel).unwrap();
            p.mark_success();
        }
        assert_eq!(sched.current_limit(scope.origin()), 2);
    }

    #[test]
    fn retry_cap_is_three_and_cancel_interrupts_backoff_immediately() {
        let clock = Arc::new(TestSchedulerClock::new(false));
        let sched = OriginScheduler::with_clock(
            SchedulerConfig::default(),
            None,
            Arc::clone(&clock) as Arc<dyn SchedulerClock>,
        );
        let scope = gcs_scope();
        let cancel = CancelToken::new();

        let attempts = AtomicUsize::new(0);
        let err = sched
            .execute_with_retry(&scope, &cancel, |_| {
                attempts.fetch_add(1, Ordering::SeqCst);
                Err::<(), _>(ZarrzuelaError::transport("HTTP 429 rate limited"))
            })
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::Transport);
        assert_eq!(attempts.load(Ordering::SeqCst), 4); // 1 initial + 3 retries.
        assert_eq!(clock.sleeps().len(), 3);
        assert_eq!(sched.current_limit(scope.origin()), 1);

        // Non-retryable error fails on attempt 1 with zero retries.
        let non_retry_attempts = AtomicUsize::new(0);
        let err2 = sched
            .execute_with_retry(&scope, &cancel, |_| {
                non_retry_attempts.fetch_add(1, Ordering::SeqCst);
                Err::<(), _>(ZarrzuelaError::access_denied("HTTP 403 denied"))
            })
            .unwrap_err();
        assert_eq!(err2.code(), ErrorCode::AccessDenied);
        assert_eq!(non_retry_attempts.load(Ordering::SeqCst), 1);

        // Cancel during backoff stops immediately without running attempt 2.
        let cancel_clock = Arc::new(TestSchedulerClock::new(true));
        let cancel_sched =
            OriginScheduler::with_clock(SchedulerConfig::default(), None, cancel_clock);
        let cancel2 = CancelToken::new();
        let c_attempts = AtomicUsize::new(0);
        let err3 = cancel_sched
            .execute_with_retry(&scope, &cancel2, |_| {
                c_attempts.fetch_add(1, Ordering::SeqCst);
                Err::<(), _>(ZarrzuelaError::transport("HTTP 503 unavailable"))
            })
            .unwrap_err();
        assert_eq!(err3.code(), ErrorCode::Cancelled);
        assert_eq!(c_attempts.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn logical_deadline_stops_retries_at_120_seconds() {
        let clock = Arc::new(TestSchedulerClock::new(false));
        let sched = OriginScheduler::with_clock(
            SchedulerConfig::default(),
            None,
            Arc::clone(&clock) as Arc<dyn SchedulerClock>,
        );
        let scope = gcs_scope();
        let cancel = CancelToken::new();

        let attempts = AtomicUsize::new(0);
        let err = sched
            .execute_with_retry(&scope, &cancel, |_| {
                let n = attempts.fetch_add(1, Ordering::SeqCst);
                if n == 1 {
                    clock.advance(Duration::from_secs(125));
                }
                Err::<(), _>(ZarrzuelaError::transport("transient failure"))
            })
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::Transport);
        assert_eq!(attempts.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn expired_deadline_prevents_initial_dispatch_even_with_free_slots() {
        let cfg = SchedulerConfig {
            logical_deadline: Duration::ZERO,
            ..SchedulerConfig::default()
        };
        let sched = OriginScheduler::with_clock(cfg, None, Arc::new(TestSchedulerClock::new(false)));
        let scope = gcs_scope();
        let err = sched
            .execute_with_retry::<(), _>(&scope, &CancelToken::new(), |_| panic!("dispatched"))
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::Transport);
        assert_eq!(sched.active_count(scope.origin()), 0);
    }

    #[test]
    fn backoff_reaching_deadline_never_dispatches_another_attempt() {
        for remaining in [Duration::from_millis(1), DEFAULT_INITIAL_BACKOFF] {
            let clock = Arc::new(TestSchedulerClock::new(false));
            let sched = OriginScheduler::with_clock(SchedulerConfig::default(), None, clock.clone());
            let err = sched
                .execute_with_retry(&gcs_scope(), &CancelToken::new(), |attempt| {
                    assert_eq!(attempt, 1);
                    clock.advance(LOGICAL_READ_DEADLINE - remaining);
                    Err::<(), _>(ZarrzuelaError::transport("HTTP 503 unavailable"))
                })
                .unwrap_err();
            assert_eq!(err.code(), ErrorCode::Transport);
            assert_eq!(clock.sleeps(), [remaining]);
        }
    }

    #[test]
    fn retry_permit_wait_uses_only_time_left_after_backoff() {
        let clock = Arc::new(TestSchedulerClock::new(false));
        let cfg = SchedulerConfig {
            initial_slots: 2,
            ..SchedulerConfig::default()
        };
        let sched = OriginScheduler::with_clock(cfg, None, clock.clone());
        let scope = gcs_scope();
        let cancel = CancelToken::new();
        let held = sched.acquire(&scope, &cancel).unwrap();
        let remaining = Duration::from_millis(3);
        let err = sched
            .execute_with_retry(&scope, &cancel, |attempt| {
                assert_eq!(attempt, 1);
                clock.advance(LOGICAL_READ_DEADLINE - DEFAULT_INITIAL_BACKOFF - remaining);
                // Throttling leaves the other request holding the only available slot.
                Err::<(), _>(ZarrzuelaError::transport("HTTP 429 rate limited"))
            })
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::Transport);
        assert_eq!(clock.sleeps(), [DEFAULT_INITIAL_BACKOFF, remaining]);
        assert_eq!(clock.now(), LOGICAL_READ_DEADLINE);
        assert_eq!(sched.active_count(scope.origin()), 1);
        drop(held);
        assert_eq!(sched.active_count(scope.origin()), 0);
    }

    #[test]
    fn late_result_keeps_permit_until_return_and_fails_the_read() {
        let clock = Arc::new(TestSchedulerClock::new(false));
        let sched = OriginScheduler::with_clock(SchedulerConfig::default(), None, clock.clone());
        let scope = gcs_scope();
        let err = sched
            .execute_with_retry(&scope, &CancelToken::new(), |_| {
                clock.advance(LOGICAL_READ_DEADLINE);
                assert_eq!(sched.active_count(scope.origin()), 1);
                Ok(42)
            })
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::Transport);
        assert_eq!(sched.active_count(scope.origin()), 0);
    }

    #[test]
    fn revoked_scope_cancels_admission_and_permit_held_until_return() {
        let registry = ScopeRegistry::new();
        let scope = registry
            .issue_scope(
                StoreBackend::Gcs,
                "https://storage.googleapis.com",
                PrincipalScope::VerifiedPrivate {
                    provider: "google-adc".into(),
                    principal_id: "alice".into(),
                },
                BillingContext::None,
            )
            .unwrap();
        let sched = OriginScheduler::new(Some(registry.clone()));
        let cancel = CancelToken::new();

        // Permit remains active while the closure runs, even if another thread inspects it.
        let sched_bg = sched.clone();
        let origin = scope.origin().to_owned();
        let seen_active = Arc::new(AtomicUsize::new(0));
        let seen_bg = Arc::clone(&seen_active);
        let (val, attempts) = sched
            .execute_with_retry(&scope, &cancel, |_| {
                let s = Arc::clone(&seen_bg);
                let sc = sched_bg.clone();
                let o = origin.clone();
                let t = thread::spawn(move || {
                    s.store(sc.active_count(&o), Ordering::SeqCst);
                });
                t.join().unwrap();
                Ok::<_, ZarrzuelaError>(42)
            })
            .unwrap();
        assert_eq!(val, 42);
        assert_eq!(attempts, 1);
        assert_eq!(seen_active.load(Ordering::SeqCst), 1);
        assert_eq!(sched.active_count(scope.origin()), 0);

        // Revoking scope denies new admissions before calling op.
        let _ = registry.revoke_scope(&scope);
        let ran = AtomicUsize::new(0);
        let err = sched
            .execute_with_retry(&scope, &CancelToken::new(), |_| {
                ran.fetch_add(1, Ordering::SeqCst);
                Ok::<_, ZarrzuelaError>(())
            })
            .unwrap_err();
        assert_eq!(err.code(), ErrorCode::AccessDenied);
        assert_eq!(ran.load(Ordering::SeqCst), 0);
    }
}
