use loom::model::Builder;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering::Relaxed},
};

pub fn explore(name: &str, scenario: impl Fn() + Send + Sync + 'static) {
    let executions = Arc::new(AtomicUsize::new(0));
    let counter = executions.clone();
    let mut builder = Builder::new();
    builder.max_threads = 4;
    builder.preemption_bound = Some(2);
    builder.max_branches = 10_000;
    builder.max_permutations = None;
    builder.max_duration = None;
    builder.checkpoint_file = None;
    builder.check(move || {
        scenario();
        counter.fetch_add(1, Relaxed);
    });
    println!(
        "{name} executions={} max_threads=4 preemption_bound=2 max_branches=10000 permutation_cap=none time_cap=none",
        executions.load(Relaxed)
    );
}
