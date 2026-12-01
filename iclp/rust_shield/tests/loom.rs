#![cfg(loom)]
mod common;
#[path = "common/model.rs"]
mod model;
use aegis_shield as api;
use common::*;
use loom::thread;
use model::explore;
use std::sync::{
    Arc,
    atomic::{AtomicU8, Ordering::Relaxed},
};

#[test]
fn t04_cross_expiry() {
    let outcomes = Arc::new(AtomicU8::new(0));
    let seen = outcomes.clone();
    explore("T04", move || {
        let (_arbiter, client) = setup();
        let permit = race_setup(&client);
        let caller = client.clone();
        let cross = thread::spawn(move || caller.try_cross(permit, 1));
        let advanced = client.advance_to(2);
        let crossed = cross.join().unwrap();
        race_result(&client, crossed, advanced, permit);
        seen.fetch_or(if crossed { 1 } else { 2 }, Relaxed);
    });
    assert_eq!(outcomes.load(Relaxed), 3);
    println!("T04 observed cross-first and expiry-first");
}

#[test]
fn t12_linearization() {
    for case in history::CASE_ACTIONS {
        explore(&format!("T12 {case}"), move || {
            history::check(&history::run(case));
        });
    }
    explore("T12 pending response", || {
        history::check(&history::pending_response());
    });
}

#[test]
fn t07_corrected_replay() {
    explore("T07", corrected_replay);
    println!(
        "T07 B=WAITING before exit and before delivery; B=RESERVED gen=2 after delivery; PhysicalExclusion holds"
    );
}
