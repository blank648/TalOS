#![cfg(not(loom))]
mod common;
use aegis_shield as api;
use api::*;
use common::*;
use std::{sync::Barrier, thread};

#[test]
fn t01_init() {
    let (_arbiter, client) = setup();
    let expected = Snapshot {
        now: 0,
        agents: [(A, Agent::default()), (B, Agent::default())].into(),
        zones: [(Z1, Zone::default()), (Z2, Zone::default())].into(),
    };
    assert_eq!(client.snapshot(), expected);
    let mut copy = client.snapshot();
    copy.now = 8;
    copy.agents.get_mut(&A).unwrap().stage = Stage::Inside;
    copy.zones.clear();
    assert_eq!(client.snapshot(), expected);
    for (agents, zones, limit) in [
        (&[A][..], &[][..], 2),
        (&[][..], &[Z1][..], 2),
        (&[A][..], &[Z1][..], 0),
        (&[A, A][..], &[Z1][..], 2),
        (&[A][..], &[Z1, Z1][..], 2),
    ] {
        assert!(Arbiter::with_limit(agents, zones, limit).is_err());
    }
    assert!(Arbiter::new(&[0], &[0]).is_ok());
}

#[test]
fn t02_request_grant() {
    let (_arbiter, client) = setup();
    let mut world = World::default();
    assert_eq!(client.request(A, Z1), Request::Queued);
    unchanged(&client, Request::AlreadyQueued, || client.request(A, Z1));
    unchanged(&client, Request::Busy, || client.request(A, Z2));
    let first = lease(A, Z1, 1);
    assert_eq!(client.try_grant(A, 5), Some(first));
    unchanged(&client, None, || client.try_grant(A, 9));
    assert_eq!(client.request(B, Z1), Request::Queued);
    unchanged(&client, None, || client.try_grant(B, 5));
    assert_eq!(client.snapshot().agents[&B].stage, Stage::Waiting);
    world.enter(&client, first, 0);
    world.agree(&client.snapshot());
    let ack = world.leave(&client, first);
    assert!(client.deliver(ack));
    world.agree(&client.snapshot());
    assert_eq!(client.try_grant(B, 5), Some(lease(B, Z1, 2)));
}

#[test]
fn t03_deadlines() {
    for tick in [1, 2, 9] {
        let (_arbiter, client) = setup();
        let first = grant(&client, A, Z1, 2);
        assert_eq!(client.advance_to(tick), Time::Advanced);
        if tick == 1 {
            assert!(client.try_cross(first, tick));
            unchanged(&client, false, || client.try_cross(first, tick));
        } else {
            assert_eq!(
                client.snapshot().zones[&Z1],
                Zone {
                    generation: 1,
                    ..Zone::default()
                }
            );
            assert_eq!(client.snapshot().agents[&A], Agent::default());
            unchanged(&client, false, || client.try_cross(first, tick));
            if tick == 9 {
                assert_eq!(grant(&client, A, Z2, 2), lease(A, Z2, 1));
                assert_eq!(client.advance_to(11), Time::Advanced);
            }
            assert_eq!(grant(&client, A, Z1, 2), lease(A, Z1, 2));
            let now = client.snapshot().now;
            unchanged(&client, false, || client.try_cross(first, now));
        }
    }
}

#[test]
fn t04_cross_expiry() {
    for first_cross in [false, true] {
        let (_arbiter, client) = setup();
        let permit = race_setup(&client);
        let (crossed, advanced) = if first_cross {
            (client.try_cross(permit, 1), client.advance_to(2))
        } else {
            let advanced = client.advance_to(2);
            (client.try_cross(permit, 1), advanced)
        };
        assert_eq!(crossed, first_cross);
        race_result(&client, crossed, advanced, permit);
    }
    let mut crosses = 0;
    for _ in 0..32 {
        let (_arbiter, client) = setup();
        let permit = race_setup(&client);
        let start = Barrier::new(2);
        let (crossed, advanced) = thread::scope(|scope| {
            let cross = scope.spawn(|| {
                start.wait();
                client.try_cross(permit, 1)
            });
            start.wait();
            let advanced = client.advance_to(2);
            (cross.join().unwrap(), advanced)
        });
        race_result(&client, crossed, advanced, permit);
        crosses += usize::from(crossed);
    }
    println!(
        "T04 forced_orders=2 free_cross_first={crosses} free_expiry_first={}",
        32 - crosses
    );
}

#[test]
fn t05_ack_copies() {
    for reverse in [false, true] {
        let (_arbiter, client) = setup();
        let mut world = World::default();
        let permit = grant(&client, A, Z1, 1);
        world.enter(&client, permit, 0);
        world.agree(&client.snapshot());
        unchanged(&client, false, || client.deliver(permit));
        let first = world.leave(&client, permit);
        world.agree(&client.snapshot());
        assert_eq!(client.advance_to(1), Time::Advanced);
        assert_eq!(
            client.snapshot().zones[&Z1],
            Zone {
                phase: Phase::Occupied,
                holder: Some(A),
                generation: 1,
                deadline: Some(1),
                expired: true
            }
        );
        unchanged(&client, Some(first), || client.observe_exit(permit));
        let mut copies = [(1, first), (2, first)];
        if reverse {
            copies.reverse();
        }
        assert!(client.deliver(copies[0].1));
        unchanged(&client, false, || client.deliver(copies[1].1));
        unchanged(&client, None, || client.observe_exit(permit));
    }
}

#[test]
fn t07_corrected_replay() {
    corrected_replay();
    println!(
        "T07 B=WAITING before exit and before delivery; B=RESERVED gen=2 after delivery; PhysicalExclusion holds"
    );
}

#[test]
fn t08_dispatch_progress() {
    for shared in [true, false] {
        let (_arbiter, client) = setup();
        let mut world = World::default();
        let b_zone = if shared { Z1 } else { Z2 };
        assert_eq!(client.request(A, Z1), Request::Queued);
        assert_eq!(client.request(B, b_zone), Request::Queued);
        let first = lease(A, Z1, 1);
        let second = lease(B, b_zone, if shared { 2 } else { 1 });
        assert_eq!(
            client.serve_round(2),
            if shared {
                vec![first]
            } else {
                vec![first, second]
            }
        );
        world.enter(&client, first, 0);
        world.agree(&client.snapshot());
        if shared {
            assert!(client.serve_round(2).is_empty());
            let ack = world.leave(&client, first);
            world.agree(&client.snapshot());
            assert!(client.serve_round(2).is_empty());
            assert!(client.deliver(ack));
            unchanged(&client, false, || client.deliver(ack));
            assert_eq!(client.serve_round(2), [second]);
        }
        world.enter(&client, second, 0);
        world.agree(&client.snapshot());
        if !shared {
            assert_eq!(world.occupants(Z1), [A]);
            assert_eq!(world.occupants(Z2), [B]);
            assert_eq!(client.advance_to(2), Time::Advanced);
        }
        let ack = world.leave(&client, second);
        world.agree(&client.snapshot());
        assert!(client.deliver(ack));
        unchanged(&client, false, || client.deliver(ack));
        let state = client.snapshot();
        assert_eq!(state.zones[&b_zone].phase, Phase::Free);
        assert_eq!(
            state.zones[&Z1].phase,
            if shared { Phase::Free } else { Phase::Occupied }
        );
        assert_eq!(state.agents[&B].stage, Stage::Finished);
        assert_eq!(
            state.agents[&A].stage,
            if shared {
                Stage::Finished
            } else {
                Stage::Inside
            }
        );
        assert!(client.serve_round(2).is_empty());
    }
    let (_arbiter, client) = setup();
    assert!(client.serve_round(2).is_empty());
    assert_eq!(client.request(A, Z1), Request::Queued);
    assert_eq!(client.request(B, Z1), Request::Queued);
    assert_eq!(client.serve_round(2), [lease(B, Z1, 1)]);
}

#[test]
fn t09_reuse_stale_ack() {
    for next in [Z1, Z2] {
        let (_arbiter, client) = setup();
        let mut world = World::default();
        let first = grant(&client, A, Z1, 2);
        world.enter(&client, first, 0);
        world.agree(&client.snapshot());
        let ack1 = world.leave(&client, first);
        world.agree(&client.snapshot());
        let ack2 = client.observe_exit(first).unwrap();
        assert_eq!(ack2, ack1);
        unchanged(&client, false, || client.rearm(first));
        assert!(client.deliver(ack1));
        world.return_before_line(&client, first);
        world.agree(&client.snapshot());
        let second = grant(&client, A, next, 2);
        assert_eq!(second.generation, if next == Z1 { 2 } else { 1 });
        assert!(client.try_cross(second, 0));
        unchanged(&client, false, || client.observe_entry(first));
        world.apply_permit(&client, second);
        world.agree(&client.snapshot());
        unchanged(&client, false, || client.deliver(ack2));
        unchanged(&client, None, || client.observe_exit(first));
        unchanged(&client, false, || client.rearm(first));
        let current = world.leave(&client, second);
        world.agree(&client.snapshot());
        unchanged(&client, false, || client.deliver(ack2));
        unchanged(&client, None, || client.observe_exit(first));
        assert!(client.deliver(current));
        unchanged(&client, false, || client.rearm(first));
        world.return_before_line(&client, second);
        world.agree(&client.snapshot());
    }
    let (_arbiter, client) = setup();
    let mut world = World::default();
    let first = grant(&client, A, Z1, 2);
    world.enter(&client, first, 0);
    let current = world.leave(&client, first);
    assert!(client.deliver(current));
    let other = grant(&client, B, Z1, 2);
    world.return_before_line(&client, first);
    world.agree(&client.snapshot());
    assert_eq!(client.snapshot().zones[&Z1].holder, Some(other.agent));
}

#[test]
fn t10_arithmetic() {
    let (_arbiter, client) = setup();
    assert_eq!(client.request(A, Z1), Request::Queued);
    unchanged(&client, None, || client.try_grant(A, 0));
    assert_eq!(client.advance_to(Tick::MAX - 1), Time::Advanced);
    unchanged(&client, Time::Unchanged, || {
        client.advance_to(Tick::MAX - 1)
    });
    unchanged(&client, Time::Backwards, || {
        client.advance_to(Tick::MAX - 2)
    });
    unchanged(&client, None, || client.try_grant(A, 2));
    assert_eq!(client.try_grant(A, 1), Some(lease(A, Z1, 1)));
    assert_eq!(grant(&client, B, Z2, 1), lease(B, Z2, 1));
    assert_eq!(client.snapshot().zones[&Z1].deadline, Some(Tick::MAX));
    assert_eq!(client.advance_to(Tick::MAX), Time::Advanced);
    let state = client.snapshot();
    assert_eq!(state.now, Tick::MAX);
    for zone in [Z1, Z2] {
        assert_eq!(
            state.zones[&zone],
            Zone {
                generation: 1,
                ..Zone::default()
            }
        );
    }
    assert_eq!(client.request(A, Z1), Request::Queued);
    unchanged(&client, None, || client.try_grant(A, 1));

    let limited = Arbiter::with_limit(&[A, B], &[Z1, Z2], 1).unwrap();
    let client = limited.client();
    let mut world = World::default();
    let permit = grant(&client, A, Z1, 2);
    world.enter(&client, permit, 0);
    let ack = world.leave(&client, permit);
    assert!(client.deliver(ack));
    assert_eq!(client.request(B, Z1), Request::Queued);
    unchanged(&client, None, || client.try_grant(B, 1));
    assert_eq!(client.snapshot().zones[&Z1].generation, 1);
}

#[test]
fn t11_observation_errors() {
    let (_arbiter, client) = setup();
    let mut world = World::default();
    unchanged(&client, Request::InvalidId, || client.request(9, Z1));
    unchanged(&client, Request::InvalidId, || client.request(A, 9));
    unchanged(&client, None, || client.try_grant(9, 1));
    unchanged(&client, None, || client.try_grant(A, 1));
    let permit = grant(&client, A, Z1, 1);
    let busy = || {
        unchanged(&client, Request::Busy, || client.request(A, Z1));
        unchanged(&client, Request::Busy, || client.request(A, Z2));
        unchanged(&client, Request::InvalidId, || client.request(A, 9));
    };
    let reject_wrong = || {
        for wrong in [
            lease(9, Z1, 1),
            lease(A, 9, 1),
            lease(B, Z1, 1),
            lease(A, Z2, 1),
            lease(A, Z1, 0),
            lease(A, Z1, 2),
        ] {
            unchanged(&client, false, || client.try_cross(wrong, 0));
            unchanged(&client, false, || client.observe_entry(wrong));
            unchanged(&client, None, || client.observe_exit(wrong));
            unchanged(&client, false, || client.deliver(wrong));
            unchanged(&client, false, || client.rearm(wrong));
        }
    };
    busy();
    reject_wrong();
    let token = client.snapshot().agents[&A].token.unwrap();
    assert_eq!(token, permit);
    assert!(world.occupants(Z1).is_empty());
    unchanged(&client, false, || client.observe_entry(token));
    assert!(client.try_cross(permit, 0));
    busy();
    reject_wrong();
    unchanged(&client, None, || client.observe_exit(permit));
    assert_eq!(client.advance_to(1), Time::Advanced);
    let state = client.snapshot();
    assert_eq!(
        state.zones[&Z1],
        Zone {
            phase: Phase::Occupied,
            holder: Some(A),
            generation: 1,
            deadline: Some(1),
            expired: true
        }
    );
    assert_eq!(state.agents[&A].position(), Position::BeforeLine);
    assert!(world.occupants(Z1).is_empty());
    world.apply_permit(&client, permit);
    world.agree(&client.snapshot());
    busy();
    unchanged(&client, false, || client.observe_entry(permit));
    let ack = world.leave(&client, permit);
    busy();
    reject_wrong();
    assert!(client.deliver(ack));
    busy();
    reject_wrong();
    world.return_before_line(&client, permit);
    world.agree(&client.snapshot());
    unchanged(&client, false, || client.rearm(permit));
}

#[test]
fn t12_linearization() {
    let response = history::pending_response();
    let order = history::check(&response);
    println!("T12 pending response witness={order:?} history={response:?}");
    for _ in 0..8 {
        for action in history::CASE_ACTIONS {
            let observed = history::run(action);
            let order = history::check(&observed);
            println!("T12 {action} witness={order:?} history={observed:?}");
        }
    }
    println!("T12 histories=33");
}
