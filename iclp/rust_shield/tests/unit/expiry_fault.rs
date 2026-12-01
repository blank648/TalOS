#[path = "../common/mod.rs"]
mod common;
#[cfg(loom)]
#[path = "../common/model.rs"]
mod model;
use crate as api;
use api::{Id, Phase, Request, Time, Zone};
use common::{A, B, World, Z1, lease, setup};

#[test]
fn t06_faulty_replay() {
    let verify = || assert_eq!(faulty_replay(), (Z1, vec![A, B]));
    #[cfg(not(loom))]
    verify();
    #[cfg(loom)]
    model::explore("T06", verify);

    println!("T06 state=6 zone=Z1 phase=FREE physical=A gen=1");
    println!("T06 state=8 zone=Z1 phase=OCCUPIED holder=B gen=2 physical=A,B");
    println!(
        "T06 protocol FAIL (expected control): PhysicalExclusion zone=Z1 occupants=A,B count=2"
    );
}

fn faulty_replay() -> (Id, Vec<Id>) {
    let (_arbiter, client) = setup();
    client.call(|state| state.faulty = true);
    let mut world = World::default();
    assert_eq!(world.exclusive(), Ok(()));
    assert_eq!(client.request(A, Z1), Request::Queued);
    assert_eq!(world.exclusive(), Ok(()));
    let first = lease(A, Z1, 1);
    assert_eq!(client.try_grant(A, 2), Some(first));
    assert_eq!(world.exclusive(), Ok(()));
    world.enter(&client, first, 0);
    assert_eq!(world.exclusive(), Ok(()));
    assert_eq!(client.request(B, Z1), Request::Queued);
    assert_eq!(world.exclusive(), Ok(()));
    assert_eq!(client.advance_to(2), Time::Advanced);
    assert_eq!(world.exclusive(), Ok(()));
    let state6 = client.snapshot();
    assert_eq!(
        state6.zones[&Z1],
        Zone {
            generation: 1,
            ..Zone::default()
        }
    );
    assert_eq!(state6.agents[&A].token, Some(first));
    assert_eq!(state6.agents[&A].traversal, Some(first));
    assert_eq!(world.occupants(Z1), [A]);
    let second = lease(B, Z1, 2);
    assert_eq!(client.try_grant(B, 2), Some(second));
    assert_eq!(client.snapshot().zones[&Z1].phase, Phase::Reserved);
    assert_eq!(world.exclusive(), Ok(()));
    world.enter(&client, second, 2);
    let slot = &client.snapshot().zones[&Z1];
    assert_eq!(
        (slot.phase, slot.holder, slot.generation),
        (Phase::Occupied, Some(B), 2)
    );
    world
        .exclusive()
        .expect_err("physical oracle missed the second entry")
}
