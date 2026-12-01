#![allow(dead_code)]
use super::api::*;

pub const A: Id = 1;
pub const B: Id = 2;
pub const Z1: Id = 1;
pub const Z2: Id = 2;

pub fn setup() -> (Arbiter, Client) {
    let arbiter = Arbiter::with_limit(&[A, B], &[Z1, Z2], 2).unwrap();
    let client = arbiter.client();
    (arbiter, client)
}

pub fn lease(agent: Id, zone: Id, generation: Generation) -> Lease {
    Lease {
        agent,
        zone,
        generation,
    }
}

pub fn grant(client: &Client, agent: Id, zone: Id, ttl: Tick) -> Lease {
    assert_eq!(client.request(agent, zone), Request::Queued);
    let granted = client.try_grant(agent, ttl).unwrap();
    assert_eq!((granted.agent, granted.zone), (agent, zone));
    granted
}

pub fn unchanged<T: PartialEq + std::fmt::Debug>(
    client: &Client,
    expected: T,
    f: impl FnOnce() -> T,
) {
    let before = client.snapshot();
    assert_eq!(f(), expected);
    assert_eq!(client.snapshot(), before);
}

#[derive(Default)]
pub struct World {
    // These tracks are populated only by simulated chassis motion.
    inside: std::collections::BTreeMap<Id, Lease>,
    exited: std::collections::BTreeMap<Id, Lease>,
}

impl World {
    pub fn enter(&mut self, client: &Client, permit: Lease, tick: Tick) {
        assert!(client.try_cross(permit, tick));
        self.apply_permit(client, permit);
    }

    pub fn apply_permit(&mut self, client: &Client, permit: Lease) {
        assert!(!self.exited.contains_key(&permit.agent));
        assert_eq!(self.inside.insert(permit.agent, permit), None);
        assert!(client.observe_entry(permit));
    }

    pub fn leave(&mut self, client: &Client, permit: Lease) -> ExitAck {
        assert_eq!(self.inside.remove(&permit.agent), Some(permit));
        assert_eq!(self.exited.insert(permit.agent, permit), None);
        assert_eq!(client.observe_exit(permit), Some(permit));
        permit
    }

    pub fn return_before_line(&mut self, client: &Client, permit: Lease) {
        assert_eq!(self.exited.remove(&permit.agent), Some(permit));
        assert!(client.rearm(permit));
    }

    pub fn occupants(&self, zone: Id) -> Vec<Id> {
        self.inside
            .values()
            .filter(|track| track.zone == zone)
            .map(|track| track.agent)
            .collect()
    }

    pub fn exclusive(&self) -> Result<(), (Id, Vec<Id>)> {
        for zone in [Z1, Z2] {
            let present = self.occupants(zone);
            if present.len() > 1 {
                return Err((zone, present));
            }
        }
        Ok(())
    }

    pub fn agree(&self, snapshot: &Snapshot) {
        assert_eq!(self.exclusive(), Ok(()));
        for (&id, agent) in &snapshot.agents {
            if let Some(&track) = self.inside.get(&id) {
                let zone = &snapshot.zones[&track.zone];
                assert_eq!(agent.position(), Position::InZone);
                assert_eq!(agent.traversal, Some(track));
                assert_eq!(agent.token, Some(track));
                assert_eq!(
                    (zone.phase, zone.holder, zone.generation),
                    (Phase::Occupied, Some(id), track.generation)
                );
            } else if self.exited.contains_key(&id) {
                assert_eq!(agent.position(), Position::Exited);
            } else {
                assert_eq!(agent.position(), Position::BeforeLine);
            }
        }
    }
}

pub fn table(snapshot: &Snapshot) {
    for (&id, zone) in &snapshot.zones {
        assert!(zone.generation <= 2);
        if zone.phase == Phase::Free {
            assert_eq!(
                *zone,
                Zone {
                    generation: zone.generation,
                    ..Zone::default()
                }
            );
            continue;
        }
        let holder = zone.holder.unwrap();
        let grant = lease(holder, id, zone.generation);
        let agent = &snapshot.agents[&holder];
        assert!(zone.generation > 0);
        assert_eq!(zone.expired, zone.deadline.unwrap() <= snapshot.now);
        assert_eq!(agent.requested, Some(id));
        match agent.stage {
            Stage::Reserved => {
                assert_eq!(zone.phase, Phase::Reserved);
                assert!(!zone.expired);
                assert_eq!(agent.traversal, None);
            }
            Stage::Authorized | Stage::Inside | Stage::AwaitAck => {
                assert_eq!(zone.phase, Phase::Occupied);
                assert_eq!(agent.traversal, Some(grant));
            }
            _ => panic!("zone holder has an invalid stage"),
        }
        assert_eq!(
            agent.token,
            (agent.stage != Stage::AwaitAck).then_some(grant)
        );
    }
    for (&id, agent) in &snapshot.agents {
        match agent.stage {
            Stage::Ready => assert_eq!(*agent, Agent::default()),
            Stage::Waiting => {
                assert!(snapshot.zones.contains_key(&agent.requested.unwrap()));
                assert_eq!((agent.token, agent.traversal), (None, None));
            }
            Stage::Finished => {
                let last = agent.traversal.unwrap();
                assert_eq!(
                    (last.agent, Some(last.zone), agent.token),
                    (id, agent.requested, None)
                );
                assert!((1..=snapshot.zones[&last.zone].generation).contains(&last.generation));
            }
            _ => assert_eq!(snapshot.zones[&agent.requested.unwrap()].holder, Some(id)),
        }
    }
}

pub fn corrected_replay() {
    let (_arbiter, client) = setup();
    let mut world = World::default();
    let verify = |world: &World| {
        let snapshot = client.snapshot();
        world.agree(&snapshot);
        table(&snapshot);
    };
    verify(&world);
    assert_eq!(client.request(A, Z1), Request::Queued);
    verify(&world);
    let first = lease(A, Z1, 1);
    assert_eq!(client.try_grant(A, 2), Some(first));
    verify(&world);
    world.enter(&client, first, 0);
    verify(&world);
    assert_eq!(client.request(B, Z1), Request::Queued);
    verify(&world);
    assert_eq!(client.advance_to(2), Time::Advanced);
    verify(&world);
    let slot = &client.snapshot().zones[&Z1];
    assert_eq!(
        (
            slot.phase,
            slot.holder,
            slot.generation,
            slot.deadline,
            slot.expired
        ),
        (Phase::Occupied, Some(A), 1, Some(2), true)
    );
    unchanged(&client, None, || client.try_grant(B, 2));
    assert_eq!(client.advance_to(5), Time::Advanced);
    assert_eq!(world.occupants(Z1), [A]);
    unchanged(&client, None, || client.try_grant(B, 2));
    let ack = world.leave(&client, first);
    verify(&world);
    assert!(world.occupants(Z1).is_empty());
    unchanged(&client, None, || client.try_grant(B, 2));
    assert_eq!(client.snapshot().agents[&B].stage, Stage::Waiting);
    unchanged(&client, false, || client.deliver(lease(A, Z1, 2)));
    assert!(client.deliver(ack));
    verify(&world);
    let second = lease(B, Z1, 2);
    assert_eq!(client.try_grant(B, 2), Some(second));
    verify(&world);
    world.enter(&client, second, 5);
    verify(&world);
    let ack = world.leave(&client, second);
    verify(&world);
    assert!(client.deliver(ack));
    verify(&world);
}

pub fn race_setup(client: &Client) -> Lease {
    let permit = grant(client, A, Z1, 2);
    assert_eq!(client.advance_to(1), Time::Advanced);
    unchanged(client, false, || client.try_cross(permit, 2));
    permit
}

pub fn race_result(client: &Client, crossed: bool, advanced: Time, permit: Lease) {
    assert_eq!(advanced, Time::Advanced);
    let after = client.snapshot();
    assert_eq!(after.now, 2);
    if crossed {
        assert_eq!(
            after.zones[&Z1],
            Zone {
                phase: Phase::Occupied,
                holder: Some(A),
                generation: 1,
                deadline: Some(2),
                expired: true
            }
        );
        assert_eq!(
            after.agents[&A],
            Agent {
                stage: Stage::Authorized,
                requested: Some(Z1),
                token: Some(permit),
                traversal: Some(permit)
            }
        );
        assert_eq!(after.agents[&A].position(), Position::BeforeLine);
    } else {
        assert_eq!(
            after.zones[&Z1],
            Zone {
                generation: 1,
                ..Zone::default()
            }
        );
        assert_eq!(after.agents[&A], Agent::default());
    }
    unchanged(client, false, || client.try_cross(permit, 1));
}

pub mod history;
