use super::*;
#[cfg(loom)]
use loom as runtime;
use runtime::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering::SeqCst},
        mpsc,
    },
    thread,
};
#[cfg(not(loom))]
use std as runtime;

#[derive(Debug, Clone, Copy)]
pub enum Action {
    Grant(Id),
    Cross(Lease),
    Deliver(ExitAck),
    Advance,
    Read,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Value {
    Grant(Option<Lease>),
    Decision(bool),
    Time(Time),
    Read(Snapshot),
}

#[derive(Debug, Clone)]
struct Call {
    action: Action,
    invocation: usize,
    response: usize,
    value: Value,
}

#[derive(Debug)]
pub struct History {
    initial: Snapshot,
    calls: Vec<Call>,
    final_state: Snapshot,
}

pub const CASE_ACTIONS: [&str; 4] = ["grant", "cross", "deliver", "advance"];

fn waiting() -> Snapshot {
    let agent = Agent {
        stage: Stage::Waiting,
        requested: Some(Z1),
        ..Agent::default()
    };
    Snapshot {
        now: 0,
        agents: [(A, agent.clone()), (B, agent)].into(),
        zones: [(Z1, Zone::default()), (Z2, Zone::default())].into(),
    }
}

// Independent sequential reference for the finite T12 fixtures.
fn reference(state: &mut Snapshot, action: Action) -> Value {
    let zone = state.zones.get_mut(&Z1).unwrap();
    match action {
        Action::Grant(id) => {
            if zone.phase != Phase::Free {
                return Value::Grant(None);
            }
            let granted = lease(id, Z1, 1);
            *zone = Zone {
                phase: Phase::Reserved,
                holder: Some(id),
                generation: 1,
                deadline: Some(2),
                expired: false,
            };
            let agent = state.agents.get_mut(&id).unwrap();
            agent.stage = Stage::Reserved;
            agent.token = Some(granted);
            Value::Grant(Some(granted))
        }
        Action::Cross(granted) => {
            if zone.phase != Phase::Reserved {
                return Value::Decision(false);
            }
            zone.phase = Phase::Occupied;
            let agent = state.agents.get_mut(&granted.agent).unwrap();
            agent.stage = Stage::Authorized;
            agent.traversal = Some(granted);
            Value::Decision(true)
        }
        Action::Deliver(ack) => {
            if zone.phase == Phase::Free {
                return Value::Decision(false);
            }
            *zone = Zone {
                generation: 1,
                ..Zone::default()
            };
            state.agents.get_mut(&ack.agent).unwrap().stage = Stage::Finished;
            Value::Decision(true)
        }
        Action::Advance => {
            state.now = 3;
            for zone in state.zones.values_mut() {
                *zone = Zone {
                    generation: 1,
                    ..Zone::default()
                };
            }
            for agent in state.agents.values_mut() {
                *agent = Agent::default();
            }
            Value::Time(Time::Advanced)
        }
        Action::Read => Value::Read(state.clone()),
    }
}

fn issue(client: &Client, clock: &AtomicUsize, action: Action, invoked: impl FnOnce()) -> Call {
    let invocation = clock.fetch_add(1, SeqCst);
    invoked();
    let value = match action {
        Action::Grant(id) => Value::Grant(client.try_grant(id, 2)),
        Action::Cross(permit) => Value::Decision(client.try_cross(permit, 0)),
        Action::Deliver(ack) => Value::Decision(client.deliver(ack)),
        Action::Advance => Value::Time(client.advance_to(3)),
        Action::Read => Value::Read(client.snapshot()),
    };
    Call {
        action,
        invocation,
        response: clock.fetch_add(1, SeqCst),
        value,
    }
}

fn fixture(client: &Client, case: &str) -> (Snapshot, Action, Action) {
    if case == "advance" {
        let mut snapshot = Snapshot::default();
        for (agent, zone) in [(A, Z1), (B, Z2)] {
            let permit = lease(agent, zone, 1);
            assert_eq!(grant(client, agent, zone, 2), permit);
            snapshot.agents.insert(
                agent,
                Agent {
                    stage: Stage::Reserved,
                    requested: Some(zone),
                    token: Some(permit),
                    traversal: None,
                },
            );
            snapshot.zones.insert(
                zone,
                Zone {
                    phase: Phase::Reserved,
                    holder: Some(agent),
                    generation: 1,
                    deadline: Some(2),
                    expired: false,
                },
            );
        }
        return (snapshot, Action::Advance, Action::Read);
    }
    assert_eq!(client.request(A, Z1), Request::Queued);
    assert_eq!(client.request(B, Z1), Request::Queued);
    let mut snapshot = waiting();
    if case == "grant" {
        return (snapshot, Action::Grant(A), Action::Grant(B));
    }
    let first = lease(A, Z1, 1);
    assert_eq!(client.try_grant(A, 2), Some(first));
    reference(&mut snapshot, Action::Grant(A));
    if case == "cross" {
        return (snapshot, Action::Cross(first), Action::Cross(first));
    }
    assert_eq!(case, "deliver");
    let mut world = World::default();
    world.enter(client, first, 0);
    world.agree(&client.snapshot());
    let ack = world.leave(client, first);
    world.agree(&client.snapshot());
    assert_eq!(client.observe_exit(first), Some(ack));
    reference(&mut snapshot, Action::Cross(first));
    let agent = snapshot.agents.get_mut(&A).unwrap();
    agent.stage = Stage::AwaitAck;
    agent.token = None;
    (snapshot, Action::Deliver(ack), Action::Deliver(ack))
}

#[cfg(loom)]
fn contest(client: &Client, one: Action, two: Action) -> Vec<Call> {
    let clock = Arc::new(AtomicUsize::new(0));
    let (caller, other_clock) = (client.clone(), clock.clone());
    let other = thread::spawn(move || issue(&caller, &other_clock, one, || {}));
    let first_read = issue(client, &clock, Action::Read, || {});
    let contender = issue(client, &clock, two, || {});
    let last_read = issue(client, &clock, Action::Read, || {});
    vec![other.join().unwrap(), contender, first_read, last_read]
}

#[cfg(not(loom))]
fn contest(client: &Client, one: Action, two: Action) -> Vec<Call> {
    let clock = AtomicUsize::new(0);
    let invoked = std::sync::Barrier::new(3);
    let participate = |action| {
        issue(client, &clock, action, || {
            invoked.wait();
        })
    };
    thread::scope(|scope| {
        let first = scope.spawn(|| participate(one));
        let second = scope.spawn(|| participate(two));
        let first_read = participate(Action::Read);
        let last_read = issue(client, &clock, Action::Read, || {});
        vec![
            first.join().unwrap(),
            second.join().unwrap(),
            first_read,
            last_read,
        ]
    })
}

pub fn run(case: &str) -> History {
    let (_arbiter, client) = setup();
    let (initial, one, two) = fixture(&client, case);
    let history = History {
        initial,
        calls: contest(&client, one, two),
        final_state: client.snapshot(),
    };
    if case != "advance" {
        let wins = history.calls[..2]
            .iter()
            .filter(|call| matches!(call.value, Value::Grant(Some(_)) | Value::Decision(true)))
            .count();
        assert_eq!(wins, 1);
    }
    history
}

pub fn pending_response() -> History {
    let (_arbiter, client) = setup();
    let (initial, _, _) = fixture(&client, "grant");
    let clock = Arc::new(AtomicUsize::new(0));
    let (committed, ready) = mpsc::channel();
    let (release, read_complete) = mpsc::channel();
    let (caller, other_clock) = (client.clone(), clock.clone());
    let pending = thread::spawn(move || {
        let invocation = other_clock.fetch_add(1, SeqCst);
        let value = Value::Grant(caller.try_grant(A, 2));
        committed.send(()).unwrap();
        read_complete.recv().unwrap();
        Call {
            action: Action::Grant(A),
            invocation,
            response: other_clock.fetch_add(1, SeqCst),
            value,
        }
    });
    ready.recv().unwrap();
    let read = issue(&client, &clock, Action::Read, || {});
    release.send(()).unwrap();
    let grant = pending.join().unwrap();
    assert!(read.response < grant.response);
    let final_state = client.snapshot();
    assert_eq!(read.value, Value::Read(final_state.clone()));
    assert_eq!(final_state.agents[&A].token, Some(lease(A, Z1, 1)));

    let mut impossible = vec![grant.clone(), read.clone()];
    impossible[0].invocation = 2;
    impossible[0].response = 3;
    impossible[1].invocation = 0;
    impossible[1].response = 1;
    assert!(witness(&initial, &impossible, &final_state).is_none());
    History {
        initial,
        calls: vec![grant, read],
        final_state,
    }
}

fn witness(initial: &Snapshot, calls: &[Call], final_state: &Snapshot) -> Option<Vec<usize>> {
    fn search(
        state: &Snapshot,
        calls: &[Call],
        final_state: &Snapshot,
        order: &mut Vec<usize>,
    ) -> bool {
        if order.len() == calls.len() {
            return state == final_state;
        }
        for (index, call) in calls.iter().enumerate() {
            if order.contains(&index)
                || calls.iter().enumerate().any(|(before, prior)| {
                    prior.response < call.invocation && !order.contains(&before)
                })
            {
                continue;
            }
            let mut next = state.clone();
            if reference(&mut next, call.action) == call.value {
                order.push(index);
                if search(&next, calls, final_state, order) {
                    return true;
                }
                order.pop();
            }
        }
        false
    }
    let mut order = Vec::new();
    search(initial, calls, final_state, &mut order).then_some(order)
}

pub fn check(history: &History) -> Vec<usize> {
    assert!(
        history
            .calls
            .iter()
            .all(|call| call.invocation < call.response)
    );
    let order = witness(&history.initial, &history.calls, &history.final_state)
        .unwrap_or_else(|| panic!("no legal linearization: {history:?}"));
    if matches!(history.calls[0].action, Action::Advance) {
        let mut torn = history.calls.clone();
        let mut partial = history.initial.clone();
        partial.zones.insert(
            Z1,
            Zone {
                generation: 1,
                ..Zone::default()
            },
        );
        partial.agents.insert(A, Agent::default());
        torn[2].value = Value::Read(partial);
        assert!(witness(&history.initial, &torn, &history.final_state).is_none());
    }
    order
}
