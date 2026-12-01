use Stage::{Authorized, AwaitAck, Finished, Inside, Ready, Waiting};
#[cfg(loom)]
use loom as runtime;
use runtime::sync::{Arc, Mutex, mpsc};
use runtime::thread;
#[cfg(not(loom))]
use std as runtime;
use std::collections::BTreeMap;

pub type Id = u32;
pub type Tick = u64;
pub type Generation = u64;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lease {
    pub agent: Id,
    pub zone: Id,
    pub generation: Generation,
}
pub type ExitAck = Lease;
macro_rules! enums {
    ($($(#[$meta:meta])* $name:ident { $($item:tt)* })*) => {
        $(#[derive(Clone, Copy, Debug, PartialEq, Eq)]
        $(#[$meta])* pub enum $name { $($item)* })*
    };
}
enums! {
    #[derive(Default)]
    Phase { #[default] Free, Reserved, Occupied }
    #[derive(Default)]
    Stage { #[default] Ready, Waiting, Reserved, Authorized, Inside, AwaitAck, Finished }
    Position { BeforeLine, InZone, Exited }
    Request { InvalidId, Busy, Queued, AlreadyQueued }
    Time { Backwards, Unchanged, Advanced }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Agent {
    pub stage: Stage,
    pub requested: Option<Id>,
    pub token: Option<Lease>,
    pub traversal: Option<Lease>,
}
impl Agent {
    pub fn position(&self) -> Position {
        match self.stage {
            Inside => Position::InZone,
            AwaitAck | Finished => Position::Exited,
            _ => Position::BeforeLine,
        }
    }
}
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Zone {
    pub phase: Phase,
    pub holder: Option<Id>,
    pub generation: Generation,
    pub deadline: Option<Tick>,
    pub expired: bool,
}
impl Zone {
    fn holds(&self, lease: Lease, phase: Phase) -> bool {
        let Lease {
            agent, generation, ..
        } = lease;
        self.phase == phase && self.holder == Some(agent) && self.generation == generation
    }
    fn release(&mut self) {
        self.generation = std::mem::take(self).generation;
    }
}
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Snapshot {
    pub now: Tick,
    pub agents: BTreeMap<Id, Agent>,
    pub zones: BTreeMap<Id, Zone>,
}
#[derive(Default)]
struct State {
    view: Snapshot,
    limit: Generation,
    round: usize,
    #[cfg(test)]
    faulty: bool,
}
impl State {
    fn request(&mut self, agent: Id, zone: Id) -> Request {
        let view = &mut self.view;
        let known_zone = view.zones.contains_key(&zone);
        let Some(client) = view.agents.get_mut(&agent).filter(|_| known_zone) else {
            return Request::InvalidId;
        };
        match client.stage {
            Ready => {
                client.requested = Some(zone);
                client.stage = Waiting;
                Request::Queued
            }
            Waiting if client.requested == Some(zone) => Request::AlreadyQueued,
            _ => Request::Busy,
        }
    }
    fn try_grant(&mut self, agent: Id, ttl: Tick) -> Option<Lease> {
        let deadline = self.view.now.checked_add(ttl).filter(|_| ttl > 0)?;
        let view = &mut self.view;
        let client = view.agents.get_mut(&agent);
        let client = client.filter(|a| a.stage == Waiting)?;
        let zone = client.requested?;
        let slot = view.zones.get_mut(&zone)?;
        if slot.phase != Phase::Free || slot.generation == self.limit {
            return None;
        }
        slot.generation += 1;
        let generation = slot.generation;
        let lease = Lease {
            agent,
            zone,
            generation,
        };
        slot.phase = Phase::Reserved;
        slot.holder = Some(agent);
        slot.deadline = Some(deadline);
        client.token = Some(lease);
        client.stage = Stage::Reserved;
        Some(lease)
    }
    fn advance_to(&mut self, now: Tick) -> Time {
        use std::cmp::Ordering::*;
        let view = &mut self.view;
        match now.cmp(&view.now) {
            Less => return Time::Backwards,
            Equal => return Time::Unchanged,
            Greater => view.now = now,
        }
        for slot in view.zones.values_mut() {
            if slot.expired || slot.deadline.is_none_or(|d| d > now) {
                continue;
            }
            if slot.phase == Phase::Reserved {
                *view.agents.get_mut(&slot.holder.unwrap()).unwrap() = Agent::default();
                slot.release();
            } else {
                #[cfg(test)]
                if self.faulty {
                    slot.release();
                    continue;
                }
                slot.expired = true;
            }
        }
        Time::Advanced
    }
    fn try_cross(&mut self, lease: Lease, tick: Tick) -> bool {
        let view = &mut self.view;
        let Some(slot) = view.zones.get_mut(&lease.zone) else {
            return false;
        };
        let live = tick == view.now && slot.deadline.is_some_and(|deadline| tick < deadline);
        if !live || !slot.holds(lease, Phase::Reserved) {
            return false;
        }
        let client = view.agents.get_mut(&lease.agent).unwrap();
        if client.stage != Stage::Reserved || client.token != Some(lease) {
            return false;
        }
        slot.phase = Phase::Occupied;
        client.traversal = Some(lease);
        client.stage = Authorized;
        true
    }
    fn occupied(&mut self, lease: Lease) -> Option<&mut Agent> {
        let view = &mut self.view;
        let slot = view.zones.get(&lease.zone)?;
        slot.holds(lease, Phase::Occupied).then_some(())?;
        let agent = view.agents.get_mut(&lease.agent);
        agent.filter(|a| a.traversal == Some(lease))
    }
    fn observe_entry(&mut self, lease: Lease) -> bool {
        let authorized = self.occupied(lease).filter(|a| a.stage == Authorized);
        authorized.map(|a| a.stage = Inside).is_some()
    }
    fn observe_exit(&mut self, lease: Lease) -> Option<ExitAck> {
        let a = self.occupied(lease)?;
        match a.stage {
            Inside => {
                a.token = None;
                a.stage = AwaitAck;
            }
            AwaitAck => {}
            _ => return None,
        }
        Some(lease)
    }
    fn deliver(&mut self, ack: ExitAck) -> bool {
        let Some(a) = self.occupied(ack).filter(|a| a.stage == AwaitAck) else {
            return false;
        };
        a.stage = Finished;
        self.view.zones.get_mut(&ack.zone).unwrap().release();
        true
    }
    fn rearm(&mut self, lease: Lease) -> bool {
        let agent = self.view.agents.get_mut(&lease.agent);
        let finished = agent.filter(|a| a.stage == Finished && a.traversal == Some(lease));
        finished.map(|a| *a = Agent::default()).is_some()
    }
    fn serve_round(&mut self, ttl: Tick) -> Vec<Lease> {
        let mut agents: Vec<_> = self.view.agents.keys().copied().collect();
        agents.rotate_left(self.round);
        self.round = (self.round + 1) % agents.len();
        let grants = agents.into_iter().filter_map(|id| self.try_grant(id, ttl));
        grants.collect()
    }
}
type Job = Option<Box<dyn FnOnce() + Send>>;
#[derive(Clone)]
pub struct Client {
    tx: mpsc::Sender<Job>,
    state: Arc<Mutex<State>>,
}
macro_rules! commands {
    ($($name:ident($($arg:ident: $ty:ty),*) -> $result:ty);* $(;)?) => {
        $(pub fn $name(&self, $($arg: $ty),*) -> $result {
            self.call(move |state| state.$name($($arg),*))
        })*
    };
}
impl Client {
    fn call<R: Send + 'static>(&self, f: impl FnOnce(&mut State) -> R + Send + 'static) -> R {
        let (reply, result) = mpsc::channel();
        let state = self.state.clone();
        let job = Box::new(move || {
            let value = f(&mut state.lock().unwrap());
            let _ = reply.send(value);
        });
        assert!(self.tx.send(Some(job)).is_ok(), "arbiter stopped");
        result.recv().expect("arbiter stopped before replying")
    }
    commands! {
        request(agent: Id, zone: Id) -> Request;
        try_grant(agent: Id, ttl: Tick) -> Option<Lease>;
        advance_to(now: Tick) -> Time;
        try_cross(lease: Lease, tick: Tick) -> bool;
        observe_entry(lease: Lease) -> bool;
        observe_exit(lease: Lease) -> Option<ExitAck>;
        deliver(ack: ExitAck) -> bool;
        rearm(lease: Lease) -> bool;
        serve_round(ttl: Tick) -> Vec<Lease>;
    }
    pub fn snapshot(&self) -> Snapshot {
        self.call(|state| state.view.clone())
    }
}
pub struct Arbiter {
    client: Client,
    worker: Option<thread::JoinHandle<()>>,
}
impl Arbiter {
    pub fn new(agents: &[Id], zones: &[Id]) -> Result<Self, &'static str> {
        Self::with_limit(agents, zones, Generation::MAX)
    }
    pub fn with_limit(agents: &[Id], zones: &[Id], limit: u64) -> Result<Self, &'static str> {
        fn entries<T: Default>(ids: &[Id]) -> Result<BTreeMap<Id, T>, &'static str> {
            let map: BTreeMap<_, _> = ids.iter().map(|&id| (id, T::default())).collect();
            let valid = !map.is_empty() && map.len() == ids.len();
            valid
                .then_some(map)
                .ok_or("empty set or duplicate identifier")
        }
        let limit = std::num::NonZeroU64::new(limit).ok_or("generation limit must be positive")?;
        let mut state = State::default();
        state.view.agents = entries(agents)?;
        state.view.zones = entries(zones)?;
        state.limit = limit.get();
        let state = Arc::new(Mutex::new(state));
        let (tx, rx) = mpsc::channel::<Job>();
        let worker = thread::spawn(move || {
            while let Ok(Some(job)) = rx.recv() {
                job();
            }
        });
        let client = Client { tx, state };
        let worker = Some(worker);
        Ok(Self { client, worker })
    }
    pub fn client(&self) -> Client {
        self.client.clone()
    }
}
impl Drop for Arbiter {
    fn drop(&mut self) {
        let _ = self.client.tx.send(None);
        let worker = self.worker.take().unwrap();
        worker.join().expect("arbiter panicked");
    }
}

#[cfg(test)]
#[path = "../tests/unit/expiry_fault.rs"]
mod expiry_fault;
